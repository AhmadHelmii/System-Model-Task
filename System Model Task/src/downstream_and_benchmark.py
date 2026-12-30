"""Steps 4 & 5: Frozen-Backbone Per-Gas Cross-Attention Head (10% data),
Classical PLSR Baseline, and Out-of-Distribution (OOD) Stress Testing."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from model_sfm import SpectralFoundationModel


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_labeled_split(
    h5_path: Path, schema: dict, max_rows: int = None
) -> Dict[str, np.ndarray]:
    """Load spectra, valid_mask, binary detection labels, ppm targets, and 83% usability mask."""
    n_targets = schema["n_targets"]
    cid_to_idx = {}
    for t in schema["targets"]:
        for cid in t["component_ids"]:
            cid_to_idx[int(cid)] = int(t["index"])

    with h5py.File(h5_path, "r") as f:
        n_total = len(f["spectra"])
        n = n_total if max_rows is None else min(n_total, max_rows)
        wn = f["wavenumbers"][:]
        spectra = f["spectra"][:n]
        valid_mask = f["valid_mask"][:n].astype(bool)
        offsets = f["component_offsets"][: n + 1]
        end_off = int(offsets[-1])
        cids = f["component_ids"][:end_off]
        ppms = f["component_ppm"][:end_off]

    known = ~np.isnan(ppms)
    y_cls = np.zeros((n, n_targets), dtype=np.float32)
    y_ppm = np.zeros((n, n_targets), dtype=np.float32)
    usable_ppm = np.zeros(n, dtype=bool)

    for i in range(n):
        a, b = int(offsets[i]), int(offsets[i + 1])
        usable_ppm[i] = bool(known[a:b].all())
        for cid, p, k in zip(cids[a:b], ppms[a:b], known[a:b]):
            t_idx = cid_to_idx.get(int(cid))
            if t_idx is not None:
                y_cls[i, t_idx] = 1.0
                if k:
                    y_ppm[i, t_idx] += float(p)

    return {
        "wavenumbers": wn,
        "spectra": spectra,
        "valid_mask": valid_mask,
        "y_cls": y_cls,
        "y_ppm": y_ppm,
        "usable_ppm": usable_ppm,
    }


class PerGasAttentionHead(nn.Module):
    """Per-gas cross-attention pooling head on top of 100% frozen SFM channel tokens."""

    def __init__(self, d_model: int, n_targets: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.n_targets = n_targets
        self.kv_norm = nn.LayerNorm(d_model)
        self.cls_norm = nn.LayerNorm(d_model)
        self.gas_queries = nn.Parameter(torch.randn(1, n_targets, d_model) * 0.02)

        # Each gas learns to attend to its own ro-vibrational absorption bands
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=4, dropout=dropout, batch_first=True
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Dedicated per-gas linear weights for classification & log1p(ppm) regression
        self.cls_w = nn.Parameter(torch.randn(n_targets, hidden_dim) * 0.02)
        self.cls_b = nn.Parameter(torch.zeros(n_targets))
        self.reg_w = nn.Parameter(torch.randn(n_targets, hidden_dim) * 0.02)
        self.reg_b = nn.Parameter(torch.zeros(n_targets))

    def forward(
        self, cls_tok: torch.Tensor, chan_toks: torch.Tensor, valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = chan_toks.shape[0]
        kv = self.kv_norm(chan_toks.float())
        q = self.gas_queries.expand(bsz, -1, -1)
        attn_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=~valid_mask, need_weights=False)

        global_ctx = self.cls_norm(cls_tok.float()).unsqueeze(1).expand(-1, self.n_targets, -1)
        h = self.mlp(torch.cat([attn_out, global_ctx], dim=-1))  # (B, G, H)

        logits = (h * self.cls_w.unsqueeze(0)).sum(dim=-1) + self.cls_b
        log_ppm = F.softplus((h * self.reg_w.unsqueeze(0)).sum(dim=-1) + self.reg_b)
        return logits, log_ppm


def mild_train_augment(xb: torch.Tensor, mb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Light spectroscopic regularization (noise + mild drift + channel drop) during 10% head training."""
    bsz, seq_len = xb.shape
    device = xb.device
    x = xb.clone()
    m = mb.clone()

    # Apply augmentation to 50% of samples per batch
    aug_sel = torch.rand((bsz, 1), device=device) < 0.50

    # Mild Gaussian noise (SNR ~ 150..2000)
    sigma = torch.empty((bsz, 1), device=device).uniform_(0.0005, 0.0065) * aug_sel.float()
    x = x + torch.randn_like(x) * sigma

    # Mild linear + quadratic baseline drift (amp <= 0.035)
    t = torch.linspace(-1.0, 1.0, seq_len, device=device).unsqueeze(0)
    c1 = torch.empty((bsz, 1), device=device).uniform_(-0.035, 0.035) * aug_sel.float()
    c2 = torch.empty((bsz, 1), device=device).uniform_(-0.025, 0.025) * aug_sel.float()
    x = x + c1 * t + c2 * (t * t - 0.33)

    # Mild extra dead-channel dropout (up to 10%)
    drop_mask = (torch.rand((bsz, seq_len), device=device) < 0.10) & aug_sel
    m_new = m & (~drop_mask)
    too_few = m_new.sum(dim=1) < 15
    m_new[too_few] = m[too_few]

    x = torch.where(m_new, x, torch.ones_like(x))
    return x, m_new


@torch.no_grad()
def predict_sfm(
    backbone: SpectralFoundationModel,
    head: PerGasAttentionHead,
    spectra: np.ndarray,
    valid_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    backbone.eval()
    head.eval()
    probs_all, logs_all = [], []
    for s in range(0, len(spectra), batch_size):
        xb = torch.from_numpy(spectra[s : s + batch_size]).to(device, non_blocking=True)
        mb = torch.from_numpy(valid_mask[s : s + batch_size]).to(device, non_blocking=True).bool()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            cls_tok, chan_toks = backbone.encode_tokens(xb, mb, mae_mask=None)
        logits, log_ppm = head(cls_tok, chan_toks, mb)
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        logs_all.append(log_ppm.cpu().numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(logs_all, axis=0)


def spectra_to_classical_features(spectra: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Convert transmittance T to masked absorption A = 1 - T for classical PLSR."""
    absorption = 1.0 - spectra.astype(np.float32)
    return np.where(valid_mask, absorption, 0.0)


def tune_thresholds(y_true: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Tune per-gas detection threshold strictly on validation set to maximize F1."""
    n_targets = y_true.shape[1]
    best_th = np.full(n_targets, 0.5, dtype=np.float32)
    grid = np.linspace(0.10, 0.90, 33)
    for g in range(n_targets):
        yt = y_true[:, g]
        ys = scores[:, g]
        best_f1 = -1.0
        for th in grid:
            f1 = f1_score(yt, (ys >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th[g] = float(th)
    return best_th


def evaluate_predictions(
    y_cls_true: np.ndarray,
    y_ppm_true: np.ndarray,
    usable_ppm: np.ndarray,
    pred_scores: np.ndarray,
    pred_log_ppm: np.ndarray,
    thresholds: np.ndarray,
    max_log_cap: np.ndarray,
    formulas: list,
) -> dict:
    """Compute detection (F1/Precision/Recall/AUC) and quantification (R2/MAE) metrics."""
    y_cls_pred = (pred_scores >= thresholds[None, :]).astype(np.int32)

    clipped_log = np.minimum(np.maximum(pred_log_ppm, 0.0), max_log_cap[None, :])
    raw_ppm_pred = np.expm1(clipped_log)
    gated_ppm_pred = np.where(y_cls_pred == 1, raw_ppm_pred, 0.0)
    gated_log_pred = np.log1p(gated_ppm_pred)

    micro_f1 = float(f1_score(y_cls_true.ravel(), y_cls_pred.ravel(), zero_division=0))
    macro_f1 = float(f1_score(y_cls_true, y_cls_pred, average="macro", zero_division=0))

    u = usable_ppm
    y_ppm_u = y_ppm_true[u]
    y_log_u = np.log1p(y_ppm_u)
    p_ppm_u = gated_ppm_pred[u]
    p_log_u = gated_log_pred[u]

    per_gas = []
    r2_log_list, r2_ppm_list, mae_ppm_list, mae_pos_list = [], [], [], []
    for g, fm in enumerate(formulas):
        yt_c = y_cls_true[:, g]
        yp_c = y_cls_pred[:, g]
        ys_c = pred_scores[:, g]

        f1_g = float(f1_score(yt_c, yp_c, zero_division=0))
        prec_g = float(precision_score(yt_c, yp_c, zero_division=0))
        rec_g = float(recall_score(yt_c, yp_c, zero_division=0))
        try:
            auc_g = float(roc_auc_score(yt_c, ys_c))
        except ValueError:
            auc_g = 0.0

        r2_log_g = float(r2_score(y_log_u[:, g], p_log_u[:, g]))
        r2_ppm_g = float(r2_score(y_ppm_u[:, g], p_ppm_u[:, g]))
        mae_all_g = float(mean_absolute_error(y_ppm_u[:, g], p_ppm_u[:, g]))

        pos_mask = y_ppm_u[:, g] > 0
        mae_pos_g = (
            float(mean_absolute_error(y_ppm_u[pos_mask, g], p_ppm_u[pos_mask, g]))
            if pos_mask.any()
            else 0.0
        )

        r2_log_list.append(r2_log_g)
        r2_ppm_list.append(r2_ppm_g)
        mae_ppm_list.append(mae_all_g)
        mae_pos_list.append(mae_pos_g)

        per_gas.append({
            "formula": fm,
            "support_test": int(yt_c.sum()),
            "f1": round(f1_g, 4),
            "precision": round(prec_g, 4),
            "recall": round(rec_g, 4),
            "roc_auc": round(auc_g, 4),
            "r2_log_ppm": round(r2_log_g, 4),
            "r2_ppm": round(r2_ppm_g, 4),
            "mae_ppm_all": round(mae_all_g, 2),
            "mae_ppm_present": round(mae_pos_g, 2),
        })

    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_r2_log_ppm": round(float(np.mean(r2_log_list)), 4),
        "mean_r2_ppm": round(float(np.mean(r2_ppm_list)), 4),
        "mean_mae_ppm_all": round(float(np.mean(mae_ppm_list)), 2),
        "mean_mae_ppm_present": round(float(np.mean(mae_pos_list)), 2),
        "per_gas": per_gas,
    }


def apply_ood_distortion(
    spectra: np.ndarray,
    valid_mask: np.ndarray,
    wavenumbers: np.ndarray,
    mode: str,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply severe out-of-distribution instrument distortions for Step 5 stress testing."""
    rng = np.random.default_rng(seed)
    x = spectra.copy().astype(np.float32)
    m = valid_mask.copy()
    n, l = x.shape
    t = np.linspace(-1.0, 1.0, l, dtype=np.float32)[None, :]

    if mode == "clean":
        return x, m
    elif mode.startswith("snr_"):
        snr = float(mode.split("_")[1])
        sigma = 1.0 / snr
        noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
        x = np.where(m, x + noise, 1.0)
        return x, m
    elif mode.startswith("drift_"):
        amp = float(mode.split("_")[1])
        c1 = rng.uniform(-amp, amp, size=(n, 1)).astype(np.float32)
        c2 = rng.uniform(-amp, amp, size=(n, 1)).astype(np.float32)
        phase = rng.uniform(0, 2 * np.pi, size=(n, 1)).astype(np.float32)
        drift = c1 * t + c2 * (t ** 2 - 0.33) + (0.6 * amp) * np.sin(2.5 * np.pi * t + phase)
        x = np.where(m, x + drift, 1.0)
        return x, m
    elif mode.startswith("shift_"):
        shift_cm = float(mode.split("_")[1])
        shifts = rng.choice([-shift_cm, shift_cm], size=n)
        x_out = np.ones_like(x)
        for i in range(n):
            wn_shifted = wavenumbers + shifts[i]
            x_out[i] = np.interp(wavenumbers, wn_shifted, x[i], left=1.0, right=1.0)
        x_out = np.where(m, x_out, 1.0)
        return x_out, m
    elif mode.startswith("dropout_"):
        drop_p = float(mode.split("_")[1])
        extra_drop = rng.random(size=m.shape) < drop_p
        m_new = m & (~extra_drop)
        too_few = m_new.sum(axis=1) < 10
        m_new[too_few] = m[too_few]
        x_out = np.where(m_new, x, 1.0)
        return x_out, m_new
    elif mode == "combined_severe":
        x, m = apply_ood_distortion(x, m, wavenumbers, "shift_15", seed=seed + 1)
        x, m = apply_ood_distortion(x, m, wavenumbers, "drift_0.10", seed=seed + 2)
        x, m = apply_ood_distortion(x, m, wavenumbers, "snr_100", seed=seed + 3)
        x, m = apply_ood_distortion(x, m, wavenumbers, "dropout_0.20", seed=seed + 4)
        return x, m
    else:
        raise ValueError(f"Unknown distortion mode: {mode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-data", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--head-epochs", type=int, default=18)
    parser.add_argument("--pls-components", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema = json.loads((args.project_dir / "configs" / "label_schema.json").read_text(encoding="utf-8"))
    formulas = [t["formula"] for t in schema["targets"]]
    n_targets = len(formulas)

    print("[INFO] Loading labeled splits (train10=30k, val=15k, test=15k)...")
    t0 = time.time()
    tr = load_labeled_split(args.local_data / "spectra_0080.h5", schema, max_rows=30000)
    va = load_labeled_split(args.local_data / "spectra_0090.h5", schema, max_rows=15000)
    te = load_labeled_split(args.local_data / "spectra_0099.h5", schema, max_rows=15000)
    wn = tr["wavenumbers"]

    # Realistic upper bound per gas derived strictly from train10 usable rows
    max_log_cap = np.log1p(tr["y_ppm"][tr["usable_ppm"]].max(axis=0)) + 0.25
    print(
        f"[OK] Loaded splits in {time.time() - t0:.1f}s | "
        f"Usable ppm rows -> train10: {tr['usable_ppm'].mean()*100:.1f}%, "
        f"val: {va['usable_ppm'].mean()*100:.1f}%, test: {te['usable_ppm'].mean()*100:.1f}%"
    )

    # ------------------------------------------------------------------
    # 1. Load & STRICTLY FREEZE pre-trained SFM backbone
    # ------------------------------------------------------------------
    ckpt = torch.load(
        args.project_dir / "checkpoints" / "sfm_backbone.pt",
        map_location=device,
        weights_only=False,
    )
    cfg = ckpt["config"]
    backbone = SpectralFoundationModel(
        wavenumbers=torch.from_numpy(ckpt["wavenumbers"]),
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
        abs_mean=cfg["abs_mean"],
        abs_std=cfg["abs_std"],
    ).to(device)
    backbone.load_state_dict(ckpt["model_state"])
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    assert all(not p.requires_grad for p in backbone.parameters()), "Backbone must be frozen!"
    print("[PASS] Loaded SFM backbone and verified 100% of backbone parameters are frozen.")

    # ------------------------------------------------------------------
    # 2. Step 4: Train Per-Gas Cross-Attention Head on 10% labeled data
    # ------------------------------------------------------------------
    head = PerGasAttentionHead(d_model=cfg["d_model"], n_targets=n_targets, hidden_dim=128).to(device)
    print(f"[INFO] PerGasAttentionHead trainable parameters: {sum(p.numel() for p in head.parameters()):,}")

    pos_counts = tr["y_cls"].sum(axis=0)
    neg_counts = len(tr["y_cls"]) - pos_counts
    pos_weight = torch.tensor(
        np.clip(np.sqrt(neg_counts / np.maximum(pos_counts, 1.0)), 1.0, 5.0),
        dtype=torch.float32,
        device=device,
    )

    cls_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    reg_loss_fn = nn.SmoothL1Loss(reduction="none", beta=0.25)

    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.head_epochs)

    bs = 256
    n_tr = len(tr["spectra"])
    best_val_score = -1e9
    best_head_state = None
    head_history = []

    t_head = time.time()
    for ep in range(1, args.head_epochs + 1):
        head.train()
        perm = np.random.permutation(n_tr)
        ep_loss = 0.0
        n_batches = 0

        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = torch.from_numpy(tr["spectra"][idx]).to(device, non_blocking=True)
            mb = torch.from_numpy(tr["valid_mask"][idx]).to(device, non_blocking=True).bool()
            yc = torch.from_numpy(tr["y_cls"][idx]).to(device, non_blocking=True)
            yl = torch.from_numpy(np.log1p(tr["y_ppm"][idx])).to(device, non_blocking=True)
            ub = torch.from_numpy(tr["usable_ppm"][idx]).to(device, non_blocking=True)

            # Light spectroscopic augmentation for OOD robustness
            xb_aug, mb_aug = mild_train_augment(xb, mb)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    cls_tok, chan_toks = backbone.encode_tokens(xb_aug, mb_aug, mae_mask=None)

            logits, pred_log = head(cls_tok, chan_toks, mb_aug)
            l_cls = cls_loss_fn(logits, yc)

            if ub.any():
                reg_elem = reg_loss_fn(pred_log[ub], yl[ub])
                # Focus regression strongly on present gases; absent gases are gated by classifier
                w_reg = torch.where(yc[ub] > 0.5, 1.0, 0.10)
                l_reg = (reg_elem * w_reg).sum() / w_reg.sum().clamp(min=1.0)
            else:
                l_reg = torch.tensor(0.0, device=device)

            loss = l_cls + 1.2 * l_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()

        if ep % 3 == 0 or ep == args.head_epochs:
            v_prob, v_log_np = predict_sfm(backbone, head, va["spectra"], va["valid_mask"], device)
            v_th = tune_thresholds(va["y_cls"], v_prob)
            v_m = evaluate_predictions(
                va["y_cls"], va["y_ppm"], va["usable_ppm"],
                v_prob, v_log_np, v_th, max_log_cap, formulas
            )
            combo = v_m["macro_f1"] + v_m["mean_r2_log_ppm"]
            head_history.append({
                "epoch": ep,
                "train_loss": round(ep_loss / max(n_batches, 1), 4),
                "val_macro_f1": v_m["macro_f1"],
                "val_micro_f1": v_m["micro_f1"],
                "val_mean_r2_log": v_m["mean_r2_log_ppm"],
            })
            print(
                f"Head Epoch {ep:02d}/{args.head_epochs} | Loss: {ep_loss/n_batches:.4f} | "
                f"Val Macro-F1: {v_m['macro_f1']:.4f} | Val Micro-F1: {v_m['micro_f1']:.4f} | "
                f"Val R2(log-ppm): {v_m['mean_r2_log_ppm']:.4f}"
            )
            if combo > best_val_score:
                best_val_score = combo
                best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_head_state)
    head.eval()
    torch.save(
        {
            "head_state": best_head_state,
            "d_model": cfg["d_model"],
            "n_targets": n_targets,
            "formulas": formulas,
            "max_log_cap": max_log_cap,
        },
        args.project_dir / "checkpoints" / "sfm_multigas_head.pt",
    )
    print(f"[OK] Trained & saved PerGasAttentionHead in {time.time() - t_head:.1f}s")

    sfm_va_prob, _ = predict_sfm(backbone, head, va["spectra"], va["valid_mask"], device)
    sfm_te_prob, sfm_te_log_np = predict_sfm(backbone, head, te["spectra"], te["valid_mask"], device)

    sfm_thresholds = tune_thresholds(va["y_cls"], sfm_va_prob)
    sfm_test_metrics = evaluate_predictions(
        te["y_cls"], te["y_ppm"], te["usable_ppm"],
        sfm_te_prob, sfm_te_log_np, sfm_thresholds, max_log_cap, formulas
    )
    print(
        f"\n[SFM TEST RESULTS] Macro-F1={sfm_test_metrics['macro_f1']:.4f} | "
        f"Micro-F1={sfm_test_metrics['micro_f1']:.4f} | "
        f"Mean R2(log-ppm)={sfm_test_metrics['mean_r2_log_ppm']:.4f} | "
        f"Mean R2(ppm)={sfm_test_metrics['mean_r2_ppm']:.4f} | "
        f"Mean MAE(ppm)={sfm_test_metrics['mean_mae_ppm_all']:.2f}"
    )

    # ------------------------------------------------------------------
    # 3. Step 5: Classical Baseline (PLS-DA + PLSR on exact same 10% split)
    # ------------------------------------------------------------------
    print(f"\n[INFO] Training Classical PLSR Baseline (n_components={args.pls_components}) on exact same 10% split...")
    t_pls = time.time()
    x_tr_cls = spectra_to_classical_features(tr["spectra"], tr["valid_mask"])
    x_va_cls = spectra_to_classical_features(va["spectra"], va["valid_mask"])
    x_te_cls = spectra_to_classical_features(te["spectra"], te["valid_mask"])

    pls_cls = PLSRegression(n_components=args.pls_components, scale=False)
    pls_cls.fit(x_tr_cls, tr["y_cls"])

    pls_reg = PLSRegression(n_components=args.pls_components, scale=False)
    pls_reg.fit(x_tr_cls[tr["usable_ppm"]], np.log1p(tr["y_ppm"][tr["usable_ppm"]]))

    pls_va_scores = pls_cls.predict(x_va_cls)
    pls_te_scores = pls_cls.predict(x_te_cls)
    pls_te_log = pls_reg.predict(x_te_cls)

    pls_thresholds = tune_thresholds(va["y_cls"], pls_va_scores)
    pls_test_metrics = evaluate_predictions(
        te["y_cls"], te["y_ppm"], te["usable_ppm"],
        pls_te_scores, pls_te_log, pls_thresholds, max_log_cap, formulas
    )
    print(
        f"[PLSR TEST RESULTS in {time.time() - t_pls:.1f}s] Macro-F1={pls_test_metrics['macro_f1']:.4f} | "
        f"Micro-F1={pls_test_metrics['micro_f1']:.4f} | "
        f"Mean R2(log-ppm)={pls_test_metrics['mean_r2_log_ppm']:.4f} | "
        f"Mean R2(ppm)={pls_test_metrics['mean_r2_ppm']:.4f} | "
        f"Mean MAE(ppm)={pls_test_metrics['mean_mae_ppm_all']:.2f}"
    )

    # ------------------------------------------------------------------
    # 4. Step 5: OOD Stress Testing (Unexpected Noise, Drift, Shift, Dropout)
    # ------------------------------------------------------------------
    print("\n[INFO] Running OOD Stress Tests (5,000 held-out test spectra)...")
    n_st = 5000
    st_modes = [
        ("clean", "Clean Test (Nominal)"),
        ("snr_500", "Noise: SNR = 500"),
        ("snr_200", "Noise: SNR = 200"),
        ("snr_100", "Noise: SNR = 100"),
        ("snr_50", "Noise: SNR = 50 (Severe)"),
        ("drift_0.05", "Baseline Drift (Amp 0.05)"),
        ("drift_0.10", "Baseline Drift (Amp 0.10)"),
        ("drift_0.20", "Baseline Drift (Amp 0.20)"),
        ("shift_10", "Wavenumber Shift (±10 cm⁻¹)"),
        ("shift_25", "Wavenumber Shift (±25 cm⁻¹)"),
        ("dropout_0.25", "Extra Dead Channels (25%)"),
        ("combined_severe", "Combined Severe OOD"),
    ]
    stress_results = []
    for mode_key, mode_label in st_modes:
        xs, ms = apply_ood_distortion(te["spectra"][:n_st], te["valid_mask"][:n_st], wn, mode_key, seed=args.seed + 7)

        sp, sr_np = predict_sfm(backbone, head, xs, ms, device)
        m_sfm = evaluate_predictions(
            te["y_cls"][:n_st], te["y_ppm"][:n_st], te["usable_ppm"][:n_st],
            sp, sr_np, sfm_thresholds, max_log_cap, formulas
        )

        x_cls_s = spectra_to_classical_features(xs, ms)
        ps = pls_cls.predict(x_cls_s)
        pr = pls_reg.predict(x_cls_s)
        m_pls = evaluate_predictions(
            te["y_cls"][:n_st], te["y_ppm"][:n_st], te["usable_ppm"][:n_st],
            ps, pr, pls_thresholds, max_log_cap, formulas
        )

        stress_results.append({
            "mode": mode_key,
            "label": mode_label,
            "sfm_macro_f1": m_sfm["macro_f1"],
            "sfm_micro_f1": m_sfm["micro_f1"],
            "sfm_r2_log": m_sfm["mean_r2_log_ppm"],
            "sfm_mae_ppm": m_sfm["mean_mae_ppm_all"],
            "pls_macro_f1": m_pls["macro_f1"],
            "pls_micro_f1": m_pls["micro_f1"],
            "pls_r2_log": m_pls["mean_r2_log_ppm"],
            "pls_mae_ppm": m_pls["mean_mae_ppm_all"],
        })
        print(
            f"  {mode_label:<28} | SFM F1={m_sfm['macro_f1']:.3f} R2(log)={m_sfm['mean_r2_log_ppm']:.3f} | "
            f"PLSR F1={m_pls['macro_f1']:.3f} R2(log)={m_pls['mean_r2_log_ppm']:.3f}"
        )

    sfm_clipped = np.minimum(np.maximum(sfm_te_log_np, 0.0), max_log_cap[None, :])
    pls_clipped = np.minimum(np.maximum(pls_te_log, 0.0), max_log_cap[None, :])
    np.savez_compressed(
        args.project_dir / "outputs" / "test_predictions.npz",
        formulas=np.array(formulas),
        y_cls_true=te["y_cls"],
        y_ppm_true=te["y_ppm"],
        usable_ppm=te["usable_ppm"],
        sfm_prob=sfm_te_prob,
        sfm_pred_ppm=np.where(sfm_te_prob >= sfm_thresholds[None, :], np.expm1(sfm_clipped), 0.0),
        sfm_thresholds=sfm_thresholds,
        pls_scores=pls_te_scores,
        pls_pred_ppm=np.where(pls_te_scores >= pls_thresholds[None, :], np.expm1(pls_clipped), 0.0),
        pls_thresholds=pls_thresholds,
    )

    out_json = {
        "n_train10_rows": int(len(tr["spectra"])),
        "n_val_rows": int(len(va["spectra"])),
        "n_test_rows": int(len(te["spectra"])),
        "n_targets": n_targets,
        "formulas": formulas,
        "head_history": head_history,
        "sfm_thresholds": [round(float(x), 3) for x in sfm_thresholds],
        "pls_thresholds": [round(float(x), 3) for x in pls_thresholds],
        "sfm_test": sfm_test_metrics,
        "pls_test": pls_test_metrics,
        "stress_tests": stress_results,
    }
    res_path = args.project_dir / "outputs" / "benchmark_results.json"
    res_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved complete benchmark & stress-test results to {res_path}")


if __name__ == "__main__":
    main()
