"""Step 3: Self-Supervised Pre-Training of the 1D Spectral Foundation Model (MAE)."""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import umap

from model_sfm import SpectralFoundationModel, sample_spectral_mask


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_unlabeled_shards(shard_paths):
    """Load spectra and valid_mask arrays from local HDF5 shards into RAM."""
    specs_list, mask_list = [], []
    wn = None
    for p in shard_paths:
        with h5py.File(p, "r") as f:
            if wn is None:
                wn = f["wavenumbers"][:]
            specs_list.append(f["spectra"][:])
            mask_list.append(f["valid_mask"][:])
    spectra = np.concatenate(specs_list, axis=0)      # (N, 257) float32
    valid_mask = np.concatenate(mask_list, axis=0)    # (N, 257) uint8
    return spectra, valid_mask, wn


def load_dominant_gas_tags(h5_path: Path, schema_path: Path, max_rows: int = 4000):
    """Extract dominant non-background gas label for UMAP/t-SNE visualization only."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    cid_to_formula = {}
    for t in schema["targets"]:
        for cid in t["component_ids"]:
            cid_to_formula[cid] = t["formula"]

    with h5py.File(h5_path, "r") as f:
        specs = f["spectra"][:max_rows]
        vmask = f["valid_mask"][:max_rows]
        offsets = f["component_offsets"][:max_rows + 1]
        cids = f["component_ids"][:offsets[-1]]
        ppms = f["component_ppm"][:offsets[-1]]

    dominant_labels = []
    n_gases = []
    co2_ppm = []
    for i in range(max_rows):
        a, b = int(offsets[i]), int(offsets[i + 1])
        row_cids = cids[a:b]
        row_ppms = ppms[a:b]
        n_gases.append(b - a)

        # Track CO2 concentration for continuous color mapping
        co2_val = 0.0
        non_bg = []
        has_co2 = False
        has_h2o = False
        for cid, p in zip(row_cids, row_ppms):
            fm = cid_to_formula.get(int(cid))
            if fm == "CO2":
                has_co2 = True
                if not np.isnan(p):
                    co2_val += float(p)
            elif fm == "H2O":
                has_h2o = True
            elif fm is not None:
                val = float(p) if not np.isnan(p) else 10.0
                non_bg.append((val, fm))
        co2_ppm.append(co2_val)

        if non_bg:
            non_bg.sort(reverse=True)
            dominant_labels.append(non_bg[0][1])
        elif has_co2 and has_h2o:
            dominant_labels.append("CO2+H2O_Air")
        elif has_co2:
            dominant_labels.append("CO2_Only")
        elif has_h2o:
            dominant_labels.append("H2O_Only")
        else:
            dominant_labels.append("Other/Clean")

    return (
        specs,
        vmask,
        np.array(dominant_labels),
        np.array(n_gases, dtype=np.int32),
        np.array(co2_ppm, dtype=np.float32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-data", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--n-pretrain-shards", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Pretrain shards: {args.n_pretrain_shards} | Epochs: {args.epochs}")

    t_load = time.time()
    pretrain_paths = [args.local_data / f"spectra_{i:04d}.h5" for i in range(args.n_pretrain_shards)]
    x_train, m_train, wn = load_unlabeled_shards(pretrain_paths)

    # Validation set: first 15,000 rows (5,000 groups) of spectra_0090.h5
    with h5py.File(args.local_data / "spectra_0090.h5", "r") as f:
        x_val = f["spectra"][:15000]
        m_val = f["valid_mask"][:15000]

    print(
        f"[OK] Loaded {len(x_train):,} train & {len(x_val):,} val spectra into RAM "
        f"in {time.time() - t_load:.1f}s"
    )

    # Compute absorption normalization stats strictly on pretrain valid channels
    sample_idx = np.random.choice(len(x_train), size=min(100000, len(x_train)), replace=False)
    abs_sample = (1.0 - x_train[sample_idx])[m_train[sample_idx].astype(bool)]
    abs_mean = float(abs_sample.mean())
    abs_std = float(abs_sample.std())
    print(f"[INFO] Pretrain absorption stats (valid only): mean={abs_mean:.5f}, std={abs_std:.5f}")

    model = SpectralFoundationModel(
        wavenumbers=torch.from_numpy(wn),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.d_model * 3,
        dropout=0.1,
        abs_mean=abs_mean,
        abs_std=abs_std,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] SpectralFoundationModel parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    n_train = len(x_train)
    steps_per_epoch = n_train // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.15,
        anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_path = args.project_dir / "checkpoints" / "sfm_backbone.pt"
    history = []
    best_val_rmse = float("inf")

    # Pre-generate deterministic validation mask (22.5% of valid channels)
    rng_val = torch.Generator(device=device).manual_seed(args.seed + 999)
    val_bs = 512

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n_train)
        running_loss = 0.0

        for step in range(steps_per_epoch):
            idx = perm[step * args.batch_size : (step + 1) * args.batch_size]
            xb = torch.from_numpy(x_train[idx]).to(device, non_blocking=True)
            mb = torch.from_numpy(m_train[idx]).to(device, non_blocking=True).bool()
            mae_mask = sample_spectral_mask(mb, min_ratio=0.15, max_ratio=0.30)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                loss, _ = model.forward_mae(xb, mb, mae_mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        train_loss = running_loss / steps_per_epoch

        # Validation evaluation in raw transmittance units
        model.eval()
        val_sq_err = 0.0
        val_abs_err = 0.0
        val_count = 0
        torch.manual_seed(args.seed + 100)
        with torch.no_grad():
            for s in range(0, len(x_val), val_bs):
                xb = torch.from_numpy(x_val[s : s + val_bs]).to(device)
                mb = torch.from_numpy(m_val[s : s + val_bs]).to(device).bool()
                mae_mask = sample_spectral_mask(mb, min_ratio=0.15, max_ratio=0.30)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    _, pred_norm = model.forward_mae(xb, mb, mae_mask)
                pred_t = model.denormalize_to_transmittance(pred_norm.float())
                active = mae_mask & mb
                err = (pred_t - xb)[active]
                val_sq_err += float((err * err).sum().item())
                val_abs_err += float(err.abs().sum().item())
                val_count += int(active.sum().item())

        val_rmse = float(np.sqrt(val_sq_err / max(val_count, 1)))
        val_mae = float(val_abs_err / max(val_count, 1))
        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        rec = {
            "epoch": epoch,
            "train_norm_mse": round(train_loss, 6),
            "val_masked_rmse_T": round(val_rmse, 6),
            "val_masked_mae_T": round(val_mae, 6),
            "lr": lr_now,
            "epoch_sec": round(elapsed, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Norm-MSE: {train_loss:.5f} | "
            f"Val Masked RMSE(T): {val_rmse:.5f} | "
            f"Val Masked MAE(T): {val_mae:.5f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "d_model": args.d_model,
                        "nhead": args.nhead,
                        "num_layers": args.num_layers,
                        "dim_feedforward": args.d_model * 3,
                        "dropout": 0.1,
                        "abs_mean": abs_mean,
                        "abs_std": abs_std,
                    },
                    "wavenumbers": wn,
                    "best_val_rmse_T": best_val_rmse,
                    "n_pretrain_spectra": n_train,
                },
                ckpt_path,
            )

    # Save training history
    hist_path = args.project_dir / "outputs" / "pretrain_history.json"
    hist_path.write_text(
        json.dumps(
            {
                "n_pretrain_spectra": n_train,
                "n_params": n_params,
                "best_val_masked_rmse_T": best_val_rmse,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] Saved best SFM backbone to {ckpt_path} (best Val Masked RMSE={best_val_rmse:.5f})")

    # Reload best weights for reconstruction samples & UMAP/t-SNE embeddings
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    schema_path = args.project_dir / "configs" / "label_schema.json"
    emb_specs, emb_vmask, dom_labels, n_gases, co2_ppm = load_dominant_gas_tags(
        args.local_data / "spectra_0090.h5", schema_path, max_rows=4000
    )

    # 1) Save 12 diverse masked reconstruction examples for interactive plotting
    torch.manual_seed(args.seed + 2026)
    pick_idx = np.linspace(0, 2000, 12, dtype=int)
    xb = torch.from_numpy(emb_specs[pick_idx]).to(device)
    mb = torch.from_numpy(emb_vmask[pick_idx]).to(device).bool()
    mae_m = sample_spectral_mask(mb, min_ratio=0.20, max_ratio=0.25)
    with torch.no_grad():
        _, pred_norm = model.forward_mae(xb, mb, mae_m)
        pred_t = model.denormalize_to_transmittance(pred_norm.float())

    np.savez_compressed(
        args.project_dir / "outputs" / "reconstruction_samples.npz",
        wavenumbers=wn,
        raw_spectra=emb_specs[pick_idx],
        valid_mask=emb_vmask[pick_idx],
        mae_mask=mae_m.cpu().numpy().astype(np.uint8),
        recon_spectra=pred_t.cpu().numpy(),
        dominant_labels=dom_labels[pick_idx],
        n_gases=n_gases[pick_idx],
    )
    print("[OK] Saved 12 reconstruction samples to outputs/reconstruction_samples.npz")

    # 2) Extract 384-d unlabeled embeddings and compute UMAP + t-SNE
    t_emb = time.time()
    all_embs = []
    with torch.no_grad():
        for s in range(0, len(emb_specs), 512):
            xb = torch.from_numpy(emb_specs[s : s + 512]).to(device)
            mb = torch.from_numpy(emb_vmask[s : s + 512]).to(device).bool()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                e = model.extract_embedding(xb, mb)
            all_embs.append(e.cpu().numpy())
    embs = np.concatenate(all_embs, axis=0)

    reducer_umap = umap.UMAP(n_neighbors=25, min_dist=0.15, random_state=args.seed)
    umap_2d = reducer_umap.fit_transform(embs)

    tsne_2d = TSNE(n_components=2, perplexity=35, random_state=args.seed, init="pca").fit_transform(embs)

    # Quantitative clustering metric: silhouette score on CO2 presence vs absence (unsupervised check)
    co2_bin = (co2_ppm > 50.0).astype(int)
    sil_co2 = float(silhouette_score(embs, co2_bin, sample_size=2000, random_state=args.seed))
    low_high_n = (n_gases >= 4).astype(int)
    sil_card = float(silhouette_score(embs, low_high_n, sample_size=2000, random_state=args.seed))
    print(
        f"[OK] Extracted embeddings {embs.shape} + UMAP/t-SNE in {time.time() - t_emb:.1f}s | "
        f"Unsupervised Silhouette (CO2 present): {sil_co2:.3f}, (Mixture complexity): {sil_card:.3f}"
    )

    np.savez_compressed(
        args.project_dir / "outputs" / "latent_embeddings.npz",
        umap_2d=umap_2d.astype(np.float32),
        tsne_2d=tsne_2d.astype(np.float32),
        dominant_labels=dom_labels,
        n_gases=n_gases,
        co2_ppm=co2_ppm,
        sil_co2=np.array([sil_co2], dtype=np.float32),
        sil_card=np.array([sil_card], dtype=np.float32),
    )
    print("[OK] Saved outputs/latent_embeddings.npz")


if __name__ == "__main__":
    main()
