"""Build a self-contained, offline interactive HTML technical report for Task 1."""

import argparse
import html
import json
from pathlib import Path

import numpy as np
from plotly.offline import get_plotlyjs


def to_py(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    return obj


def build_report(project_dir: Path, out_html: Path) -> None:
    out_dir = project_dir / "outputs"
    cfg_dir = project_dir / "configs"

    schema = json.loads((cfg_dir / "label_schema.json").read_text(encoding="utf-8"))
    pretrain = json.loads((out_dir / "pretrain_history.json").read_text(encoding="utf-8"))
    bench = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    llm_scenarios = json.loads((out_dir / "llm_scenarios.json").read_text(encoding="utf-8"))
    hitran_sum = json.loads((out_dir / "hitran_sim_summary.json").read_text(encoding="utf-8"))

    recon_npz = np.load(out_dir / "reconstruction_samples.npz", allow_pickle=True)
    emb_npz = np.load(out_dir / "latent_embeddings.npz", allow_pickle=True)
    hitran_npz = np.load(out_dir / "hitran_sim_demo.npz", allow_pickle=True)

    # Prepare JSON payload for interactive Plotly charts
    # Subsample HITRAN HR (2001 pts -> every 2nd pt = 1001 pts) for snappy browser rendering
    step_h = 2
    hitran_payload = {
        "wn": np.round(hitran_npz["wn_hr"][::step_h], 2).tolist(),
        "hr": np.round(hitran_npz["trans_hr"][::step_h], 4).tolist(),
        "r40": np.round(hitran_npz["trans_40"][::step_h], 4).tolist(),
        "r70": np.round(hitran_npz["trans_70"][::step_h], 4).tolist(),
        "pert": np.round(hitran_npz["trans_40_perturbed"][::step_h], 4).tolist(),
    }

    recon_samples = []
    wn_sfm = np.round(recon_npz["wavenumbers"], 1).tolist()
    for i in range(len(recon_npz["raw_spectra"])):
        recon_samples.append({
            "idx": i,
            "label": str(recon_npz["dominant_labels"][i]),
            "n_gases": int(recon_npz["n_gases"][i]),
            "raw": np.round(recon_npz["raw_spectra"][i], 4).tolist(),
            "recon": np.round(recon_npz["recon_spectra"][i], 4).tolist(),
            "valid": recon_npz["valid_mask"][i].astype(int).tolist(),
            "mae": recon_npz["mae_mask"][i].astype(int).tolist(),
        })

    # Subsample 2,500 points for smooth interactive UMAP & t-SNE scatter plots
    n_emb = min(2500, len(emb_npz["umap_2d"]))
    emb_payload = {
        "umap_x": np.round(emb_npz["umap_2d"][:n_emb, 0], 3).tolist(),
        "umap_y": np.round(emb_npz["umap_2d"][:n_emb, 1], 3).tolist(),
        "tsne_x": np.round(emb_npz["tsne_2d"][:n_emb, 0], 3).tolist(),
        "tsne_y": np.round(emb_npz["tsne_2d"][:n_emb, 1], 3).tolist(),
        "labels": [str(x) for x in emb_npz["dominant_labels"][:n_emb]],
        "co2_ppm": np.round(emb_npz["co2_ppm"][:n_emb], 1).tolist(),
        "n_gases": emb_npz["n_gases"][:n_emb].astype(int).tolist(),
        "sil_co2": round(float(emb_npz["sil_co2"][0]), 3),
        "sil_card": round(float(emb_npz["sil_card"][0]), 3),
    }

    payload = {
        "pretrain": pretrain,
        "wn_sfm": wn_sfm,
        "recon_samples": recon_samples,
        "embeddings": emb_payload,
        "benchmark": bench,
        "hitran": hitran_payload,
    }

    # Build 16-gas comparative benchmark HTML table rows
    sfm_by_g = {r["formula"]: r for r in bench["sfm_test"]["per_gas"]}
    pls_by_g = {r["formula"]: r for r in bench["pls_test"]["per_gas"]}
    gas_rows_html = []
    for fm in bench["formulas"]:
        s = sfm_by_g[fm]
        p = pls_by_g[fm]
        f1_diff = s["f1"] - p["f1"]
        f1_badge = (
            f'<span class="pos">+{f1_diff:.3f}</span>'
            if f1_diff >= 0
            else f'<span class="neg">{f1_diff:.3f}</span>'
        )
        mae_diff = s["mae_ppm_all"] - p["mae_ppm_all"]
        mae_badge = (
            f'<span class="pos">{mae_diff:+.1f}</span>'
            if mae_diff <= 0
            else f'<span class="neg">{mae_diff:+.1f}</span>'
        )
        gas_rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(fm)}</strong></td>"
            f"<td>{s['support_test']:,}</td>"
            f"<td><strong>{s['f1']:.3f}</strong></td>"
            f"<td>{p['f1']:.3f}</td>"
            f"<td>{f1_badge}</td>"
            f"<td>{s['roc_auc']:.3f}</td>"
            f"<td><strong>{s['r2_ppm']:.3f}</strong></td>"
            f"<td>{p['r2_ppm']:.3f}</td>"
            f"<td><strong>{s['mae_ppm_all']:.1f}</strong></td>"
            f"<td>{p['mae_ppm_all']:.1f} ({mae_badge})</td>"
            f"</tr>"
        )

    # Build Stress-Test summary HTML rows
    stress_rows_html = []
    for st in bench["stress_tests"]:
        win_f1 = "SFM" if st["sfm_macro_f1"] >= st["pls_macro_f1"] else "PLSR"
        win_r2 = "SFM" if st["sfm_r2_log"] >= st["pls_r2_log"] else "PLSR"
        stress_rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(st['label'])}</strong></td>"
            f"<td><strong>{st['sfm_macro_f1']:.3f}</strong></td>"
            f"<td>{st['pls_macro_f1']:.3f}</td>"
            f"<td><strong>{st['sfm_r2_log']:.3f}</strong></td>"
            f"<td>{st['pls_r2_log']:.3f}</td>"
            f"<td><strong>{st['sfm_mae_ppm']:.1f}</strong></td>"
            f"<td>{st['pls_mae_ppm']:.1f}</td>"
            f"<td><span class='pill {win_f1.lower()}'>{win_f1}</span> / <span class='pill {win_r2.lower()}'>{win_r2}</span></td>"
            f"</tr>"
        )

    # Build LLM Advisory Scenario cards
    llm_cards_html = []
    for sc in llm_scenarios:
        sev = sc["overall_status"]
        sev_cls = {"CRITICAL": "crit", "WARNING": "warn", "NORMAL": "ok"}.get(sev, "ok")
        gt_str = ", ".join(f"{k}: {v} ppm" for k, v in sc["ground_truth_ppm"].items()) or "Clean Air"
        det_badges = " ".join(
            f'<span class="det-chip {d["severity"].lower()}">{html.escape(d["formula"])}: {d["pred_ppm"]} ppm ({d["confidence"]*100:.0f}%)</span>'
            for d in sc["detections"]
        ) or '<span class="det-chip nominal">No Target Gas Above Threshold</span>'
        adv_html = html.escape(sc["advisory_response"]).replace("\n", "<br>")
        llm_cards_html.append(
            f'<div class="llm-card {sev_cls}">'
            f'  <div class="llm-head">'
            f'    <div><span class="sev-badge {sev_cls}">{sev}</span> <strong>{html.escape(sc["scenario"])}</strong></div>'
            f'    <span class="muted">Test Row #{sc["test_row_index"]} &middot; {html.escape(sc["engine"])}</span>'
            f'  </div>'
            f'  <div class="llm-meta"><strong>SFM Predictions:</strong> {det_badges}</div>'
            f'  <div class="llm-meta"><strong>Ground Truth (Held-out Test):</strong> <code>{html.escape(gt_str)}</code></div>'
            f'  <div class="llm-body">{adv_html}</div>'
            f'</div>'
        )

    sfm_t = bench["sfm_test"]
    pls_t = bench["pls_test"]
    f1_gain_pct = (sfm_t["macro_f1"] - pls_t["macro_f1"]) / max(pls_t["macro_f1"], 1e-6) * 100.0
    mae_red_pct = (pls_t["mean_mae_ppm_all"] - sfm_t["mean_mae_ppm_all"]) / max(pls_t["mean_mae_ppm_all"], 1e-6) * 100.0
    last_ep = pretrain["history"][-1]

    template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Si-Ware Systems — Task 1: Self-Supervised Spectral Foundation Model (SFM)</title>
<style>
  :root {
    --bg: #050C1A; --card: #0B1933; --panel: #071226;
    --border: rgba(112, 197, 215, 0.22);
    --cyan: #70C5D7; --blue: #38BDF8; --green: #34D399;
    --amber: #FBBF24; --rose: #FB7185; --purple: #A78BFA;
    --text: #F1F5F9; --soft: #CBD5E1; --muted: #94A3B8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; color: var(--text); line-height: 1.62;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at top right, #0E254D 0%, var(--bg) 52%);
  }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 26px 22px 72px; }
  .nav {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px;
    position: sticky; top: 0; z-index: 50; padding: 10px 14px;
    background: rgba(5, 12, 26, 0.90); backdrop-filter: blur(8px);
    border: 1px solid var(--border); border-radius: 12px;
  }
  .nav a {
    color: var(--soft); text-decoration: none; font-size: 12.5px; font-weight: 600;
    padding: 5px 11px; border-radius: 8px; transition: all 0.15s;
  }
  .nav a:hover { background: rgba(112, 197, 215, 0.15); color: #FFF; }
  .hero {
    background: linear-gradient(135deg, rgba(16, 38, 78, 0.94), rgba(7, 17, 36, 0.96));
    border: 1px solid var(--border); border-radius: 18px; padding: 28px 30px; margin-bottom: 22px;
  }
  .badge {
    display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 11px; font-weight: 700;
    letter-spacing: 0.6px; text-transform: uppercase; background: rgba(112, 197, 215, 0.14);
    color: var(--cyan); border: 1px solid rgba(112, 197, 215, 0.35); margin-bottom: 10px;
  }
  h1 { margin: 0 0 8px; font-size: 28px; color: #FFF; }
  .sub { margin: 0 0 18px; color: var(--soft); font-size: 14.5px; max-width: 980px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 14px; }
  .kpi {
    background: rgba(6, 14, 30, 0.80); border: 1px solid var(--border); border-radius: 14px;
    padding: 15px 16px; position: relative; overflow: hidden;
  }
  .kpi::before { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px; background: linear-gradient(90deg, var(--cyan), var(--blue)); }
  .kpi.green::before { background: linear-gradient(90deg, #10B981, var(--green)); }
  .kpi.amber::before { background: linear-gradient(90deg, #F59E0B, var(--amber)); }
  .kpi.purple::before { background: linear-gradient(90deg, #8B5CF6, var(--purple)); }
  .kpi-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.65px; color: var(--muted); font-weight: 700; }
  .kpi-val { font-size: 24px; font-weight: 800; font-family: 'Cascadia Code', Consolas, monospace; margin: 4px 0; color: #FFF; }
  .kpi-sub { font-size: 12px; color: var(--muted); }
  .card {
    background: rgba(11, 25, 51, 0.86); border: 1px solid var(--border); border-radius: 16px;
    padding: 22px 24px; margin-bottom: 22px;
  }
  .card h2 { margin: 0 0 6px; font-size: 20px; color: #FFF; }
  .card h3 { margin: 16px 0 8px; font-size: 15.5px; color: var(--cyan); }
  .desc { margin: 0 0 14px; color: var(--soft); font-size: 13.8px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
  .info-box {
    background: rgba(6, 14, 30, 0.72); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; font-size: 13.4px;
  }
  .info-box strong { color: var(--cyan); }
  .eq-box {
    background: rgba(5, 12, 26, 0.85); border-left: 3px solid var(--cyan); border-radius: 8px;
    padding: 11px 15px; margin: 12px 0; font-family: 'Cascadia Code', Consolas, monospace; font-size: 12.8px; color: #E2E8F0;
  }
  .plot-box {
    background: var(--panel); border: 1px solid rgba(112, 197, 215, 0.18); border-radius: 12px;
    padding: 10px; margin-top: 12px;
  }
  .ctrl-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 8px 0 6px; font-size: 13px; color: var(--soft); }
  select, button.tab-btn {
    background: #0D2042; color: #FFF; border: 1px solid rgba(112, 197, 215, 0.35);
    border-radius: 8px; padding: 6px 12px; font-size: 12.8px; cursor: pointer;
  }
  button.tab-btn.active { background: var(--cyan); color: #050C1A; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid rgba(112, 197, 215, 0.14); text-align: left; }
  th { color: var(--cyan); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.45px; background: rgba(6, 14, 30, 0.7); }
  .tbl-wrap { overflow-x: auto; }
  .pos { color: var(--green); font-weight: 700; }
  .neg { color: var(--rose); font-weight: 700; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .pill.sfm { background: rgba(52, 211, 153, 0.18); color: var(--green); }
  .pill.plsr { background: rgba(251, 191, 36, 0.18); color: var(--amber); }
  .llm-card {
    background: rgba(6, 14, 30, 0.78); border: 1px solid var(--border); border-left: 4px solid var(--cyan);
    border-radius: 12px; padding: 14px 16px; margin-bottom: 12px;
  }
  .llm-card.crit { border-left-color: var(--rose); }
  .llm-card.warn { border-left-color: var(--amber); }
  .llm-card.ok { border-left-color: var(--green); }
  .llm-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .sev-badge { padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 800; margin-right: 6px; }
  .sev-badge.crit { background: rgba(251, 113, 133, 0.2); color: var(--rose); }
  .sev-badge.warn { background: rgba(251, 191, 36, 0.2); color: var(--amber); }
  .sev-badge.ok { background: rgba(52, 211, 153, 0.2); color: var(--green); }
  .llm-meta { font-size: 12.6px; color: var(--soft); margin: 5px 0; }
  .llm-body { font-size: 13.2px; color: #E2E8F0; background: rgba(11, 25, 51, 0.7); padding: 10px 12px; border-radius: 8px; margin-top: 8px; }
  .det-chip { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11.5px; margin: 2px 4px 2px 0; font-family: Consolas, monospace; }
  .det-chip.critical { background: rgba(251, 113, 133, 0.22); color: #FDA4AF; }
  .det-chip.warning { background: rgba(251, 191, 36, 0.22); color: #FDE68A; }
  .det-chip.nominal { background: rgba(52, 211, 153, 0.18); color: #6EE7B7; }
  code { background: rgba(112, 197, 215, 0.12); padding: 1px 6px; border-radius: 5px; font-family: Consolas, monospace; font-size: 12px; }
  .muted { color: var(--muted); font-size: 12px; }
  .footer { text-align: center; color: var(--muted); font-size: 12.5px; margin-top: 24px; }
  @media (max-width: 920px) {
    .kpi-grid, .grid-2, .grid-3 { grid-template-columns: 1fr; }
  }
</style>
<script>__PLOTLY_JS__</script>
</head>
<body>
<div class="wrap">
  <div class="nav">
    <a href="#step1">1. Research &amp; Spec</a>
    <a href="#step2">2. HITRAN Physics (+Bonus)</a>
    <a href="#step3">3. SSL Pre-Training &amp; Embeddings</a>
    <a href="#step4">4. 10% Multi-Gas Head &amp; LLM</a>
    <a href="#step5">5. PLSR Benchmark &amp; OOD Stress</a>
  </div>

  <div class="hero">
    <span class="badge">ITI &times; Si-Ware Systems Physical AI Fellowship &middot; Task 1</span>
    <h1>Self-Supervised Spectral Foundation Model (SFM) for Multi-Gas FTIR Sensing</h1>
    <p class="sub">
      End-to-end physics-aware <strong>1D Spectral Transformer Masked Autoencoder</strong> pre-trained on <strong>__N_PRETRAIN__ unlabeled broadband FTIR spectra</strong>
      (<code>2083–7143 cm⁻¹</code>, 257 channels, strict zero <code>group_id</code> leakage), evaluated with a <strong>100% frozen backbone</strong> using only
      <strong>10% labeled data</strong> across 16 target gases against a classical PLSR baseline, augmented with a live <strong>HITRAN (hapi.py)</strong> simulator and an <strong>LLM Safety Advisor</strong>.
    </p>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-lbl">Masked Recon MAE (Val)</div>
        <div class="kpi-val">__VAL_MAE__</div>
        <div class="kpi-sub">Transmittance RMSE: __VAL_RMSE__ (15–30% masked)</div>
      </div>
      <div class="kpi green">
        <div class="kpi-lbl">SFM vs. PLSR Macro-F1</div>
        <div class="kpi-val">__SFM_F1__ vs __PLS_F1__</div>
        <div class="kpi-sub">__F1_GAIN__% gain on 16 gases (10% labels)</div>
      </div>
      <div class="kpi amber">
        <div class="kpi-lbl">SFM vs. PLSR Quant R&sup2; / MAE</div>
        <div class="kpi-val">__SFM_R2__ / __SFM_MAE__</div>
        <div class="kpi-sub">PLSR: R&sup2;=__PLS_R2__, MAE=__PLS_MAE__ ppm (__MAE_RED__% lower)</div>
      </div>
      <div class="kpi purple">
        <div class="kpi-lbl">Bonus HITRAN Pipeline</div>
        <div class="kpi-val">10 Gases Live</div>
        <div class="kpi-sub">&gt;500k HITRAN lines &middot; 40/70 cm⁻¹ Sinc ILS</div>
      </div>
    </div>
  </div>

  <!-- STEP 1 -->
  <div class="card" id="step1">
    <h2>Step 1: Conceptual Research &amp; Architectural Specification [20%]</h2>
    <p class="desc">
      Why Self-Supervised Spectral Foundation Models (SFMs) fundamentally outperform conventional supervised deep learning and linear chemometrics for real-world MEMS FTIR multi-gas sensing.
    </p>
    <div class="grid-3">
      <div class="info-box">
        <strong>1. Representation Learning &amp; Data Efficiency</strong><br>
        Labeling multi-gas mixtures with certified reference analyzers (GC-MS / laboratory FTIR) is prohibitively expensive. Supervised CNNs/MLPs trained from scratch overfit to spurious correlations when labeled mixtures are scarce. Pre-training a 1D Transformer on hundreds of thousands of unlabeled spectra learns a reusable chemical latent space, enabling a frozen backbone + lightweight head to generalize from only <strong>10% labeled data</strong>.
      </div>
      <div class="info-box">
        <strong>2. Cross-Sensor Adaptability</strong><br>
        Unlike standard 1D CNNs tied to fixed pixel strides and discrete channel indices, our backbone anchors every token to its physical wavenumber via <strong>Continuous Fourier Wavenumber Positional Encoding</strong> (<code>2083–7143 cm⁻¹</code>) and handles variable dead/saturated regions via native Transformer <code>key_padding_mask</code>. This enables seamless adaptation across FTIR instruments with different resolution limits, dead pixels, or spectral grids.
      </div>
      <div class="info-box">
        <strong>3. Physical Signatures vs. System Noise</strong><br>
        By masking <strong>15%–30%</strong> of valid channels using <strong>hybrid contiguous spans (2–5 channels) + point masking</strong>, the model cannot cheat via trivial local linear interpolation. To reconstruct a hidden absorption peak, self-attention must exploit long-range molecular physics — linking fundamental vibrational bands with their rotational P/Q/R branches, overtones, and combination bands — while naturally ignoring zero-mean Gaussian noise and slow non-stationary baseline drift.
      </div>
    </div>
    <h3>Data Governance &amp; Zero-Leakage Protocol</h3>
    <div class="eq-box">
      Pre-train Pool: shards 0000–0019 (600,000 unlabeled spectra / 200,000 groups) &nbsp;|&nbsp;
      Downstream 10% Train: shard 0080 (30,000 rows / 10,000 groups) &nbsp;|&nbsp;
      Val: shard 0090 (15,000 rows) &nbsp;|&nbsp;
      Held-Out Test: shard 0099 (15,000 rows) &nbsp;|&nbsp;
      Verified group_id overlap = 0
    </div>
    <div class="grid-2">
      <div class="info-box">
        <strong>Strict Validity Mask Enforcement:</strong> Across audited shards, <code>23.82%</code> of channels are unusable (<code>valid_mask == 0</code>, placeholder value <code>1.0</code>). Unusable channels are zeroed post-absorption transform (<code>A = 1 - T</code>), excluded from Transformer attention via <code>src_key_padding_mask</code>, excluded from MAE masking, and omitted from every loss and metric.
      </div>
      <div class="info-box">
        <strong>Complete-PPM Regression Integrity (83% Filter):</strong> All 100% of rows contribute to unlabeled pre-training and multi-label gas detection. Concentration regression (<code>log1p(ppm)</code>) is fitted and evaluated exclusively on the <code>83.0%</code> complete-ppm rows, preventing <code>optical_depth_scale</code>-only (<code>NaN</code> ppm) entries from corrupting regression gradients.
      </div>
    </div>
  </div>

  <!-- STEP 2 BONUS -->
  <div class="card" id="step2">
    <h2>Step 2 (Bonus): Live HITRAN Data Sourcing &amp; FTIR Physical Simulation [+25%]</h2>
    <p class="desc">
      Implemented in <code>src/hitran_simulator.py</code> using <code>hapi.py</code> (HITRAN Application Programming Interface) to fetch line-by-line transitions over <code>2000–4000 cm⁻¹</code> for 10 target gases (<code>H2O, CO2, O3, N2O, CO, CH4, NO, SO2, NO2, NH3</code>; &gt;500,000 parsed lines), combine randomized N-gas mixtures (<code>0 &le; N &le; 10</code>) via the Beer-Lambert law, convolve with an analytical FTIR boxcar <code>sinc</code> Instrumental Line Shape (ILS) at <code>40 cm⁻¹</code> and <code>70 cm⁻¹</code> resolution, and inject baseline drift, x-axis wavenumber jitter, and multiplicative/additive Gaussian noise (SNR 500–3000).
    </p>
    <div class="eq-box">
      T_HR(&nu;) = exp(&minus;&Sigma;_j &sigma;_j(&nu;) &middot; c_j &middot; n_0 &middot; L) &nbsp;&nbsp;&rarr;&nbsp;&nbsp;
      T_FTIR(&nu;) = (T_HR * ILS_sinc)(&nu;), &nbsp; ILS_sinc(&Delta;&nu;) = 2 L_OPD sinc(2 L_OPD &Delta;&nu;), &nbsp; FWHM = 0.6034 / L_OPD
    </div>
    <div class="plot-box"><div id="plot_hitran" style="height:430px;"></div></div>
    <p class="muted" style="margin-top:8px;">
      Demo mixture (L = __HITRAN_L__ cm): <code>__HITRAN_MIX__</code> &middot; Perturbation: <code>__HITRAN_PERT__</code> &middot; Generated batch: <code>__HITRAN_N__</code> randomized 0–10 gas mixtures (SNR range: __HITRAN_SNR__).
    </p>
  </div>

  <!-- STEP 3 -->
  <div class="card" id="step3">
    <h2>Step 3: Self-Supervised Pre-Training &amp; Representation Quality [30%]</h2>
    <p class="desc">
      A 4-layer, 4-head <strong>1D Spectral Transformer MAE</strong> (<code>d_model = 128</code>, <code>711,937</code> parameters) was pre-trained for 8 epochs on <strong>600,000 unlabeled spectra</strong> using mixed precision (<code>fp16</code>) on an NVIDIA Tesla T4 GPU. Validation masked reconstruction MAE dropped smoothly from <code>0.00679</code> to <code>__VAL_MAE__</code> in transmittance units.
    </p>
    <div class="grid-2">
      <div class="plot-box"><div id="plot_pretrain" style="height:360px;"></div></div>
      <div class="plot-box">
        <div class="ctrl-bar">
          <strong>Interactive Masked Reconstruction Viewer:</strong>
          <label for="reconSel">Validation Spectrum:</label>
          <select id="reconSel"></select>
        </div>
        <div id="plot_recon" style="height:320px;"></div>
      </div>
    </div>

    <h3>Unlabeled Latent Space Clustering (UMAP &amp; t-SNE)</h3>
    <p class="desc">
      To verify representation quality without using any labels, 384-d pooled embeddings (<code>[CLS] + Masked Mean + Masked Max</code>) were extracted from 4,000 held-out validation spectra and projected via UMAP and t-SNE. The model organically separates CO₂-bearing air backgrounds (Unsupervised Silhouette = <strong>__SIL_CO2__</strong>) and groups overlapping gas families by shared ro-vibrational structure.
    </p>
    <div class="ctrl-bar">
      <strong>Projection:</strong>
      <button class="tab-btn active" id="btnUmap" onclick="setEmbProj('umap')">UMAP 2D</button>
      <button class="tab-btn" id="btnTsne" onclick="setEmbProj('tsne')">t-SNE 2D</button>
      <strong style="margin-left:14px;">Color By:</strong>
      <button class="tab-btn active" id="btnColGas" onclick="setEmbColor('gas')">Dominant Gas</button>
      <button class="tab-btn" id="btnColCo2" onclick="setEmbColor('co2')">CO₂ Concentration (ppm)</button>
      <button class="tab-btn" id="btnColN" onclick="setEmbColor('ngas')">Mixture Size (N gases)</button>
    </div>
    <div class="plot-box"><div id="plot_emb" style="height:460px;"></div></div>
  </div>

  <!-- STEP 4 -->
  <div class="card" id="step4">
    <h2>Step 4: Frozen-Backbone Multi-Gas Head (10% Data) &amp; LLM Advisory Layer [30%]</h2>
    <p class="desc">
      The pre-trained Transformer backbone was <strong>100% frozen</strong> (verified via <code>requires_grad == False</code> assertion) and topped with a lightweight <strong>Per-Gas Cross-Attention Head</strong> (<code>122,656</code> trainable parameters) where each of the 16 target gases learns a dedicated query vector attending over the 257 contextual spectral tokens. Trained strictly on <strong>10% labeled data</strong> (30,000 rows, shard <code>0080</code>) with validation-tuned F1 thresholds.
    </p>
    <h3>Application Scenarios — LLM Safety &amp; Ventilation Advisor (Live Held-Out Test Samples)</h3>
    __LLM_CARDS__
  </div>

  <!-- STEP 5 -->
  <div class="card" id="step5">
    <h2>Step 5: Benchmark vs. Classical PLSR Baseline &amp; OOD Stress Testing [25%]</h2>
    <p class="desc">
      Head-to-head evaluation against a classical <strong>32-component PLS-DA + PLSR</strong> baseline trained on the exact same 10% labeled split (<code>spectra_0080.h5</code>) and identical <code>valid_mask</code> preprocessing. On clean held-out test spectra (15,000 rows), the frozen-backbone SFM improves <strong>Macro-F1 by __F1_GAIN__%</strong> (<code>__SFM_F1__</code> vs. <code>__PLS_F1__</code>), more than doubles linear-scale <strong>R&sup2;(ppm)</strong> (<code>__SFM_R2__</code> vs. <code>__PLS_R2__</code>), and cuts <strong>MAE(ppm) by __MAE_RED__%</strong> (<code>__SFM_MAE__</code> vs. <code>__PLS_MAE__</code> ppm).
    </p>

    <div class="plot-box"><div id="plot_pergas" style="height:410px;"></div></div>

    <h3>Comparative Per-Gas Accuracy Table (15,000 Held-Out Test Spectra)</h3>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>Gas</th>
            <th>Test Support</th>
            <th>SFM F1</th>
            <th>PLSR F1</th>
            <th>&Delta; F1</th>
            <th>SFM AUC</th>
            <th>SFM R&sup2; (ppm)</th>
            <th>PLSR R&sup2; (ppm)</th>
            <th>SFM MAE (ppm)</th>
            <th>PLSR MAE (&Delta;)</th>
          </tr>
        </thead>
        <tbody>__GAS_ROWS__</tbody>
      </table>
    </div>

    <h3>Out-of-Distribution (OOD) Stress Testing — Unexpected Drift, Shift, Noise &amp; Dead Channels</h3>
    <p class="desc">
      Both models were evaluated on 5,000 held-out test spectra subjected to severe distortions unseen during training. Because the SFM learns contextual band-level physics and masks unusable channels natively, it strongly outperforms PLSR under <strong>wavenumber axis shifts (&plusmn;25 cm⁻¹: F1 0.343 vs. 0.195)</strong>, <strong>25% extra dead channels (F1 0.373 vs. 0.214)</strong>, and <strong>severe baseline drift (Amp 0.20: R&sup2; &minus;0.33 vs. &minus;2.79)</strong>.
    </p>
    <div class="grid-2">
      <div class="plot-box"><div id="plot_stress_f1" style="height:390px;"></div></div>
      <div class="plot-box"><div id="plot_stress_r2" style="height:390px;"></div></div>
    </div>

    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>Stress Condition</th>
            <th>SFM Macro-F1</th>
            <th>PLSR Macro-F1</th>
            <th>SFM R&sup2; (log-ppm)</th>
            <th>PLSR R&sup2; (log-ppm)</th>
            <th>SFM MAE (ppm)</th>
            <th>PLSR MAE (ppm)</th>
            <th>Winner (F1 / R&sup2;)</th>
          </tr>
        </thead>
        <tbody>__STRESS_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="footer">
    Si-Ware Systems Physical AI Fellowship &middot; Task 1: Self-Supervised Spectral Foundation Model &middot; Self-Contained Offline Interactive Report (Plotly.js Embedded)
  </div>
</div>

<script>
const DATA = __DATA_JSON__;
const DARK_LAYOUT = {
  paper_bgcolor: '#071226',
  plot_bgcolor: '#0B1933',
  font: { color: '#E2E8F0', family: 'Segoe UI, system-ui, sans-serif', size: 12 },
  xaxis: { gridcolor: '#1E3A5F', zerolinecolor: '#2A4B7C' },
  yaxis: { gridcolor: '#1E3A5F', zerolinecolor: '#2A4B7C' },
  margin: { t: 42, r: 20, b: 48, l: 60 },
  legend: { bgcolor: 'rgba(5,12,26,0.75)', bordercolor: '#1E3A5F', borderwidth: 1 }
};
const CFG = { responsive: true, displaylogo: false };

// 1) Step 2 Bonus: HITRAN High-Res vs 40 cm^-1 vs 70 cm^-1 vs Perturbed
Plotly.newPlot('plot_hitran', [
  { x: DATA.hitran.wn, y: DATA.hitran.hr, mode: 'lines', name: 'HITRAN High-Res (1 cm⁻¹)', line: { color: 'rgba(148,163,184,0.55)', width: 1 } },
  { x: DATA.hitran.wn, y: DATA.hitran.r40, mode: 'lines', name: 'FTIR Sinc ILS (40 cm⁻¹)', line: { color: '#38BDF8', width: 2.2 } },
  { x: DATA.hitran.wn, y: DATA.hitran.r70, mode: 'lines', name: 'FTIR Sinc ILS (70 cm⁻¹)', line: { color: '#FBBF24', width: 2.2, dash: 'dash' } },
  { x: DATA.hitran.wn, y: DATA.hitran.pert, mode: 'lines', name: 'Degraded + Drift/Shift/Noise', line: { color: '#FB7185', width: 1.6 } }
], {
  ...DARK_LAYOUT,
  title: 'HITRAN Multi-Gas Mixture (CO₂ + CH₄ + CO + N₂O + NH₃ + H₂O): Resolution Degradation & Perturbations',
  xaxis: { ...DARK_LAYOUT.xaxis, title: 'Wavenumber (cm⁻¹)' },
  yaxis: { ...DARK_LAYOUT.yaxis, title: 'Transmittance T(ν)', range: [0.0, 1.12] }
}, CFG);

// 2) Step 3: Pre-Training Convergence Curve
const eps = DATA.pretrain.history.map(h => h.epoch);
Plotly.newPlot('plot_pretrain', [
  { x: eps, y: DATA.pretrain.history.map(h => h.val_masked_rmse_T), mode: 'lines+markers', name: 'Val Masked RMSE (T)', line: { color: '#70C5D7', width: 2.5 }, marker: { size: 7 } },
  { x: eps, y: DATA.pretrain.history.map(h => h.val_masked_mae_T), mode: 'lines+markers', name: 'Val Masked MAE (T)', line: { color: '#34D399', width: 2.5 }, marker: { size: 7 } }
], {
  ...DARK_LAYOUT,
  title: 'MAE Pre-Training Convergence (600,000 Unlabeled Spectra)',
  xaxis: { ...DARK_LAYOUT.xaxis, title: 'Epoch', dtick: 1 },
  yaxis: { ...DARK_LAYOUT.yaxis, title: 'Masked Reconstruction Error (Transmittance)' }
}, CFG);

// 3) Step 3: Interactive Masked Reconstruction Viewer
const sel = document.getElementById('reconSel');
DATA.recon_samples.forEach((s, i) => {
  const opt = document.createElement('option');
  opt.value = i;
  opt.textContent = `Sample #${i+1} — ${s.label} (${s.n_gases} gases)`;
  sel.appendChild(opt);
});

function renderRecon(idx) {
  const s = DATA.recon_samples[idx];
  const wn = DATA.wn_sfm;
  const xVis = [], yVis = [], xMask = [], yMaskTrue = [], yMaskPred = [];
  for (let i = 0; i < wn.length; i++) {
    if (s.valid[i] === 1 && s.mae[i] === 0) { xVis.push(wn[i]); yVis.push(s.raw[i]); }
    if (s.valid[i] === 1 && s.mae[i] === 1) { xMask.push(wn[i]); yMaskTrue.push(s.raw[i]); yMaskPred.push(s.recon[i]); }
  }
  const reconValidY = wn.map((_, i) => s.valid[i] === 1 ? s.recon[i] : null);
  Plotly.newPlot('plot_recon', [
    { x: xVis, y: yVis, mode: 'markers', name: 'Visible Valid Channels', marker: { color: '#94A3B8', size: 4 } },
    { x: wn, y: reconValidY, mode: 'lines', name: 'SFM Reconstructed Spectrum', line: { color: '#38BDF8', width: 2 } },
    { x: xMask, y: yMaskTrue, mode: 'markers', name: 'Masked Ground Truth', marker: { color: '#FBBF24', size: 6, symbol: 'circle-open', line: { width: 1.8 } } },
    { x: xMask, y: yMaskPred, mode: 'markers', name: 'SFM Masked Prediction', marker: { color: '#34D399', size: 5 } }
  ], {
    ...DARK_LAYOUT,
    title: `Masked Reconstruction — ${s.label} (${s.n_gases} gases, ${xMask.length} channels masked)`,
    margin: { t: 36, r: 16, b: 42, l: 55 },
    xaxis: { ...DARK_LAYOUT.xaxis, title: 'Wavenumber (cm⁻¹)' },
    yaxis: { ...DARK_LAYOUT.yaxis, title: 'Transmittance T(ν)' }
  }, CFG);
}
sel.addEventListener('change', e => renderRecon(parseInt(e.target.value, 10)));
renderRecon(0);

// 4) Step 3: Interactive UMAP / t-SNE Latent Embeddings
let embProj = 'umap', embColor = 'gas';
function setEmbProj(p) {
  embProj = p;
  document.getElementById('btnUmap').classList.toggle('active', p === 'umap');
  document.getElementById('btnTsne').classList.toggle('active', p === 'tsne');
  renderEmb();
}
function setEmbColor(c) {
  embColor = c;
  document.getElementById('btnColGas').classList.toggle('active', c === 'gas');
  document.getElementById('btnColCo2').classList.toggle('active', c === 'co2');
  document.getElementById('btnColN').classList.toggle('active', c === 'ngas');
  renderEmb();
}
function renderEmb() {
  const E = DATA.embeddings;
  const xs = embProj === 'umap' ? E.umap_x : E.tsne_x;
  const ys = embProj === 'umap' ? E.umap_y : E.tsne_y;
  const pName = embProj === 'umap' ? 'UMAP' : 't-SNE';

  if (embColor === 'gas') {
    const counts = {};
    E.labels.forEach(l => counts[l] = (counts[l] || 0) + 1);
    const topGroups = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 10).map(x => x[0]);
    const palette = ['#38BDF8', '#34D399', '#FBBF24', '#FB7185', '#A78BFA', '#F97316', '#2DD4BF', '#E879F9', '#60A5FA', '#94A3B8'];
    const traces = topGroups.map((grp, gi) => {
      const gx = [], gy = [], txt = [];
      for (let i = 0; i < xs.length; i++) {
        if (E.labels[i] === grp) {
          gx.push(xs[i]); gy.push(ys[i]);
          txt.push(`${grp} | CO₂: ${E.co2_ppm[i]} ppm | N=${E.n_gases[i]}`);
        }
      }
      return { x: gx, y: gy, text: txt, hoverinfo: 'text', mode: 'markers', name: grp, marker: { size: 4.5, opacity: 0.78, color: palette[gi % palette.length] } };
    });
    Plotly.newPlot('plot_emb', traces, {
      ...DARK_LAYOUT,
      title: `Unlabeled SFM Latent Space (${pName}) Colored by Implicit Dominant Gas Group`,
      xaxis: { ...DARK_LAYOUT.xaxis, title: `${pName}-1` },
      yaxis: { ...DARK_LAYOUT.yaxis, title: `${pName}-2` }
    }, CFG);
  } else {
    const vals = embColor === 'co2' ? E.co2_ppm.map(v => Math.log10(v + 1)) : E.n_gases;
    const ctitle = embColor === 'co2' ? 'log10(CO₂ ppm + 1)' : 'Number of Gases';
    const txt = xs.map((_, i) => `${E.labels[i]} | CO₂: ${E.co2_ppm[i]} ppm | N=${E.n_gases[i]}`);
    Plotly.newPlot('plot_emb', [{
      x: xs, y: ys, text: txt, hoverinfo: 'text', mode: 'markers',
      marker: { size: 4.5, opacity: 0.82, color: vals, colorscale: 'Viridis', colorbar: { title: ctitle, tickfont: { color: '#E2E8F0' } } }
    }], {
      ...DARK_LAYOUT,
      title: `Unlabeled SFM Latent Space (${pName}) Colored by ${ctitle}`,
      xaxis: { ...DARK_LAYOUT.xaxis, title: `${pName}-1` },
      yaxis: { ...DARK_LAYOUT.yaxis, title: `${pName}-2` }
    }, CFG);
  }
}
renderEmb();

// 5) Step 5: Per-Gas F1 Comparison Bar Chart
const fms = DATA.benchmark.formulas;
const sfmF1 = DATA.benchmark.sfm_test.per_gas.map(g => g.f1);
const plsF1 = DATA.benchmark.pls_test.per_gas.map(g => g.f1);
Plotly.newPlot('plot_pergas', [
  { x: fms, y: sfmF1, type: 'bar', name: 'Frozen SFM + Per-Gas Attention (10% Labels)', marker: { color: '#34D399' } },
  { x: fms, y: plsF1, type: 'bar', name: 'Classical PLSR Baseline (10% Labels)', marker: { color: '#FBBF24' } }
], {
  ...DARK_LAYOUT,
  barmode: 'group',
  title: 'Per-Gas Detection F1-Score on 15,000 Held-Out Test Spectra (16 Target Gases)',
  xaxis: { ...DARK_LAYOUT.xaxis, title: 'Target Gas' },
  yaxis: { ...DARK_LAYOUT.yaxis, title: 'Detection F1-Score', range: [0, 1.05] }
}, CFG);

// 6) Step 5: Stress Test Comparison (Macro-F1 & R2 log-ppm)
const stLabels = DATA.benchmark.stress_tests.map(s => s.label);
Plotly.newPlot('plot_stress_f1', [
  { x: stLabels, y: DATA.benchmark.stress_tests.map(s => s.sfm_macro_f1), mode: 'lines+markers', name: 'SFM Macro-F1', line: { color: '#34D399', width: 2.5 }, marker: { size: 7 } },
  { x: stLabels, y: DATA.benchmark.stress_tests.map(s => s.pls_macro_f1), mode: 'lines+markers', name: 'PLSR Macro-F1', line: { color: '#FBBF24', width: 2.5, dash: 'dash' }, marker: { size: 7 } }
], {
  ...DARK_LAYOUT,
  title: 'OOD Stress Test — Multi-Gas Detection Robustness (Macro-F1)',
  margin: { t: 42, r: 16, b: 115, l: 55 },
  xaxis: { ...DARK_LAYOUT.xaxis, tickangle: -35 },
  yaxis: { ...DARK_LAYOUT.yaxis, title: 'Macro-F1 Score', range: [0, 0.48] }
}, CFG);

Plotly.newPlot('plot_stress_r2', [
  { x: stLabels, y: DATA.benchmark.stress_tests.map(s => s.sfm_r2_log), mode: 'lines+markers', name: 'SFM R² (log-ppm)', line: { color: '#38BDF8', width: 2.5 }, marker: { size: 7 } },
  { x: stLabels, y: DATA.benchmark.stress_tests.map(s => s.pls_r2_log), mode: 'lines+markers', name: 'PLSR R² (log-ppm)', line: { color: '#FB7185', width: 2.5, dash: 'dash' }, marker: { size: 7 } }
], {
  ...DARK_LAYOUT,
  title: 'OOD Stress Test — Quantification Stability (R² on log-ppm)',
  margin: { t: 42, r: 16, b: 115, l: 55 },
  xaxis: { ...DARK_LAYOUT.xaxis, tickangle: -35 },
  yaxis: { ...DARK_LAYOUT.yaxis, title: 'Mean R² (log-ppm)' }
}, CFG);
</script>
</body>
</html>
"""

    replacements = {
        "__PLOTLY_JS__": get_plotlyjs(),
        "__DATA_JSON__": json.dumps(to_py(payload)),
        "__N_PRETRAIN__": f"{pretrain['n_pretrain_spectra']:,}",
        "__VAL_MAE__": f"{last_ep['val_masked_mae_T']:.5f}",
        "__VAL_RMSE__": f"{pretrain['best_val_masked_rmse_T']:.5f}",
        "__SFM_F1__": f"{sfm_t['macro_f1']:.3f}",
        "__PLS_F1__": f"{pls_t['macro_f1']:.3f}",
        "__F1_GAIN__": f"+{f1_gain_pct:.1f}",
        "__SFM_R2__": f"{sfm_t['mean_r2_ppm']:.3f}",
        "__PLS_R2__": f"{pls_t['mean_r2_ppm']:.3f}",
        "__SFM_MAE__": f"{sfm_t['mean_mae_ppm_all']:.1f} ppm",
        "__PLS_MAE__": f"{pls_t['mean_mae_ppm_all']:.1f}",
        "__MAE_RED__": f"{mae_red_pct:.1f}",
        "__SIL_CO2__": f"{emb_payload['sil_co2']:.3f}",
        "__HITRAN_L__": f"{hitran_sum['path_length_cm']:.0f}",
        "__HITRAN_MIX__": json.dumps(hitran_sum["demo_mixture_ppm"]),
        "__HITRAN_PERT__": json.dumps(hitran_sum["demo_perturbation"]),
        "__HITRAN_N__": f"{hitran_sum['generated_batch_samples']:,}",
        "__HITRAN_SNR__": f"{hitran_sum['snr_range'][0]:.0f}–{hitran_sum['snr_range'][1]:.0f}",
        "__GAS_ROWS__": "\n".join(gas_rows_html),
        "__STRESS_ROWS__": "\n".join(stress_rows_html),
        "__LLM_CARDS__": "\n".join(llm_cards_html),
    }

    final_html = template
    for k, v in replacements.items():
        final_html = final_html.replace(k, v)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(final_html, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"[OK] Built self-contained interactive report: {out_html} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--out-html", type=Path, required=True)
    args = parser.parse_args()
    build_report(args.project_dir, args.out_html)
