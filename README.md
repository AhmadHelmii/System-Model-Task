# Self-Supervised Spectral Foundation Model (SFM) for Multi-Gas FTIR Sensing (Task 1)

**ITI x Si-Ware Systems Physical AI Fellowship — Task 1**  
**Author:** Ahmad Muhammad Helmy

An end-to-end Python pipeline implementing a **1D Spectral Transformer Masked Autoencoder (MAE)** pre-trained on **600,000 unlabeled broadband FTIR spectra** (`2083–7143 cm^-1`, 257 channels) with strict zero `group_id` leakage, evaluated with a **100% frozen backbone** on **10% labeled data** against a classical **PLSR** baseline across 16 environmental, odor, and industrial safety gases — complete with a live **HITRAN (`hapi.py`) FTIR physical simulator** and an **LLM Safety Advisory Layer**.

> **Viewing the Interactive HTML Report:** GitHub displays raw source code for `.html` files. Download `outputs/report.html` locally and open it in any web browser (100% self-contained offline file with embedded Plotly.js — interactive reconstruction viewer, UMAP/t-SNE latent space switcher, HITRAN resolution plots, and OOD stress benchmarks).

---

## Key Results Summary

| Benchmark / Metric | Frozen SFM (10% Labels) | Classical PLSR (10% Labels) | Gain / Notes |
| :--- | :---: | :---: | :--- |
| **SSL Pre-training Val Masked MAE (T)** | **0.00358** | — | 600k unlabeled spectra, 15–30% hybrid span+point masking |
| **SSL Pre-training Val Masked RMSE (T)** | **0.01082** | — | 8 epochs on Tesla T4 GPU (`fp16`), 711,937 params |
| **Held-Out Test Macro-F1 (16 Gases)** | **0.3977** | 0.3163 | **+25.7%** over PLSR (15,000 unseen test spectra) |
| **Held-Out Test Mean R2 (ppm)** | **0.3536** | 0.1698 | **>2.0x** linear quantification fidelity |
| **Held-Out Test Mean MAE (ppm)** | **115.78** | 199.03 | **-41.8%** error reduction (evaluated on 83% complete-ppm rows) |
| **OOD Stress: Wavenumber Shift (+-25 cm^-1)** | **F1 0.343** / R2 -0.017 | F1 0.195 / R2 -0.480 | Strong contextual band invariance |
| **OOD Stress: Extra Dead Channels (25%)** | **F1 0.373** | F1 0.214 | Native Transformer `key_padding_mask` resilience |
| **OOD Stress: Severe Baseline Drift (0.20)** | **R2 -0.333** | R2 -2.786 | Avoids linear extrapolation collapse |

---

## Pipeline Architecture & Strict Governance

1. **Zero-Leakage Splitting (`src/build_label_schema.py`):** Verified `0` shared `group_id` values across all splits:
   * **Pre-train (Unlabeled):** `spectra_0000.h5` – `spectra_0019.h5` (`600,000` spectra / `200,000` groups)
   * **Downstream Train (10%):** `spectra_0080.h5` (`30,000` spectra / `10,000` groups)
   * **Validation:** `spectra_0090.h5` (`15,000` spectra — threshold tuning & early stopping only)
   * **Held-Out Test:** `spectra_0099.h5` (`15,000` spectra — final reporting & OOD stress tests)
2. **Mask & Label Integrity:**
   * Unusable channels (`valid_mask == 0`, ~23.8% of channels carrying placeholder `1.0`) are strictly excluded from attention (`src_key_padding_mask`), MAE masking, loss, and metrics.
   * Concentration regression (`log1p(ppm)`) is trained and evaluated exclusively on the **83.0%** complete-ppm rows (`~isnan(component_ppm)` for all substances in the row).
3. **Bonus Step 2 — Live HITRAN Physical Simulation (`src/hitran_simulator.py`):**
   * Fetches line-by-line transitions via `hapi.py` (`2000–4000 cm^-1`) for 10 gases (`H2O, CO2, O3, N2O, CO, CH4, NO, SO2, NO2, NH3`; >500k lines).
   * Synthesizes randomized Beer-Lambert N-gas mixtures (`0 <= N <= 10`), applies analytical FTIR `sinc` ILS degradation at `40 cm^-1` and `70 cm^-1`, and injects non-stationary baseline drift, wavenumber shift, and multiplicative/additive Gaussian noise (`SNR 500–3000`).
4. **Step 3 — 1D Spectral Transformer MAE (`src/model_sfm.py`, `src/pretrain_sfm.py`):**
   * Continuous Fourier Wavenumber Positional Encoding (`d_model=128`, 4 heads, 4 layers, 711,937 params).
   * Hybrid contiguous span (2–5 channels) + point masking (15%–30% of valid channels) to force learning of multi-band ro-vibrational signatures.
   * Verified latent structure via UMAP & t-SNE embeddings (`outputs/latent_embeddings.npz`).
5. **Steps 4 & 5 — Frozen Backbone Head, LLM Advisor & Classical Benchmark (`src/downstream_and_benchmark.py`, `src/llm_advisor.py`):**
   * 100% frozen backbone (`assert all(not p.requires_grad ...)`), topped with a 122,656-parameter **Per-Gas Cross-Attention Head** across 16 target gases.
   * **LLM Safety Advisor** (`LLMGasAdvisor`) supports live Gemini API (`GEMINI_API_KEY`) with a deterministic OSHA/ASHRAE-grounded offline fallback across 4 live test scenarios (`CO2` ventilation, `NH3` odor alert, `HCN` toxic leak, nominal air).

---

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── requirements.txt
├── configs/
│   └── label_schema.json               # 16 canonical target gases & split manifest
├── src/
│   ├── data_audit.py                   # HDF5 audit & valid_mask/ppm statistics
│   ├── build_label_schema.py           # Zero-leakage group_id verification & gas schema
│   ├── hitran_simulator.py             # [Bonus] Live HITRAN hapi.py + Sinc ILS FTIR simulator
│   ├── model_sfm.py                    # 1D Spectral Transformer MAE architecture
│   ├── pretrain_sfm.py                 # Step 3 unlabeled MAE pre-training + UMAP/t-SNE
│   ├── downstream_and_benchmark.py     # Steps 4 & 5 frozen head (10%), PLSR & OOD stress tests
│   ├── llm_advisor.py                  # Step 4 LLM safety & ventilation advisory layer
│   └── build_report.py                 # Self-contained offline interactive HTML report builder
├── checkpoints/
│   ├── sfm_backbone.pt                 # Pre-trained 1D Transformer MAE weights (~2.8 MB)
│   └── sfm_multigas_head.pt            # Frozen-backbone Per-Gas Attention Head (~0.5 MB)
└── outputs/
    ├── report.html                     # Interactive offline HTML technical report
    ├── pretrain_history.json           # Epoch-by-epoch MAE convergence logs
    ├── benchmark_results.json          # Complete 16-gas & 12-mode OOD stress metrics
    ├── llm_scenarios.json              # 4 live held-out test LLM safety advisories
    └── hitran_sim_summary.json         # Live HITRAN simulation metadata
```

*(Raw HDF5 datasets and intermediate `.npz` arrays are excluded via `.gitignore` in compliance with confidentiality and repository size policies.)*

---

## Quick Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build zero-leakage split & target schema (point --local-data to HDF5 shard folder)
python src/build_label_schema.py --local-data ./local_data --out configs/label_schema.json

# 3. Step 3: Self-supervised MAE pre-training (600k unlabeled spectra)
python src/pretrain_sfm.py --local-data ./local_data --project-dir . --n-pretrain-shards 20 --epochs 8

# 4. Steps 4 & 5: Frozen-backbone 10% Multi-Gas Head, PLSR baseline & OOD stress tests
python src/downstream_and_benchmark.py --local-data ./local_data --project-dir .

# 5. Step 4: Run LLM safety advisory scenarios (optional: export GEMINI_API_KEY=...)
python src/llm_advisor.py --project-dir .

# 6. [Bonus] Step 2: Live HITRAN hapi.py + degraded FTIR physical simulation
python src/hitran_simulator.py --project-dir . --n-samples 1000

# 7. Build self-contained interactive HTML report
python src/build_report.py --project-dir . --out-html outputs/report.html
```
