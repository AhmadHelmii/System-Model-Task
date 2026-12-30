"""Step 2 (Bonus): HITRAN Physical Data Sourcing (hapi.py) & Degraded FTIR Simulator.

Fetches line-by-line absorption cross-sections from HITRAN via hapi.py over 2000-4000 cm^-1,
computes Beer-Lambert N-gas mixtures (0 <= N <= 10), applies realistic FTIR Sinc ILS
degradation (40 cm^-1 and 70 cm^-1), and injects non-stationary baseline drift,
wavenumber axis jitter, and multiplicative/additive Gaussian noise (SNR 500-3000).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


# 10 HITRAN target gases: (formula, HITRAN molecule_id, main isotopologue_id, typical ppm range)
HITRAN_GASES = [
    ("H2O", 1,  1, (500.0, 15000.0)),
    ("CO2", 2,  1, (350.0, 5000.0)),
    ("O3",  3,  1, (1.0,   500.0)),
    ("N2O", 4,  1, (1.0,   1000.0)),
    ("CO",  5,  1, (10.0,  2000.0)),
    ("CH4", 6,  1, (10.0,  3000.0)),
    ("NO",  8,  1, (5.0,   1500.0)),
    ("SO2", 9,  1, (5.0,   1500.0)),
    ("NO2", 10, 1, (5.0,   1000.0)),
    ("NH3", 11, 1, (10.0,  2000.0)),
]

# Ideal gas number density at T=296 K, P=1 atm: n0 = P / (k_B * T) [molecules / cm^3]
N0_MOLECULES_PER_CM3 = 2.4789e19


def fetch_hitran_cross_sections(
    db_dir: Path,
    nu_min: float = 2000.0,
    nu_max: float = 4000.0,
    wn_step: float = 1.0,
    temperature_k: float = 296.0,
    pressure_atm: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], str]:
    """Fetch line-by-line HITRAN absorption cross-sections [cm^2/molecule] via hapi.py."""
    import hapi

    db_dir.mkdir(parents=True, exist_ok=True)
    hapi.db_begin(str(db_dir))

    wn_grid = np.arange(nu_min, nu_max + wn_step * 0.5, wn_step, dtype=np.float64)
    cross_sections = {}
    fetched_count = 0

    for formula, mol_id, iso_id, _ in HITRAN_GASES:
        t0 = time.time()
        try:
            if not (db_dir / f"{formula}.data").exists():
                hapi.fetch(formula, mol_id, iso_id, nu_min, nu_max)
            nu, coef = hapi.absorptionCoefficient_Lorentz(
                SourceTables=formula,
                Environment={"T": temperature_k, "p": pressure_atm},
                WavenumberRange=[nu_min, nu_max],
                WavenumberStep=wn_step,
                WavenumberWing=25.0,
                HITRAN_units=True,
            )
            coef_interp = np.interp(wn_grid, nu, np.maximum(coef, 0.0), left=0.0, right=0.0)
            cross_sections[formula] = coef_interp.astype(np.float64)
            fetched_count += 1
            print(
                f"  [HITRAN] {formula:<4} (mol={mol_id:2d}) | max_sigma={coef_interp.max():.3e} cm^2/mol | "
                f"{time.time() - t0:.1f}s"
            )
        except Exception as exc:
            print(f"  [WARN] Could not fetch {formula} from HITRAN ({exc}); using zero cross-section.")
            cross_sections[formula] = np.zeros_like(wn_grid)

    source_tag = f"HITRAN live via hapi.py ({fetched_count}/{len(HITRAN_GASES)} gases)"
    return wn_grid, cross_sections, source_tag


def build_sinc_ils_kernel(fwhm_cm: float, wn_step: float, apodized: bool = False) -> np.ndarray:
    """Build normalized FTIR Instrumental Line Shape (ILS) kernel.

    For an unapodized boxcar Michelson interferometer of max optical path difference L_OPD:
        ILS(dnu) = 2 * L_OPD * sinc(2 * L_OPD * dnu)
    where numpy.sinc(u) = sin(pi*u)/(pi*u) has FWHM = 0.6034 / L_OPD.
    """
    opd_cm = 0.6034 / fwhm_cm
    half_width_cm = max(6.0 * fwhm_cm, 250.0)
    n_half = int(np.ceil(half_width_cm / wn_step))
    dnu = np.arange(-n_half, n_half + 1, dtype=np.float64) * wn_step

    kernel = np.sinc(2.0 * opd_cm * dnu)
    if apodized:
        # Mild Hann damping to simulate Norton-Beer/Hamming apodization
        win = 0.5 * (1.0 + np.cos(np.pi * dnu / (n_half * wn_step)))
        kernel = kernel * win

    kernel = kernel / np.sum(kernel)
    return kernel


def degrade_ftir_spectrum(
    transmittance_hr: np.ndarray,
    wn_hr: np.ndarray,
    fwhm_cm: float,
    wn_out: np.ndarray = None,
) -> np.ndarray:
    """Convolve high-resolution transmittance spectrum with FTIR Sinc ILS."""
    wn_step = float(wn_hr[1] - wn_hr[0])
    kernel = build_sinc_ils_kernel(fwhm_cm=fwhm_cm, wn_step=wn_step, apodized=False)
    # Pad edges with continuum value 1.0 before convolution to avoid boundary wrap artifacts
    pad = len(kernel) // 2
    padded = np.pad(transmittance_hr, (pad, pad), mode="constant", constant_values=1.0)
    degraded = np.convolve(padded, kernel, mode="valid")
    if wn_out is not None:
        return np.interp(wn_out, wn_hr, degraded, left=1.0, right=1.0)
    return degraded


def apply_instrument_perturbations(
    spectrum: np.ndarray,
    wn: np.ndarray,
    rng: np.random.Generator,
    snr_range: Tuple[float, float] = (500.0, 3000.0),
) -> Tuple[np.ndarray, dict]:
    """Inject baseline drift, x-axis wavenumber jitter, and multiplicative + additive Gaussian noise."""
    t = np.linspace(-1.0, 1.0, len(wn))

    # 1) X-axis wavenumber drift / shift (up to ±5 cm^-1)
    x_shift = float(rng.uniform(-5.0, 5.0))
    shifted = np.interp(wn, wn + x_shift, spectrum, left=1.0, right=1.0)

    # 2) Non-stationary baseline drift (quadratic + low-frequency sinusoid)
    c1 = float(rng.uniform(-0.025, 0.025))
    c2 = float(rng.uniform(-0.020, 0.020))
    sin_amp = float(rng.uniform(0.0, 0.015))
    sin_freq = float(rng.uniform(0.5, 2.0))
    sin_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    baseline = 1.0 + c1 * t + c2 * (t ** 2 - 0.33) + sin_amp * np.sin(sin_freq * np.pi * t + sin_phase)

    # 3) Multiplicative + additive Gaussian noise at target SNR in [500, 3000]
    snr = float(rng.uniform(snr_range[0], snr_range[1]))
    sigma_add = 1.0 / snr
    sigma_mul = 0.5 / snr
    noisy = shifted * baseline * (1.0 + rng.normal(0.0, sigma_mul, size=len(wn)))
    noisy = noisy + rng.normal(0.0, sigma_add, size=len(wn))

    meta = {
        "x_shift_cm": round(x_shift, 3),
        "snr": round(snr, 1),
        "baseline_c1": round(c1, 4),
        "baseline_c2": round(c2, 4),
        "baseline_sin_amp": round(sin_amp, 4),
    }
    return noisy.astype(np.float32), meta


def generate_synthetic_mixtures(
    wn_hr: np.ndarray,
    cross_sections: Dict[str, np.ndarray],
    n_samples: int = 1000,
    resolution_cm: float = 40.0,
    path_length_cm: float = 500.0,
    n_out_channels: int = 257,
    seed: int = 42,
) -> dict:
    """Generate randomized N-gas (0 <= N <= 10) Beer-Lambert mixtures with FTIR degradation."""
    rng = np.random.default_rng(seed)
    formulas = [g[0] for g in HITRAN_GASES]
    n_gases = len(formulas)
    sigma_mat = np.stack([cross_sections[fm] for fm in formulas], axis=0)  # (10, L_hr)
    wn_out = np.linspace(wn_hr[0], wn_hr[-1], n_out_channels, dtype=np.float32)

    wn_step = float(wn_hr[1] - wn_hr[0])
    kernel = build_sinc_ils_kernel(fwhm_cm=resolution_cm, wn_step=wn_step, apodized=False)
    pad = len(kernel) // 2

    spectra_out = np.zeros((n_samples, n_out_channels), dtype=np.float32)
    ppms_out = np.zeros((n_samples, n_gases), dtype=np.float32)
    snrs_out = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        k = int(rng.integers(0, n_gases + 1))  # 0 <= N <= 10
        if k > 0:
            chosen = rng.choice(n_gases, size=k, replace=False)
            for idx in chosen:
                lo, hi = HITRAN_GASES[idx][3]
                ppms_out[i, idx] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

        # Beer-Lambert law: tau(nu) = sum_j sigma_j(nu) * (ppm_j * 1e-6 * n0) * L
        col_density = ppms_out[i] * 1e-6 * N0_MOLECULES_PER_CM3 * path_length_cm  # molecules/cm^2
        optical_depth = col_density @ sigma_mat
        trans_hr = np.exp(-np.clip(optical_depth, 0.0, 50.0))

        padded = np.pad(trans_hr, (pad, pad), mode="constant", constant_values=1.0)
        deg_hr = np.convolve(padded, kernel, mode="valid")
        deg_out = np.interp(wn_out, wn_hr, deg_hr, left=1.0, right=1.0)

        perturbed, meta = apply_instrument_perturbations(deg_out, wn_out, rng)
        spectra_out[i] = perturbed
        snrs_out[i] = meta["snr"]

    return {
        "wavenumbers": wn_out,
        "formulas": np.array(formulas),
        "spectra": spectra_out,
        "ppms": ppms_out,
        "snrs": snrs_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--path-length-cm", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    db_dir = Path("/content/hitran_db")
    print("[INFO] Step 2 Bonus: Fetching HITRAN line-by-line parameters (2000-4000 cm^-1)...")
    wn_hr, cross_sections, source_tag = fetch_hitran_cross_sections(db_dir, 2000.0, 4000.0, wn_step=1.0)

    # Build a showcase multi-gas mixture (CO2 + CH4 + CO + N2O + NH3) for High-Res vs 40 vs 70 cm^-1 plot
    demo_mix = {"CO2": 1200.0, "CH4": 800.0, "CO": 500.0, "N2O": 300.0, "NH3": 600.0, "H2O": 5000.0}
    tau_demo = np.zeros_like(wn_hr)
    for fm, ppm_val in demo_mix.items():
        tau_demo += cross_sections[fm] * (ppm_val * 1e-6 * N0_MOLECULES_PER_CM3 * args.path_length_cm)
    trans_hr = np.exp(-np.clip(tau_demo, 0.0, 50.0))
    trans_40 = degrade_ftir_spectrum(trans_hr, wn_hr, fwhm_cm=40.0)
    trans_70 = degrade_ftir_spectrum(trans_hr, wn_hr, fwhm_cm=70.0)

    rng = np.random.default_rng(args.seed)
    trans_40_pert, pert_meta = apply_instrument_perturbations(trans_40, wn_hr, rng)

    # Generate randomized N-gas synthetic dataset (scalable to 3M via --n-samples)
    print(f"[INFO] Generating {args.n_samples:,} randomized N-gas (0<=N<=10) degraded FTIR mixtures...")
    synth = generate_synthetic_mixtures(
        wn_hr,
        cross_sections,
        n_samples=args.n_samples,
        resolution_cm=40.0,
        path_length_cm=args.path_length_cm,
        seed=args.seed,
    )

    out_npz = args.project_dir / "outputs" / "hitran_sim_demo.npz"
    np.savez_compressed(
        out_npz,
        wn_hr=wn_hr.astype(np.float32),
        trans_hr=trans_hr.astype(np.float32),
        trans_40=trans_40.astype(np.float32),
        trans_70=trans_70.astype(np.float32),
        trans_40_perturbed=trans_40_pert.astype(np.float32),
        synth_wn=synth["wavenumbers"],
        synth_spectra=synth["spectra"][:20],
        synth_ppms=synth["ppms"][:20],
        synth_formulas=synth["formulas"],
    )

    summary = {
        "source": source_tag,
        "wavenumber_range_cm": [2000.0, 4000.0],
        "high_res_step_cm": 1.0,
        "ftir_resolutions_cm": [40.0, 70.0],
        "path_length_cm": args.path_length_cm,
        "n_gases_library": len(HITRAN_GASES),
        "gas_formulas": [g[0] for g in HITRAN_GASES],
        "demo_mixture_ppm": demo_mix,
        "demo_perturbation": pert_meta,
        "generated_batch_samples": args.n_samples,
        "snr_mean": round(float(synth["snrs"].mean()), 1),
        "snr_range": [round(float(synth["snrs"].min()), 1), round(float(synth["snrs"].max()), 1)],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = args.project_dir / "outputs" / "hitran_sim_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Saved HITRAN physical simulation outputs in {time.time() - t0:.1f}s -> {out_npz}")


if __name__ == "__main__":
    main()
