"""Build canonical target gas schema and verify zero group_id leakage across splits."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


# 16 high-impact environmental, industrial safety, and odor-monitoring target gases
PRIMARY_BENCHMARK_FORMULAS = [
    "CO2",   # Indoor air quality / ventilation
    "H2O",   # Ambient humidity background
    "CH4",   # Natural gas / flammable leak
    "CO",    # Toxic incomplete combustion
    "NH3",   # Pungent odor / agriculture / toxicity
    "H2S",   # Rotten-egg odor / sewer & oil-gas hazard
    "SO2",   # Industrial sulfur emissions
    "NO2",   # Combustion / urban smog hazard
    "NO",    # Nitric oxide emissions
    "HCN",   # Acute industrial toxin
    "PH3",   # Toxic fumigation / semiconductor gas
    "H2CO",  # Formaldehyde (indoor VOC / bad smell)
    "O3",    # Ground-level ozone
    "SF6",   # Electrical switchgear leak / greenhouse tracer
    "C2H2",  # Acetylene (flammable industrial gas)
    "C2H4",  # Ethylene (petrochemical / fruit ripening)
]


def norm_formula(raw: str) -> str:
    return raw.replace(" ", "").upper()


def inspect_and_build_schema(local_data: Path, out_path: Path) -> None:
    comps = json.loads((local_data / "components.json").read_text(encoding="utf-8"))
    comp_by_id = {c["component_id"]: c for c in comps}

    # Verify zero group_id overlap across pretrain / train10 / val / test shards
    split_files = {
        "pretrain": [local_data / f"spectra_{i:04d}.h5" for i in range(20)],
        "train10":  [local_data / "spectra_0080.h5"],
        "val":      [local_data / "spectra_0090.h5"],
        "test":     [local_data / "spectra_0099.h5"],
    }
    split_groups = {}
    for split_name, paths in split_files.items():
        gset = set()
        for p in paths:
            with h5py.File(p, "r") as f:
                gset.update(np.unique(f["group_id"][:]).tolist())
        split_groups[split_name] = gset

    names = list(split_groups.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = len(split_groups[names[i]] & split_groups[names[j]])
            assert overlap == 0, f"DATA LEAKAGE: {names[i]} and {names[j]} share {overlap} groups!"
    print("[PASS] Zero group_id overlap verified across pretrain / train10 / val / test.")

    # Inspect component_id occurrences in train10 (spectra_0080.h5)
    cid_counts = Counter()
    cid_known_ppm = Counter()
    with h5py.File(local_data / "spectra_0080.h5", "r") as f:
        cids = f["component_ids"][:]
        ppms = f["component_ppm"][:]
        known = ~np.isnan(ppms)
        cid_counts.update(cids.tolist())
        cid_known_ppm.update(cids[known].tolist())

    # Map core IDs (0..107) by canonical formula
    formula_to_core_ids = defaultdict(list)
    for cid in range(108):
        if cid_counts[cid] > 0:
            fm = norm_formula(comp_by_id[cid]["formula"])
            formula_to_core_ids[fm].append(cid)

    print("\n=== PRIMARY 16 TARGET GAS PANEL (from train10 shard, 30,000 rows) ===")
    print(f"{'Idx':>3} | {'Formula':<6} | {'Core IDs':<12} | {'Count':>7} | {'%Rows':>6} | {'%PPM':>6}")
    print("-" * 56)

    target_panel = []
    for idx, fm in enumerate(PRIMARY_BENCHMARK_FORMULAS):
        ids = sorted(formula_to_core_ids.get(fm, []))
        tot = sum(cid_counts[i] for i in ids)
        kppm = sum(cid_known_ppm[i] for i in ids)
        pct_ppm = (kppm / tot * 100.0) if tot > 0 else 0.0
        print(f"{idx:>3} | {fm:<6} | {str(ids):<12} | {tot:>7,} | {tot/30000*100:>5.2f}% | {pct_ppm:>5.1f}%")
        if tot > 0:
            target_panel.append({
                "index": len(target_panel),
                "formula": fm,
                "component_ids": ids,
                "names": [comp_by_id[i]["name"] for i in ids],
                "train10_count": int(tot),
            })

    schema = {
        "n_targets": len(target_panel),
        "targets": target_panel,
        "splits": {
            "pretrain_shards": [p.name for p in split_files["pretrain"]],
            "train10_shards": [p.name for p in split_files["train10"]],
            "val_shards": [p.name for p in split_files["val"]],
            "test_shards": [p.name for p in split_files["test"]],
            "group_counts": {k: len(v) for k, v in split_groups.items()},
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"[OK] Saved label schema ({len(target_panel)} target gases) to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inspect_and_build_schema(args.local_data, args.out)
