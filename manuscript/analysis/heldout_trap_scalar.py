#!/usr/bin/env python3
"""Subplot and whole-plot LAI with the global scalar refitted leaving one litter trap out.

The global scalar of VoxPy is fitted so that subplot LAI equals the litterfall
LAI. Calibrated density is linear in that scalar, so refitting it to the
litterfall LAI of twelve traps moves every LAI of the run by the ratio of the
twelve-trap value to the thirteen-trap value. A fold therefore needs only the
leaf area index of each trap; trap i never enters fold i.

Which traps the published scalar used (protocol document
``writing/Revision/Dok_hemispherical_photos_and_litterfall_oak-britz_2025_update_2025-05-26_JBL``):
all 13 traps pooled, 0.25 m2 each, 3.25 m2 in total; litter of the 2024 leaf
cohort collected monthly to April 2025; specific leaf area 136 cm2/g measured
on 23 Oct 2024. That gives the LAI 2.19 every run config carries as
``density.target_values.lai``.

Input this script needs and the repository does not hold
    manuscript/analysis/litter_trap_leaf_mass.csv
        trap_id            1..13
        leaf_dry_mass_g    oven-dry leaf mass of that trap, summed over the
                           2024 leaf cohort (collections to April 2025)
    The 13 rows must reproduce the pooled LAI 2.19 within 0.01, or the script
    refuses the file. Only pooled annual LAI values are on disk, so without
    this file the script records that the analysis was not run and exits 2.

Run from anywhere:
    python manuscript/analysis/heldout_trap_scalar.py

Writes manuscript/computed/heldout_trap_scalar.json and, when the per-trap file
exists, heldout_trap_folds.csv and heldout_trap_*.tex.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
COMPUTED = REPO / "manuscript" / "computed"
TRAP_FILE = REPO / "manuscript" / "analysis" / "litter_trap_leaf_mass.csv"
AREA_INDICES = COMPUTED / "v005_area_indices.json"
N_TRAPS = 13
TRAP_AREA_M2 = 0.25
SLA_CM2_PER_G = 136.0
PUBLISHED_LAI = 2.19
PUBLISHED_TOLERANCE = 0.01
PUBLISHED_SCALAR = {
    "traps": "all 13, pooled: the protocol document gives one LAI per year from the 3.25 m2 of all traps "
             "and names no subset",
    "collection_area_m2": N_TRAPS * TRAP_AREA_M2,
    "leaf_cohort": "2024, collected monthly to April 2025",
    "specific_leaf_area_cm2_per_g": SLA_CM2_PER_G,
    "specific_leaf_area_sample_date": "2024-10-23",
    "lai": PUBLISHED_LAI,
    "source": "writing/Revision/Dok_hemispherical_photos_and_litterfall_oak-britz_2025_update_2025-05-26_JBL "
              "(Tables 1 and 2), in the voxpy-v7_004 checkout",
}


def trap_lai(leaf_dry_mass_g, sla_cm2_per_g=SLA_CM2_PER_G, trap_area_m2=TRAP_AREA_M2):
    """Leaf area index of each trap from its dry leaf mass."""
    return np.asarray(leaf_dry_mass_g, dtype=float) * sla_cm2_per_g / 1e4 / trap_area_m2


def fold_reference_lai(lai_per_trap, held_out):
    """Litterfall LAI the scalar is refitted to when trap ``held_out`` (an index) is left out."""
    lai_per_trap = np.asarray(lai_per_trap, dtype=float)
    if len(lai_per_trap) < 2:
        raise ValueError("leave-one-trap-out needs at least two traps")
    return float(np.delete(lai_per_trap, held_out).mean())


def leave_one_trap_out(trap_ids, lai_per_trap, run_lai):
    """
    One row per fold: the refitted reference LAI, the scalar ratio and each run LAI under it.

    ``run_lai``: name -> LAI of the run with the scalar fitted to all traps.
    """
    lai_per_trap = np.asarray(lai_per_trap, dtype=float)
    pooled = float(lai_per_trap.mean())
    rows = []
    for index, trap in enumerate(trap_ids):
        reference = fold_reference_lai(lai_per_trap, index)
        row = {"held_out_trap": trap, "held_out_trap_lai": float(lai_per_trap[index]),
               "reference_lai_from_other_traps": reference, "scalar_ratio": reference / pooled}
        row.update({name: value * reference / pooled for name, value in run_lai.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def load_traps(path):
    table = pd.read_csv(path)
    missing = {"trap_id", "leaf_dry_mass_g"} - set(table.columns)
    if missing:
        sys.exit(f"ERROR: {path} lacks column(s) {sorted(missing)}")
    if len(table) != N_TRAPS or table["trap_id"].nunique() != N_TRAPS:
        sys.exit(f"ERROR: {path} must hold {N_TRAPS} distinct traps, found {table['trap_id'].nunique()} "
                 f"in {len(table)} rows")
    if not np.isfinite(table["leaf_dry_mass_g"]).all() or (table["leaf_dry_mass_g"] < 0).any():
        sys.exit(f"ERROR: {path} holds a missing or negative leaf mass")
    return table


def main():
    COMPUTED.mkdir(parents=True, exist_ok=True)
    result = {"published_scalar_fitted_to": PUBLISHED_SCALAR, "per_trap_file": str(TRAP_FILE.relative_to(REPO))}
    if not TRAP_FILE.exists():
        result.update({
            "status": "not run",
            "reason": "per-trap leaf mass is not in the repository; only pooled annual LAI values are "
                      "(protocol document, Table 2)",
            "needed": {"file": str(TRAP_FILE.relative_to(REPO)),
                       "columns": {"trap_id": "1..13",
                                   "leaf_dry_mass_g": "oven-dry leaf mass of the trap, 2024 leaf cohort, "
                                                      "collections to April 2025"},
                       "check": f"the 13 rows must give a pooled LAI within {PUBLISHED_TOLERANCE} of "
                                f"{PUBLISHED_LAI} at SLA {SLA_CM2_PER_G:.0f} cm2/g and {TRAP_AREA_M2} m2 per trap"},
        })
        (COMPUTED / "heldout_trap_scalar.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"NOT RUN: {TRAP_FILE} is missing. Needed: trap_id, leaf_dry_mass_g for the {N_TRAPS} traps "
              "(2024 leaf cohort, collections to April 2025).", file=sys.stderr)
        sys.exit(2)

    traps = load_traps(TRAP_FILE)
    lai = trap_lai(traps["leaf_dry_mass_g"])
    pooled = float(lai.mean())
    if abs(pooled - PUBLISHED_LAI) > PUBLISHED_TOLERANCE:
        sys.exit(f"ERROR: the traps in {TRAP_FILE} give a pooled LAI of {pooled:.3f}, not the published "
                 f"{PUBLISHED_LAI}; this is not the data the scalar was fitted to")

    primary = json.loads(AREA_INDICES.read_text())["treatments"]["boundary_taper"]
    run_lai = {"subplot_lai": primary["subplot_full_crown"]["lai"]["value"],
               "whole_plot_lai": primary["whole_plot"]["lai"]["value"]}
    folds = leave_one_trap_out(traps["trap_id"].tolist(), lai, run_lai)
    folds.to_csv(COMPUTED / "heldout_trap_folds.csv", index=False, float_format="%.6g")
    result.update({
        "status": "run",
        "pooled_lai_from_file": pooled,
        "trap_lai": {"min": float(lai.min()), "max": float(lai.max()), "sd": float(lai.std(ddof=1))},
        "run": primary["run"],
        "all_traps": run_lai,
        "leave_one_trap_out": {
            name: {"min": float(folds[name].min()), "max": float(folds[name].max()),
                   "sd": float(folds[name].std(ddof=1)),
                   "largest_change_pct": float(100 * (folds["scalar_ratio"] - 1).abs().max())}
            for name in run_lai},
    })
    (COMPUTED / "heldout_trap_scalar.json").write_text(json.dumps(result, indent=2) + "\n")
    for name in run_lai:
        (COMPUTED / f"heldout_trap_{name}_min.tex").write_text(f"{folds[name].min():.2f}")
        (COMPUTED / f"heldout_trap_{name}_max.tex").write_text(f"{folds[name].max():.2f}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
