#!/usr/bin/env python3
"""WAI consequence of fitting the WAD S(h) table on the registered wood field.

The WAD table every v005 whole-plot run applies was fitted on the delivered
leaf-off wood field, which sits 0.75 m above the point-cloud frame.
``britz_oak_transect_v005_samecloud_wad_registered`` is the same calibration
run on the field moved onto that frame. This script reports three things and
keeps them apart:

measured, from two finished calibration runs
    the per-bin difference of the two WAD tables, the WAD global factor each
    run settled on, and the subplot area indices of each run's own field

recomputed, not a run
    whole-plot and subplot WAI of the primary whole-plot run with the
    registered table and its global factor put in place of the applied ones.
    Each wood voxel of the existing field keeps its point count. The height
    the run evaluated S(h) at (the mean z of the voxel's points) is not
    stored; it is recovered from the factor the run applied wherever the
    applied table is not flat across the voxel, and taken as the voxel centre
    elsewhere. For those voxels the result is also given with the height at
    the bottom and at the top edge of the voxel, as a bracket.

No whole-plot run has applied the registered table.

Run from anywhere:
    python manuscript/analysis/v005_wad_registered_wai.py

Writes manuscript/computed/v005_wad_registered_wai.json and
v005_sh_table_difference_wad_registered_vs_samecloud.csv.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from voxpy.vertical_calibrator import VerticalProfileCalibrator, scaling_table_difference  # noqa: E402

COMPUTED = REPO / "manuscript" / "computed"
OUTPUT = REPO / "output"
VOXEL = 0.25
PRIMARY_RUN = "britz_oak_whole_plot_v005_boundary_taper"
OFFSET_FIT = "britz_oak_transect_v005_samecloud"
REGISTERED_FIT = "britz_oak_transect_v005_samecloud_wad_registered"
FIELD_COLUMNS = ["x", "y", "z", "density_type", "density_value", "voxel_points", "scaling_factor", "tree_id",
                 "tree_height", "crown_base_height_abs", "crown_base_height_rel"]


def wad_table(calibration_dir):
    """(heights, factors) of the one WAD S(h) table in a ``vertical_calibration`` directory."""
    tables = sorted(Path(calibration_dir).glob("*_wad_vertical_scaling_factors.csv"))
    if len(tables) != 1:
        sys.exit(f"ERROR: expected one WAD S(h) table in {calibration_dir}, found {len(tables)}")
    table = pd.read_csv(tables[0]).sort_values("height_m")
    return table["height_m"].to_numpy(), table["scaling_factor"].to_numpy()


def adjusted_wad_factor(run_log):
    """WAD global factor a calibration run settled on, from its log."""
    found = re.findall(r"Adjusted WAD scaling factor from ([0-9.eE+-]+) to ([0-9.eE+-]+)", Path(run_log).read_text())
    if len(found) != 1:
        sys.exit(f"ERROR: expected one adjusted WAD scaling factor in {run_log}, found {len(found)}")
    return float(found[0][1])


def applied_factors(wood):
    """Height factor the run applied to each wood voxel: density over the globally scaled point density."""
    return wood["density_value"] / (wood["voxel_points"] / VOXEL ** 3 * VOXEL * wood["scaling_factor"])


def recover_heights(z, factor, heights, factors):
    """
    Height at which a linearly interpolated table gives ``factor`` inside the voxel centred at ``z``.

    Returns (height, recovered). ``recovered`` is False, and the height is the
    voxel centre, where the voxel lies outside the table, the table is flat
    across it, or no height inside the voxel gives the factor.
    """
    z, factor = np.asarray(z, dtype=float), np.asarray(factor, dtype=float)
    low, high = z - VOXEL / 2, z + VOXEL / 2
    at_low, at_high = np.interp(low, heights, factors), np.interp(high, heights, factors)
    inside = (low >= heights.min() - 1e-9) & (high <= heights.max() + 1e-9)
    sloped = ~np.isclose(at_low, at_high, rtol=1e-9, atol=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = (factor - at_low) / (at_high - at_low)
    recovered = inside & sloped & (fraction >= -1e-6) & (fraction <= 1 + 1e-6)
    height = np.where(recovered, low + np.clip(fraction, 0.0, 1.0) * VOXEL, z)
    return height, recovered


def table_factors(wood, height, heights, factors, bounds):
    """Factor ``boundary_taper`` gives each wood voxel at ``height``, with its tree's z range."""
    calibrator = VerticalProfileCalibrator(voxel_size=VOXEL, layer_thickness=VOXEL, scaling_bounds=bounds)
    calibrator.manual_scaling_factors["wad"] = {
        "factors": dict(zip(heights, factors)), "interpolation_method": "boundary_taper", "extrapolation_window": 5}
    result = pd.Series(np.nan, index=wood.index)
    base = wood["crown_base_height_rel"] - wood["crown_base_height_abs"]
    height = pd.Series(height, index=wood.index)
    for _, tree in wood.groupby("tree_id"):
        z_range = (float(base.loc[tree.index[0]]), float(base.loc[tree.index[0]] + tree["tree_height"].iloc[0]))
        tree_heights = height.loc[tree.index].to_numpy()
        by_height = calibrator.get_manual_scaling_factors("wad", np.unique(tree_heights), data_z_range=z_range)
        result.loc[tree.index] = [by_height[h] for h in tree_heights]
    return result


def wai(wood, density):
    """Wood surface over the wood-occupied columns: the manuscript's area-index definition."""
    return float(density.sum() * VOXEL ** 3 / (wood.groupby(["x", "y"]).ngroups * VOXEL ** 2))


def own_field_indices(run_dir):
    field = pd.read_csv(Path(run_dir) / "all_trees_combined_density.csv",
                        usecols=["x", "y", "density_type", "density_value"])
    return {{"LAD": "lai", "WAD": "wai", "PAD": "pai"}[name]: wai(voxels, voxels["density_value"])
            for name, voxels in field.groupby("density_type")}


def recompute(field, subplot_tree_ids, old_table, new_table, old_global, new_global, bounds):
    """WAI of a whole-plot field under the new table and global factor; see the module docstring."""
    wood = field[field["density_type"] == "WAD"]
    # The logs print the global factors to five significant figures.
    if not np.allclose(wood["scaling_factor"], old_global, rtol=1e-4, atol=0.0):
        sys.exit("ERROR: the field was not written with the WAD global factor of the offset fit")
    new_field_global = wood["scaling_factor"] * (new_global / old_global)
    applied = applied_factors(wood)
    height, recovered = recover_heights(wood["z"], applied, *old_table)
    reproduced = table_factors(wood, height, *old_table, bounds)
    subplot = wood["tree_id"].isin(subplot_tree_ids)
    point_density = wood["voxel_points"] / VOXEL ** 3 * VOXEL

    result = {
        "wood_voxels": int(len(wood)),
        "voxels_with_recovered_height": int(recovered.sum()),
        "wood_surface_share_with_recovered_height": float(
            wood.loc[recovered, "density_value"].sum() / wood["density_value"].sum()),
        "applied_factor_reproduction": {
            "note": "applied table evaluated at the heights used here, against the factor the run applied",
            "max_abs_relative_error_recovered": float(((reproduced / applied - 1).abs())[recovered].max()),
            "wai_whole_plot_as_run": wai(wood, wood["density_value"]),
            "wai_whole_plot_reproduced": wai(wood, point_density * wood["scaling_factor"] * reproduced),
        },
        "as_run": {"whole_plot": wai(wood, wood["density_value"]),
                   "subplot_full_crown": wai(wood[subplot], wood.loc[subplot, "density_value"])},
    }
    per_tree = {}
    for label, shift in [("height_voxel_centre", 0.0), ("height_voxel_bottom", -VOXEL / 2),
                         ("height_voxel_top", VOXEL / 2)]:
        used = np.where(recovered, height, wood["z"].to_numpy() + shift)
        density = point_density * new_field_global * table_factors(wood, used, *new_table, bounds)
        result[f"registered_table_{label}"] = {
            "whole_plot": wai(wood, density), "subplot_full_crown": wai(wood[subplot], density[subplot])}
        per_tree[label] = density.groupby(wood["tree_id"]).sum()
    change = 100 * (per_tree["height_voxel_centre"] / wood["density_value"].groupby(wood["tree_id"]).sum() - 1)
    result["per_tree_wood_area_change_pct"] = {
        f"p{q:02d}": float(np.percentile(change, q)) for q in (5, 25, 50, 75, 95)}
    for scope in ("whole_plot", "subplot_full_crown"):
        values = [result[f"registered_table_height_voxel_{edge}"][scope] for edge in ("centre", "bottom", "top")]
        result[f"{scope}_change_pct"] = {
            "centre": 100 * (values[0] / result["as_run"][scope] - 1),
            "bracket": [100 * (min(values) / result["as_run"][scope] - 1),
                        100 * (max(values) / result["as_run"][scope] - 1)]}
    return result


def main():
    for run in (PRIMARY_RUN, OFFSET_FIT, REGISTERED_FIT):
        log = OUTPUT / run / "processing_log.txt"
        if not log.exists() or "Results saved to" not in log.read_text():
            sys.exit(f"ERROR: run has not finished: {OUTPUT / run}")

    report = scaling_table_difference(OUTPUT / REGISTERED_FIT / "vertical_calibration",
                                      OUTPUT / OFFSET_FIT / "vertical_calibration")
    wad_bins = report[report["density_type"] == "wad"]
    both = wad_bins.dropna(subset=["baseline_factor", "factor"])
    unchanged = report[report["density_type"] != "wad"]
    old_global = adjusted_wad_factor(OUTPUT / OFFSET_FIT / "run.log")
    new_global = adjusted_wad_factor(OUTPUT / REGISTERED_FIT / "run.log")

    manifest = json.loads((OUTPUT / PRIMARY_RUN / "run_manifest.json").read_text())
    field = pd.read_csv(OUTPUT / PRIMARY_RUN / "all_trees_combined_density.csv", usecols=FIELD_COLUMNS)
    subplot_field = pd.read_csv(OUTPUT / OFFSET_FIT / "all_trees_combined_density.csv",
                                usecols=["density_type", "tree_id"])
    subplot_tree_ids = set(subplot_field.loc[subplot_field["density_type"] == "LAD", "tree_id"].unique())
    applied_table = wad_table(Path(manifest["vertical_calibration"]["tables"]["wad"]["path"]).parent)

    result = {
        "measured_from_calibration_runs": {
            "offset_fit": OFFSET_FIT,
            "registered_fit": REGISTERED_FIT,
            "wad_table": {
                "offset_fit_height_range_m": [float(wad_bins.dropna(subset=["baseline_factor"])["height_m"].min()),
                                              float(wad_bins.dropna(subset=["baseline_factor"])["height_m"].max())],
                "registered_fit_height_range_m": [float(wad_bins.dropna(subset=["factor"])["height_m"].min()),
                                                  float(wad_bins.dropna(subset=["factor"])["height_m"].max())],
                "bins_in_both": int(len(both)),
                "ratio_min": float(both["ratio"].min()),
                "ratio_min_height_m": float(both.loc[both["ratio"].idxmin(), "height_m"]),
                "ratio_max": float(both["ratio"].max()),
                "ratio_max_height_m": float(both.loc[both["ratio"].idxmax(), "height_m"]),
                "median_abs_relative_difference": float((both["ratio"] - 1).abs().median()),
            },
            "lad_pad_tables_max_abs_relative_difference": float((unchanged["ratio"] - 1).abs().max()),
            "wad_global_factor": {"offset_fit": old_global, "registered_fit": new_global,
                                  "change_pct": 100 * (new_global / old_global - 1)},
            "subplot_own_field": {OFFSET_FIT: own_field_indices(OUTPUT / OFFSET_FIT),
                                  REGISTERED_FIT: own_field_indices(OUTPUT / REGISTERED_FIT)},
        },
        "recomputed_not_a_run": dict(
            {"field": PRIMARY_RUN,
             "method": "wood voxels of the existing field re-weighted by registered table x registered global "
                       "factor; boundary_taper, with the tree z range from the tree base and tree height"},
            **recompute(field, subplot_tree_ids, applied_table,
                        wad_table(OUTPUT / REGISTERED_FIT / "vertical_calibration"), old_global, new_global,
                        manifest["vertical_calibration"]["scaling_factor_bounds"])),
    }

    COMPUTED.mkdir(parents=True, exist_ok=True)
    report.to_csv(COMPUTED / "v005_sh_table_difference_wad_registered_vs_samecloud.csv", index=False)
    (COMPUTED / "v005_wad_registered_wai.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
