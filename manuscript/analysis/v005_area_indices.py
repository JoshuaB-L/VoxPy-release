#!/usr/bin/env python3
"""Whole-plot and subplot LAI, WAI and PAI of the v005 runs, per upper-canopy treatment.

Reads the voxel fields the v005 whole-plot runs wrote under ``output/`` and
integrates them with the manuscript's area-index definition (the one
``plots/stats_exporter.py`` uses): the summed voxel surface of a density type
divided by the projected area of the unique voxel columns that type occupies.

Per treatment (boundary_taper is the primary run; last_value and
slope_unclamped are the sensitivity runs):
    whole plot          every voxel of the run
    subplot, full crown the trees of the subplot calibration run, with their
                        whole crowns, over the columns those crowns occupy
                        (Method B, the published subplot value)
    subplot, polygon    the voxel columns whose centre lies inside the subplot
                        polygon (manuscript/analysis/subplot_hull_xy.txt), over
                        the occupied columns and over the polygon area
    share above 5.25 m  the fraction of leaf surface in voxels whose centre is
                        above z = 5.25 m, the height above which the VoxLAD
                        reference is unreliable

Heights are z of the source point cloud (scanner project frame), not height
above ground; the 5.25 m threshold is in that frame, as the S(h) tables are.

The three treatments are not equally clean tests of the upper canopy.
boundary_taper and slope_unclamped interpolate S(h) linearly inside the height
range of the table and differ only outside it. last_value is a step function
inside the range as well (``VerticalProfileCalibrator.get_manual_scaling_factors``),
so its difference from the primary run is mostly made inside the range. The
surface of every density type is therefore also given below, within and above
the height range of its applied table, so the part of a difference that is an
upper-canopy effect can be read off. The 5% rule is applied to every treatment.

A run whose ``processing_log.txt`` does not yet report "Results saved to" is
recorded as pending and gets no value. The range across treatments is written
only when every treatment has finished.

Also writes the per-bin difference between the S(h) tables refitted on the
same cloud and the tables the whole-plot runs apply.

Run from anywhere:
    python manuscript/analysis/v005_area_indices.py

Writes manuscript/computed/v005_*.tex, v005_area_indices.json and
v005_sh_table_difference_samecloud_vs_shared_grid.csv.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voxlad_reference_reconciliation import inside_polygon, polygon_area  # noqa: E402
from voxpy.vertical_calibrator import scaling_table_difference  # noqa: E402

COMPUTED = REPO / "manuscript" / "computed"
HULL = REPO / "manuscript" / "analysis" / "subplot_hull_xy.txt"
OUTPUT = REPO / "output"
VOXEL = 0.25
RELIABILITY_Z = 5.25
FLAG_PCT = 5.0
PRIMARY = "boundary_taper"
TREATMENTS = {
    "boundary_taper": "britz_oak_whole_plot_v005_boundary_taper",
    "last_value": "britz_oak_whole_plot_v005_last_value",
    "slope_unclamped": "britz_oak_whole_plot_v005_slope_unclamped",
}
SUBPLOT_RUN = "britz_oak_transect_v005_samecloud"
# The S(h) tables every v005 whole-plot run applies (in the VoxPy run checkout).
APPLIED_TABLES = (REPO.parent / "voxpy-v7_004" / "output" / "britz_oak_transect_v004_shared_grid"
                  / "vertical_calibration")
# Values the submitted manuscript states (computed/*_wholeplot_integrated, *_transect_fullcrown).
PUBLISHED = {
    "whole_plot": {"lai": 2.42, "wai": 0.82, "pai": 3.09},
    "subplot_full_crown": {"lai": 2.20, "wai": 0.76, "pai": 2.84},
}
INDEX_OF = {"LAD": "lai", "WAD": "wai", "PAD": "pai"}
WAI_NOTE = (
    "WAD and WAI of these runs come from an S(h) table fitted on the delivered leaf-off wood field, "
    "which sits 0.75 m above the point-cloud frame (audit/2026-11_voxlad_reference_reconciliation.md, "
    "section 5). britz_oak_transect_v005_samecloud_wad_registered is the fit on the registered field."
)


def run_finished(run_dir):
    log = Path(run_dir) / "processing_log.txt"
    return log.exists() and "Results saved to" in log.read_text()


def load_field(run_dir):
    return pd.read_csv(Path(run_dir) / "all_trees_combined_density.csv",
                       usecols=["x", "y", "z", "density_type", "density_value", "tree_id"])


def area_indices(field, ground_area=None):
    """LAI, WAI and PAI of a voxel field: surface over the occupied columns, or over ``ground_area``."""
    result = {}
    for density_type, name in INDEX_OF.items():
        voxels = field[field["density_type"] == density_type]
        surface = float(voxels["density_value"].sum() * VOXEL ** 3)
        footprint = float(voxels.groupby(["x", "y"]).ngroups * VOXEL ** 2)
        area = footprint if ground_area is None else float(ground_area)
        result[name] = {"value": surface / area if area > 0 else 0.0, "surface_m2": surface,
                        "area_m2": area, "voxels": int(len(voxels))}
    return result


def leaf_share_above(field, z):
    """Fraction of leaf surface in voxels whose centre is above ``z``."""
    leaf = field[field["density_type"] == "LAD"]
    return float(leaf.loc[leaf["z"] > z, "density_value"].sum() / leaf["density_value"].sum())


def table_height_ranges(tables_dir):
    """Height range (m) of the applied S(h) table of each area index."""
    ranges = {}
    for density_type, name in INDEX_OF.items():
        tables = sorted(Path(tables_dir).glob(f"*_{density_type.lower()}_vertical_scaling_factors.csv"))
        if len(tables) != 1:
            sys.exit(f"ERROR: expected one {density_type} S(h) table in {tables_dir}, found {len(tables)}")
        heights = pd.read_csv(tables[0])["height_m"]
        ranges[name] = (float(heights.min()), float(heights.max()))
    return ranges


def surface_by_table_range(field, table_ranges):
    """Surface (m2) of each density type in voxels centred below, within and above its table's range."""
    result = {}
    for density_type, name in INDEX_OF.items():
        voxels = field[field["density_type"] == density_type]
        low, high = table_ranges[name]
        surface = voxels["density_value"] * VOXEL ** 3
        result[name] = {"table_height_min_m": low, "table_height_max_m": high,
                        "below_m2": float(surface[voxels["z"] < low].sum()),
                        "within_m2": float(surface[(voxels["z"] >= low) & (voxels["z"] <= high)].sum()),
                        "above_m2": float(surface[voxels["z"] > high].sum())}
    return result


def change_pct(value, published):
    return 100.0 * (value - published) / published


def treatment_result(run_dir, subplot_tree_ids, hull, table_ranges=None):
    """Area indices of one whole-plot run, or its pending status."""
    run_dir = Path(run_dir)
    if not run_finished(run_dir):
        return {"run": run_dir.name, "status": "pending"}
    field = load_field(run_dir)
    full_crown = field[field["tree_id"].isin(subplot_tree_ids)]
    in_polygon = field[inside_polygon(field["x"].to_numpy(), field["y"].to_numpy(), hull)]
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    density_csv = run_dir / "all_trees_combined_density.csv"
    result = {
        "run": run_dir.name,
        "status": "finished",
        "interpolation_method": manifest.get("vertical_calibration", {}).get("interpolation_method"),
        "config": manifest["config"],
        "code_commit": manifest["code"]["commit"],
        "field_sha256": hashlib.sha256(density_csv.read_bytes()).hexdigest(),
        "trees": int(field["tree_id"].nunique()),
        "whole_plot": area_indices(field),
        "subplot_full_crown": dict(area_indices(full_crown), trees=int(full_crown["tree_id"].nunique())),
        "subplot_polygon_footprint": area_indices(in_polygon),
        "subplot_polygon_ground": area_indices(in_polygon, ground_area=polygon_area(hull)),
        "leaf_share_above_reliability_z": leaf_share_above(field, RELIABILITY_Z),
    }
    result["change_from_published_pct"] = {
        scope: {name: change_pct(result[scope][name]["value"], published)
                for name, published in PUBLISHED[scope].items()}
        for scope in PUBLISHED}
    result["lai_flag"] = {
        scope: {"lai_change_pct": changes["lai"], "exceeds_limit": bool(abs(changes["lai"]) > FLAG_PCT)}
        for scope, changes in result["change_from_published_pct"].items()}
    if table_ranges is not None:
        result["surface_by_table_range"] = surface_by_table_range(field, table_ranges)
    return result


def collect(output_root=OUTPUT, hull_path=HULL, table_ranges=None):
    """Results of every treatment, the range across them and the 5% flag on each run's LAI."""
    output_root = Path(output_root)
    hull = np.loadtxt(hull_path)
    subplot_dir = output_root / SUBPLOT_RUN
    if not run_finished(subplot_dir):
        sys.exit(f"ERROR: the subplot calibration run has not finished: {subplot_dir}")
    subplot_field = load_field(subplot_dir)
    subplot_tree_ids = set(subplot_field.loc[subplot_field["density_type"] == "LAD", "tree_id"].unique())

    treatments = {name: treatment_result(output_root / run, subplot_tree_ids, hull, table_ranges)
                  for name, run in TREATMENTS.items()}
    finished = {name: t for name, t in treatments.items() if t["status"] == "finished"}
    pending = sorted(set(treatments) - set(finished))

    value_range = None
    if not pending:
        value_range = {
            scope: {name: {"min": min(t[scope][name]["value"] for t in finished.values()),
                           "max": max(t[scope][name]["value"] for t in finished.values())}
                    for name in INDEX_OF.values()}
            for scope in ("whole_plot", "subplot_full_crown")}
        shares = [t["leaf_share_above_reliability_z"] for t in finished.values()]
        value_range["leaf_share_above_reliability_z"] = {"min": min(shares), "max": max(shares)}

    flag = finished[PRIMARY]["lai_flag"] if PRIMARY in finished else None

    return {
        "definition": "area index = sum(density x 0.25^3 m3) / (unique occupied voxel columns x 0.0625 m2), "
                      "per density type; 'ground' variants divide by the subplot polygon area instead",
        "vertical_frame": "z of the source point cloud (scanner project frame), voxel centres; "
                          "not height above ground",
        "reliability_z_m": RELIABILITY_Z,
        "subplot_polygon": {"path": str(Path(hull_path).name), "vertices": int(len(hull)),
                            "area_m2": float(polygon_area(hull))},
        "subplot_run": {"run": SUBPLOT_RUN, "trees_with_leaf_voxels": len(subplot_tree_ids),
                        "own_field": area_indices(subplot_field)},
        "published": PUBLISHED,
        "primary_treatment": PRIMARY,
        "flag_limit_pct": FLAG_PCT,
        "primary_flag": flag,
        "treatments_exceeding_flag_limit": sorted(
            name for name, t in finished.items() if any(f["exceeds_limit"] for f in t["lai_flag"].values())),
        "pending_treatments": pending,
        "range_across_treatments": value_range,
        "wai_note": WAI_NOTE,
        "treatments": treatments,
    }


def table_difference(calibration_dir, baseline_dir):
    """Per-bin S(h) difference of the same-cloud refit from the applied tables, and its summary."""
    report = scaling_table_difference(calibration_dir, baseline_dir)
    summary = {}
    for density_type, bins in report.groupby("density_type"):
        both = bins.dropna(subset=["baseline_factor", "factor"])
        summary[density_type] = {
            "bins_in_both": int(len(both)),
            "bins_in_one_only": int(len(bins) - len(both)),
            "height_min_m": float(bins["height_m"].min()),
            "height_max_m": float(bins["height_m"].max()),
            "max_abs_relative_difference": float((both["ratio"] - 1).abs().max()),
        }
    return report, summary


def tex_values(result):
    """Name to formatted value, for finished treatments only."""
    values = {}
    for name, treatment in result["treatments"].items():
        if treatment["status"] != "finished":
            continue
        for index in INDEX_OF.values():
            values[f"v005_{name}_{index}_wholeplot"] = f"{treatment['whole_plot'][index]['value']:.2f}"
            values[f"v005_{name}_{index}_subplot_fullcrown"] = (
                f"{treatment['subplot_full_crown'][index]['value']:.2f}")
        values[f"v005_{name}_leaf_share_above_5_25_pct"] = (
            f"{100 * treatment['leaf_share_above_reliability_z']:.1f}")
        values[f"v005_{name}_lai_wholeplot_change_pct"] = (
            f"{treatment['change_from_published_pct']['whole_plot']['lai']:+.1f}")
    if result["range_across_treatments"] is not None:
        for index in INDEX_OF.values():
            bounds = result["range_across_treatments"]["whole_plot"][index]
            values[f"v005_{index}_wholeplot_min"] = f"{bounds['min']:.2f}"
            values[f"v005_{index}_wholeplot_max"] = f"{bounds['max']:.2f}"
        share = result["range_across_treatments"]["leaf_share_above_reliability_z"]
        values["v005_leaf_share_above_5_25_pct_min"] = f"{100 * share['min']:.1f}"
        values["v005_leaf_share_above_5_25_pct_max"] = f"{100 * share['max']:.1f}"
    return values


def main():
    if not APPLIED_TABLES.is_dir():
        sys.exit(f"ERROR: applied S(h) tables not found: {APPLIED_TABLES}")
    result = collect(table_ranges=table_height_ranges(APPLIED_TABLES))
    report, result["sh_table_difference_samecloud_vs_shared_grid"] = table_difference(
        OUTPUT / SUBPLOT_RUN / "vertical_calibration", APPLIED_TABLES)

    COMPUTED.mkdir(parents=True, exist_ok=True)
    for stale in COMPUTED.glob("v005_*.tex"):
        stale.unlink()
    values = tex_values(result)
    for name, value in values.items():
        (COMPUTED / f"{name}.tex").write_text(value)
    report.to_csv(COMPUTED / "v005_sh_table_difference_samecloud_vs_shared_grid.csv", index=False)
    (COMPUTED / "v005_area_indices.json").write_text(json.dumps(result, indent=2) + "\n")

    for name, treatment in result["treatments"].items():
        if treatment["status"] != "finished":
            print(f"{name}: pending ({treatment['run']})")
            continue
        whole, sub = treatment["whole_plot"], treatment["subplot_full_crown"]
        print(f"{name}: whole plot LAI {whole['lai']['value']:.3f} WAI {whole['wai']['value']:.3f} "
              f"PAI {whole['pai']['value']:.3f}; subplot full crown LAI {sub['lai']['value']:.3f} "
              f"WAI {sub['wai']['value']:.3f} PAI {sub['pai']['value']:.3f} ({sub['trees']} trees); "
              f"leaf share above z {RELIABILITY_Z} m {100 * treatment['leaf_share_above_reliability_z']:.2f}%")
        for scope, flag in treatment["lai_flag"].items():
            verdict = "FLAG: exceeds" if flag["exceeds_limit"] else "within"
            print(f"  {scope} LAI {flag['lai_change_pct']:+.2f}% from published "
                  f"{PUBLISHED[scope]['lai']}: {verdict} {FLAG_PCT}%")
        primary = result["treatments"][PRIMARY]
        if name != PRIMARY and primary["status"] == "finished":
            for index in INDEX_OF.values():
                parts, base = treatment["surface_by_table_range"][index], primary["surface_by_table_range"][index]
                print(f"  {index.upper()} surface minus {PRIMARY}: "
                      + ", ".join(f"{part} table range {parts[f'{part}_m2'] - base[f'{part}_m2']:+.1f} m2"
                                  for part in ("below", "within", "above"))
                      + f" (table z {parts['table_height_min_m']} to {parts['table_height_max_m']} m)")
    if result["pending_treatments"]:
        print(f"range across treatments not written; pending: {', '.join(result['pending_treatments'])}")
    print(f"Wrote {len(values)} .tex values, v005_area_indices.json and the S(h) difference table to {COMPUTED}")


if __name__ == "__main__":
    main()
