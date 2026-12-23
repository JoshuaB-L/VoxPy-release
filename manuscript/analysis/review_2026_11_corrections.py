#!/usr/bin/env python3
"""Recompute, from the run outputs, four corrections made to an earlier draft of the paper.

An internal review found four defects of the draft. Each is recomputed here from
the run outputs.

1. Denominator. Every area index of the draft is the summed voxel surface over
   the footprint of the occupied voxel columns. The same surfaces are divided
   here by the area of a declared polygon instead, with the rule the airborne
   check uses (voxel column centre inside the polygon):
       subplot polygon       manuscript/analysis/subplot_hull_xy.txt (178.3 m2)
       plot boundary         the oak plot boundary of Zenodo record 17661804,
                             taken into the project frame as in
                             wholeplot_airborne_check.py (1,491 m2)
       scan-position hull    manuscript/analysis/wholeplot_hull_xy.txt (2,018 m2)
2. The "4.5%" between the subplot calibration run and the whole-plot run
   clipped to the subplot polygon, split into leaf area and denominator, with
   the number of the subplot run's columns whose centre lies outside the
   polygon (its cloud is clipped point by point, the whole-plot field column by
   column).
3. Short-to-tall transfer. heldout_tree_transfer.py builds S(z) as the mean of
   the reference over reference-positive voxels divided by the mean of VoxPy
   over occupied voxels. The height split is recomputed with that estimator
   (reproducing the draft's figures) and with S(z) as a ratio of layer totals
   over the same voxels (zeros kept), everything else unchanged.
4. Ground. The declared ground model of the ray-tracing project (0.5 m cells,
   cell key floor(xy / 0.5), leaf-on project frame) against the lowest voxel
   of each segmented tree in the primary whole-plot run.

Inputs are read only. Run outputs: ``--output`` (default: the v005 runs in the
voxpy-v7_004-rse checkout). Reference fields: ``--fields``.

Run:
    python manuscript/analysis/review_2026_11_corrections.py

Writes manuscript/computed/review_2026_11_corrections.json.
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import heldout_tree_transfer as ht  # noqa: E402
from voxlad_reference_reconciliation import inside_polygon, polygon_area  # noqa: E402
from voxpy.data_models import VerticalProfile  # noqa: E402

COMPUTED = REPO / "manuscript" / "computed"
RUNS = REPO.parent / "voxpy-v7_004-rse" / "output"
FIELDS = REPO.parent / "voxpy-v7_004-rse" / "input" / "calibration_models" / "voxlad"
GROUND_MODEL = Path("external/density/ground/ground_model.npz")
GROUND_CELL = 0.5
VOXEL = 0.25
SUBPLOT_RUN = "britz_oak_transect_v005_samecloud"
TREATMENTS = {
    "boundary_taper": "britz_oak_whole_plot_v005_boundary_taper",
    "last_value": "britz_oak_whole_plot_v005_last_value",
    "slope_unclamped": "britz_oak_whole_plot_v005_slope_unclamped",
}
PRIMARY = "boundary_taper"
INDEX_OF = {"LAD": "lai", "WAD": "wai", "PAD": "pai"}
LITTERFALL_LAI = 2.19


# ── 1 and 2: denominators ─────────────────────────────────────────────────

def polygons():
    import wholeplot_airborne_check as wac
    subplot = np.loadtxt(HERE / "subplot_hull_xy.txt")
    hull = np.loadtxt(HERE / "wholeplot_hull_xy.txt")
    boundary, _ = wac.record_boundary()
    return {"subplot_polygon": subplot, "plot_boundary": boundary, "scan_position_hull": hull}


def load_field(run_dir):
    return pd.read_csv(Path(run_dir) / "all_trees_combined_density.csv",
                       usecols=["x", "y", "z", "density_type", "density_value", "tree_id"])


def indices(field, polys):
    """Per density type: surface, footprint and index per footprint; surface and index per polygon area."""
    result = {}
    for density_type, name in INDEX_OF.items():
        voxels = field[field["density_type"] == density_type]
        surface = float(voxels["density_value"].sum() * VOXEL ** 3)
        footprint = float(voxels.groupby(["x", "y"]).ngroups * VOXEL ** 2)
        entry = {"surface_m2": surface, "footprint_m2": footprint, "per_footprint": surface / footprint,
                 "per_polygon": {}}
        for pname, vertices in polys.items():
            inside = inside_polygon(voxels["x"].to_numpy(), voxels["y"].to_numpy(), vertices)
            s_in = float(voxels.loc[inside, "density_value"].sum() * VOXEL ** 3)
            area = float(polygon_area(vertices))
            entry["per_polygon"][pname] = {
                "polygon_area_m2": area, "surface_inside_m2": s_in, "surface_outside_m2": surface - s_in,
                "per_ground": s_in / area,
                "footprint_inside_m2": float(voxels[inside].groupby(["x", "y"]).ngroups * VOXEL ** 2)}
        result[name] = entry
    return result


def denominators(runs):
    polys = polygons()
    subplot_vertices = polys["subplot_polygon"]
    sub_field = load_field(runs / SUBPLOT_RUN)
    sub_trees = set(sub_field.loc[sub_field["density_type"] == "LAD", "tree_id"].unique())
    out = {"polygons_m2": {k: float(polygon_area(v)) for k, v in polys.items()},
           "inside_rule": "voxel column centre inside the polygon (crossing number, half-open edges)",
           "subplot_run": {"run": SUBPLOT_RUN, "trees": len(sub_trees), **indices(sub_field, polys)},
           "treatments": {}}

    # columns of the subplot run whose centre is outside the subplot polygon
    leaf = sub_field[sub_field["density_type"] == "LAD"]
    cols = leaf.groupby(["x", "y"])["density_value"].sum().reset_index()
    outside = ~inside_polygon(cols["x"].to_numpy(), cols["y"].to_numpy(), subplot_vertices)
    out["subplot_run"]["leaf_columns_centre_outside_polygon"] = {
        "columns": int(outside.sum()), "area_m2": float(outside.sum() * VOXEL ** 2),
        "surface_m2": float(cols.loc[outside, "density_value"].sum() * VOXEL ** 3)}

    for name, run in TREATMENTS.items():
        field = load_field(runs / run)
        clipped = field[inside_polygon(field["x"].to_numpy(), field["y"].to_numpy(), subplot_vertices)]
        crowns = field[field["tree_id"].isin(sub_trees)]
        out["treatments"][name] = {
            "run": run, "trees": int(field["tree_id"].nunique()),
            "trees_with_any_voxel_inside_plot_boundary": int(field.loc[inside_polygon(
                field["x"].to_numpy(), field["y"].to_numpy(), polys["plot_boundary"]), "tree_id"].nunique()),
            "whole_plot": indices(field, polys),
            "subplot_polygon_clip": indices(clipped, {"subplot_polygon": subplot_vertices}),
            "subplot_full_crown": indices(crowns, {}),
        }

    a = out["subplot_run"]["lai"]
    b = out["treatments"][PRIMARY]["subplot_polygon_clip"]["lai"]
    out["four_point_five_pct"] = {
        "subplot_run_lai_per_footprint": a["per_footprint"],
        "wholeplot_clip_lai_per_footprint": b["per_footprint"],
        "ratio_per_footprint": b["per_footprint"] / a["per_footprint"],
        "leaf_area_ratio": b["surface_m2"] / a["surface_m2"],
        "footprint_ratio": b["footprint_m2"] / a["footprint_m2"],
        "footprint_difference_m2": a["footprint_m2"] - b["footprint_m2"],
        "subplot_run_lai_per_polygon": a["per_polygon"]["subplot_polygon"]["per_ground"],
        "wholeplot_clip_lai_per_polygon": b["per_polygon"]["subplot_polygon"]["per_ground"],
        "ratio_per_polygon": (b["per_polygon"]["subplot_polygon"]["per_ground"]
                              / a["per_polygon"]["subplot_polygon"]["per_ground"]),
    }
    w = out["treatments"][PRIMARY]["whole_plot"]
    f = out["treatments"][PRIMARY]["subplot_full_crown"]
    contrast = {}
    for idx in ("lai", "pai"):
        contrast[idx] = {
            "per_footprint_wholeplot_over_full_crown": w[idx]["per_footprint"] / f[idx]["per_footprint"],
            "per_ground_boundary_over_subplot_polygon": (
                w[idx]["per_polygon"]["plot_boundary"]["per_ground"]
                / w[idx]["per_polygon"]["subplot_polygon"]["per_ground"]),
            "per_ground_hull_over_subplot_polygon": (
                w[idx]["per_polygon"]["scan_position_hull"]["per_ground"]
                / w[idx]["per_polygon"]["subplot_polygon"]["per_ground"]),
        }
    out["wholeplot_over_subplot"] = contrast
    return out


# ── 3: S(z) estimator and the height split ────────────────────────────────

def fit_fold_sum_ratio(data, calibration, density_type="lad", method=ht.PRIMARY_METHOD):
    """``ht.fit_fold`` with S(z) = sum of reference / sum of VoxPy over the same occupied voxels."""
    calibration = np.asarray(calibration, dtype=int)
    if len(calibration) == 0:
        return None
    rows = np.isin(data.row_tree, calibration)
    n_voxels, n_layers = len(data.voxel_layer), len(data.layer_z)
    raw = np.bincount(data.row_voxel[rows], data.row_raw[rows], n_voxels)
    ref = data.voxel_ref * np.bincount(data.row_voxel[rows], data.row_share[rows], n_voxels)
    if raw.sum() <= 0 or ref.sum() <= 0:
        return None
    raw = raw * (ref.sum() / raw.sum())
    occupied = raw > 0
    count = np.bincount(data.voxel_layer[occupied], minlength=n_layers)
    keep = count >= ht.MIN_OCCUPIED_PER_LAYER
    raw_total = np.where(keep, np.bincount(data.voxel_layer[occupied], raw[occupied], n_layers), 0.0)
    ref_total = np.where(keep, np.bincount(data.voxel_layer[occupied], ref[occupied], n_layers), 0.0)
    with_target = np.flatnonzero(ref_total != 0)
    if len(with_target) == 0:
        return None
    span = slice(with_target[0], with_target[-1] + 1)
    bottoms = data.layer_z - VOXEL / 2
    # Same fitting function as the run; totals in place of means (one profile per layer, same voxels).
    with contextlib.redirect_stdout(io.StringIO()):
        table = ht._calibrator(ht.FIT_BOUNDS["lower"]).calculate_vertical_scaling_factors(
            VerticalProfile(bottoms, raw_total, VOXEL),
            VerticalProfile(bottoms[span], ref_total[span], VOXEL), density_type)
    if len(table) < 2:
        return None
    heights = np.array(sorted(table))
    factors = np.array([table[h] for h in heights], dtype=float)
    applied = ht.factor_matrix(data, heights, factors, calibration, method, density_type)
    calibrated = (data.raw_sum[calibration] * applied[calibration]).sum() * VOXEL ** 3
    if calibrated <= 0:
        return None
    return ht.Fit(heights, factors, float(data.ref_area[calibration].sum() / calibrated))


def layer_coverage(data, trees):
    """Per layer: share of the trees' occupied voxels that carry a positive reference value."""
    rows = np.isin(data.row_tree, trees)
    occ = np.zeros(len(data.voxel_layer), bool)
    occ[data.row_voxel[rows]] = True
    layer = data.voxel_layer
    n_occ = np.bincount(layer[occ], minlength=len(data.layer_z))
    n_pos = np.bincount(layer[occ & (data.voxel_ref > 0)], minlength=len(data.layer_z))
    return {f"{z:.3f}": (float(p / o) if o else None) for z, o, p in zip(data.layer_z, n_occ, n_pos) if o}


def summarise_split(split):
    out = {"n_short": split["n_short"], "n_tall": split["n_tall"],
           "short_height_m": split["short_height_m"], "tall_height_m": split["tall_height_m"],
           "short_to_tall": {}, "tall_to_short_total_bias_pct":
               split["calibrate_tall_predict_short"].get("full_height", {}).get("total_bias_pct")}
    for rule, r in split["calibrate_short_predict_tall"].items():
        if r.get("failed"):
            out["short_to_tall"][rule] = {"failed": True}
            continue
        out["short_to_tall"][rule] = {
            "total_bias_pct": r["full_height"]["total_bias_pct"],
            "median_abs_error_pct": r["full_height"]["median_abs_error_pct"],
            "total_bias_within_table_pct": r["total_bias_within_table_pct"],
            "total_bias_above_table_pct": r["total_bias_above_table_pct"],
            "table_z_range_m": r["table_z_range_m"],
            "top_three_bins": dict(list(r["table"].items())[-3:]),
        }
    return out


def height_split(runs, fields):
    ht.OUTPUT = runs
    ht.FIELD_DIR = fields
    data, run = ht.load_inputs("lad")
    data = ht.use_whole_tree_frame(data, ht.primary_run_tree_frame("lad"))
    conditional = ht.height_stratified(data, "lad")
    original = ht.fit_fold
    try:
        ht.fit_fold = fit_fold_sum_ratio
        sum_ratio = ht.height_stratified(data, "lad")
        full_sum = fit_fold_sum_ratio(data, np.arange(data.n_trees))
    finally:
        ht.fit_fold = original
    full_cond = ht.fit_fold(data, np.arange(data.n_trees))
    short, _ = ht.height_folds(data.tree_height)
    return {
        "voxpy_run": run, "trees_scored": int(data.n_trees),
        "conditional_mean_estimator": summarise_split(conditional),
        "sum_ratio_estimator": summarise_split(sum_ratio),
        "short_trees_reference_positive_share_by_layer": layer_coverage(data, short),
        "full_fit_shape": {
            "note": "each full-data table divided by its mean, so the two estimators compare in shape",
            "conditional_mean": {f"{h:.3f}": float(v) for h, v in
                                 zip(full_cond.heights, full_cond.factors / full_cond.factors.mean())},
            "sum_ratio": {f"{h:.3f}": float(v) for h, v in
                          zip(full_sum.heights, full_sum.factors / full_sum.factors.mean())},
        },
    }


# ── 4: ground ─────────────────────────────────────────────────────────────

def ground(runs):
    g = np.load(GROUND_MODEL, allow_pickle=False)
    key, gz = g["ground_key"], g["ground_z"]
    cx, cy = (key[:, 0] + 0.5) * GROUND_CELL, (key[:, 1] + 0.5) * GROUND_CELL
    polys = polygons()
    q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    meta = json.loads(GROUND_MODEL.with_suffix(".json").read_text())
    out = {"model": str(GROUND_MODEL), "rule": meta.get("rule"), "echo_filter": meta.get("echo_filter"),
           "subsampling": meta.get("departure"), "positions": len(meta.get("positions", [])),
           "cells": int(len(gz)), "cell_m": GROUND_CELL, "quantiles": q, "by_polygon": {}}
    for name, vertices in polys.items():
        inside = inside_polygon(cx, cy, vertices)
        out["by_polygon"][name] = {"cells": int(inside.sum()),
                                   "ground_z_quantiles": np.quantile(gz[inside], q).round(3).tolist()}
    hull = inside_polygon(cx, cy, polys["scan_position_hull"])
    ok = hull & (gz < -0.8)     # cells above -0.8 m hold low vegetation or stems (the review's cut)
    design = np.column_stack([cx[ok], cy[ok], np.ones(ok.sum())])
    coef, *_ = np.linalg.lstsq(design, gz[ok], rcond=None)
    resid = gz[ok] - design @ coef
    out["plane_fit_hull_cells_below_minus_0_8"] = {
        "cells": int(ok.sum()), "slope_x_m_per_m": float(coef[0]), "slope_y_m_per_m": float(coef[1]),
        "residual_sd_m": float(resid.std()), "cells_above_minus_0_8_in_hull": int((hull & ~ok).sum())}
    tiles = []
    for x0 in range(-40, 50, 10):
        for y0 in range(-10, 80, 10):
            m = ok & (cx >= x0) & (cx < x0 + 10) & (cy >= y0) & (cy < y0 + 10)
            if m.sum() > 50:
                tiles.append(float(gz[m].mean()))
    out["tile_10m_means"] = {"tiles": len(tiles), "min": min(tiles), "max": max(tiles)}

    # lowest voxel of every tree in the primary run, against the ground cell beneath it
    field = pd.read_csv(runs / TREATMENTS[PRIMARY] / "all_trees_combined_density.csv",
                        usecols=["x", "y", "z", "tree_id", "tree_height", "crown_base_height_abs",
                                 "crown_base_height_rel"])
    lookup = {(int(i), int(j)): float(z) for (i, j), z in zip(key, gz)}
    low = field.loc[field.groupby("tree_id")["z"].idxmin()]
    first = field.groupby("tree_id").first()
    base = (first["crown_base_height_rel"] - first["crown_base_height_abs"]).loc[low["tree_id"]].to_numpy()
    top = base + first["tree_height"].loc[low["tree_id"]].to_numpy()
    gk = np.floor(low[["x", "y"]].to_numpy() / GROUND_CELL).astype(np.int64)
    gtree = np.array([lookup.get((int(i), int(j)), np.nan) for i, j in gk])
    gap = base - gtree
    valid = np.isfinite(gap)
    out["trees"] = {
        "n": int(len(low)), "with_ground_cell": int(valid.sum()),
        "lowest_point_z_quantiles": np.quantile(base, q).round(3).tolist(),
        "lowest_voxel_centre_z_quantiles": np.quantile(low["z"], q).round(3).tolist(),
        "ground_under_lowest_point_quantiles": np.quantile(gtree[valid], q).round(3).tolist(),
        "lowest_point_above_ground_quantiles": np.quantile(gap[valid], q).round(3).tolist(),
        "lowest_point_above_ground_mean": float(gap[valid].mean()),
    }
    tallest = int(np.argmax(first["tree_height"].loc[low["tree_id"]].to_numpy()))
    out["trees"]["tallest_tree"] = {
        "tree_id": int(low["tree_id"].iloc[tallest]), "height_m": float(first["tree_height"].max()),
        "top_z_m": float(top[tallest]), "ground_z_m": float(gtree[tallest]),
        "top_above_ground_m": float(top[tallest] - gtree[tallest])}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=RUNS, help="directory holding the v005 run outputs")
    parser.add_argument("--fields", type=Path, default=FIELDS, help="directory holding the VoxLAD fields")
    args = parser.parse_args()
    for path in [args.output / SUBPLOT_RUN, *(args.output / r for r in TREATMENTS.values()), args.fields,
                 GROUND_MODEL]:
        if not Path(path).exists():
            sys.exit(f"ERROR: input not found: {path}")
    result = {
        "source": "independent review of 20 Nov 2026, sections 2.5 and 3.2 to 3.4; recomputed from run outputs",
        "runs": str(args.output),
        "litterfall_lai": LITTERFALL_LAI,
        "denominators": denominators(args.output),
        "height_split": height_split(args.output, args.fields),
        "ground": ground(args.output),
    }
    COMPUTED.mkdir(parents=True, exist_ok=True)
    path = COMPUTED / "review_2026_11_corrections.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("denominators",)}["denominators"]["four_point_five_pct"], indent=1))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
