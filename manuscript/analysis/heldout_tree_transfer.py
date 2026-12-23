#!/usr/bin/env python3
"""Held-out agreement of VoxPy with the VoxLAD reference, with the tree as the unit.

Every number here is agreement with a model reference (VoxLAD on three scan
positions), not accuracy against a measured truth.

Inputs, per density type (LAD, PAD, WAD)
    VoxPy   the per-tree voxel field of the subplot calibration run
            (``all_trees_combined_<type>.csv``): point count per voxel per tree
            on the shared 0.25 m grid. LAD and PAD from
            britz_oak_transect_v005_samecloud, WAD from
            britz_oak_transect_v005_samecloud_wad_registered.
    VoxLAD  the delivered best-scan field. WAD uses the field registered to the
            leaf-on frame; the delivered WAD field sits 0.75 m above it.

Reference value of a tree
    A reference voxel is split between the trees that have VoxPy points in it,
    in proportion to their point counts. A tree's reference surface is the sum
    of its shares. Reference voxels with no VoxPy tree voxel stay unassigned
    and are counted. Two treatments of ill-posed reference voxels are run:
    ``dropped`` (positive values only, what the VoxPy loader keeps, and the
    treatment behind the published 2.19) is the primary one; ``kept`` (every
    finite non-zero value, negatives included) is the sensitivity.

Scoring domain
    Voxels in a column the delivered reference field covers and within its
    height extent. A tree's VoxPy value is its calibrated surface in that
    domain, so a VoxPy voxel the reference left empty counts against agreement.
    Every statistic is also given for the layers below z = 5.25 m, above which
    the reference is unreliable. z is the scanner project frame, not height
    above ground.

Fit inside a fold (calibration trees only)
    1. raw VoxPy profile: mean point density per layer over the voxels the
       calibration trees occupy (at least 3 voxels per layer, as the run);
    2. target profile: mean per layer of the reference shares of those trees;
    3. S(h) = target / raw through ``VerticalProfileCalibrator.
       calculate_vertical_scaling_factors``, the function the run uses;
    4. global scalar: set so that the calibrated surface of the calibration
       trees equals their reference surface.
    S(h) is applied at voxel-centre height with ``boundary_taper``, the
    interpolation of the primary whole-plot run. The run itself evaluates S(h)
    at the mean height of the points in a voxel, which is not stored, and
    fits on the pooled cloud; the full-data table of this script is compared
    with the run's table in the output.

    The global scalar of the paper is fitted to litterfall, which cannot be
    split by tree. In a tree fold the scalar is therefore anchored on the
    reference surface of the calibration trees. The litterfall anchor is
    tested by ``heldout_trap_scalar.py``.

    A held-out tree's own rows are never read by a fit. Its points do enter
    the share that splits a voxel it has in common with a calibration tree,
    which is why the neighbour scheme exists.

Fold schemes
    leave-one-tree-out      every scored tree predicted from all the others
    neighbours held out     the tree and every tree sharing a voxel column
                            with it are held out together; the tree is scored
    K sweep                 K calibration trees drawn at random, the rest
                            predicted; fixed seed, N_DRAWS draws per K
    height-stratified       calibrate on the shorter half, predict the taller

Run from anywhere:
    python manuscript/analysis/heldout_tree_transfer.py

Writes manuscript/computed/heldout_tree_transfer.json, heldout_per_tree_<type>.csv,
heldout_k_curve_<type>.csv, heldout_*.tex and the two figures under
manuscript/figures/heldout/.
"""

import contextlib
import hashlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voxlad_reference_reconciliation import best_scan_density, load_field  # noqa: E402
from voxpy.data_models import VerticalProfile  # noqa: E402
from voxpy.vertical_calibrator import VerticalProfileCalibrator  # noqa: E402

COMPUTED = REPO / "manuscript" / "computed"
FIGURES = REPO / "manuscript" / "figures" / "heldout"
OUTPUT = REPO / "output"
FIELD_DIR = REPO / "input" / "calibration_models" / "voxlad"
VOXEL = 0.25
RELIABILITY_Z = 5.25
MIN_OCCUPIED_PER_LAYER = 3
FIT_BOUNDS = {"lower": 0.1, "upper": 10000.0}
SEED = 20261118
N_DRAWS = 500
K_VALUES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60)
PRIMARY_TREATMENT = "dropped"
PRIMARY_RUN = "britz_oak_whole_plot_v005_boundary_taper"
# (interpolation method, lower bound on an applied factor)
PRIMARY_METHOD = ("boundary_taper", 0.1)
HEIGHT_METHODS = {
    "boundary_taper": ("boundary_taper", 0.1),
    "boundary_clamp": ("boundary_clamp", 0.1),
    "slope_unclamped": ("slope_extrapolation", 0.0),
}
TYPES = {
    "lad": ("britz_oak_transect_v005_samecloud",
            "voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_lad_transect.txt",
            "f9d807881e3cce3b267ec8edf189946dbffd6c645e108db79e0c27e498c96b2d"),
    "pad": ("britz_oak_transect_v005_samecloud",
            "voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_pad_transect.txt",
            "994df47a5c5cf04266bde8069e9af66bc8253c7d184934a42370eb3143ba128c"),
    "wad": ("britz_oak_transect_v005_samecloud_wad_registered",
            "voxlad_tls_britz_oak_leaf_off_wad_g_erecto_transect_registered_to_leaf_on.txt",
            "509189376e560b54b760c146cd322554a42a2dcaddfcaa1b289f65d98d39af68"),
}
# Preliminary values of audit/2026-08-11_reply_to_TK_revised_plan.md, Appendix B. Compared, never assumed.
PRELIMINARY = {"loo_per_tree_error_pct": 22.9, "k_curve_iqr": {"1": 0.41, "3": 0.35, "8": 0.18, "12": 0.11},
               "height_stratified_bias_pct": -31.8}
FIELD_COLUMNS = ["x", "y", "z", "voxel_points", "density_value", "tree_id", "tree_height",
                 "crown_base_height_abs", "crown_base_height_rel"]


@dataclass
class TreeData:
    """Per-tree voxel rows inside the scoring domain, and the reference share of each."""
    tree_ids: np.ndarray        # (T,) scored trees
    tree_height: np.ndarray     # (T,) m
    z_range: np.ndarray         # (T, 2) tree base and top, z of the cloud
    layer_z: np.ndarray         # (L,) layer centres
    row_tree: np.ndarray        # per row: index into tree_ids
    row_voxel: np.ndarray       # per row: index of the voxel
    row_raw: np.ndarray         # per row: point density of the tree in the voxel, unscaled
    row_share: np.ndarray       # per row: the tree's share of the voxel's points
    row_as_run: np.ndarray      # per row: the density the run wrote
    row_column: np.ndarray      # per row: index of the voxel column
    voxel_layer: np.ndarray     # per voxel: index into layer_z
    voxel_ref: np.ndarray       # per voxel: retained reference density, 0 where none
    excluded: dict              # reason -> tree ids
    reference: dict             # bookkeeping of the reference field

    def __post_init__(self):
        shape = (len(self.tree_ids), len(self.layer_z))
        layer = self.voxel_layer[self.row_voxel]
        flat = self.row_tree * shape[1] + layer
        size = shape[0] * shape[1]
        self.raw_sum = np.bincount(flat, self.row_raw, size).reshape(shape)
        self.ref_area = (np.bincount(flat, self.voxel_ref[self.row_voxel] * self.row_share, size).reshape(shape)
                         * VOXEL ** 3)
        self.as_run_area = np.bincount(flat, self.row_as_run, size).reshape(shape) * VOXEL ** 3
        self.trusted = self.layer_z < RELIABILITY_Z

    @property
    def n_trees(self):
        return len(self.tree_ids)


@dataclass
class Fit:
    heights: np.ndarray
    factors: np.ndarray
    global_scalar: float


def grid_index(coordinate):
    """Integer index of a voxel centre on the shared grid."""
    return np.round(np.asarray(coordinate, dtype=float) / VOXEL - 0.5).astype(np.int64)


def build_tree_data(field, ref_centres, ref_density, treatment=PRIMARY_TREATMENT):
    """
    Split a reference field between the trees of a VoxPy field.

    ``field``: one row per voxel per tree (FIELD_COLUMNS). ``ref_centres``: (n, 3)
    voxel centres of the delivered reference field; ``ref_density`` its values.
    Trees without a retained reference voxel are excluded and listed.
    """
    if treatment not in ("dropped", "kept"):
        raise ValueError(f"unknown treatment '{treatment}'")
    ref_density = np.asarray(ref_density, dtype=float)
    finite = np.isfinite(ref_density)
    retained = finite & ((ref_density > 0) if treatment == "dropped" else (ref_density != 0))
    ref_index = grid_index(ref_centres)
    ref_columns = set(map(tuple, ref_index[:, :2]))
    z_low, z_high = ref_index[:, 2].min(), ref_index[:, 2].max()

    index = np.column_stack([grid_index(field[c]) for c in ("x", "y", "z")])
    in_domain = (np.fromiter((tuple(c) in ref_columns for c in index[:, :2]), bool, len(index))
                 & (index[:, 2] >= z_low) & (index[:, 2] <= z_high))
    all_trees = np.unique(field["tree_id"])
    field, index = field[in_domain].reset_index(drop=True), index[in_domain]
    outside = sorted(set(all_trees) - set(field["tree_id"]))

    voxels, row_voxel = np.unique(index, axis=0, return_inverse=True)
    row_voxel = row_voxel.ravel()
    points = field["voxel_points"].to_numpy(dtype=float)
    share = points / np.bincount(row_voxel, points, len(voxels))[row_voxel]

    ref_by_voxel = {tuple(i): d for i, d in zip(ref_index[retained], ref_density[retained])}
    voxel_ref = np.array([ref_by_voxel.get(tuple(v), 0.0) for v in voxels])
    retained_total = float(ref_density[retained].sum())

    tree_of_row = field["tree_id"].to_numpy()
    ref_of_row = voxel_ref[row_voxel] * share
    present = np.unique(tree_of_row)
    has_voxel = np.array([np.any(voxel_ref[row_voxel[tree_of_row == t]] != 0) for t in present])
    total = np.array([ref_of_row[tree_of_row == t].sum() for t in present])
    scored = present[has_voxel & (total > 0)]
    excluded = {
        "outside_reference_domain": [int(t) for t in outside],
        "no_reference_voxels": [int(t) for t in present[~has_voxel]],
        "non_positive_reference": [int(t) for t in present[has_voxel & (total <= 0)]],
    }

    keep = np.isin(tree_of_row, scored)
    kept_rows = field[keep]
    per_tree = kept_rows.groupby("tree_id").first().loc[scored]
    base = (per_tree["crown_base_height_rel"] - per_tree["crown_base_height_abs"]).to_numpy()
    _, row_column = np.unique(index[keep][:, :2], axis=0, return_inverse=True)
    layers = np.arange(z_low, z_high + 1)
    return TreeData(
        tree_ids=scored.astype(int),
        tree_height=per_tree["tree_height"].to_numpy(dtype=float),
        z_range=np.column_stack([base, base + per_tree["tree_height"].to_numpy()]),
        layer_z=(layers + 0.5) * VOXEL,
        row_tree=np.searchsorted(scored, tree_of_row[keep]),
        row_voxel=row_voxel[keep],
        row_raw=points[keep] / VOXEL ** 3 * VOXEL,
        row_share=share[keep],
        row_as_run=kept_rows["density_value"].to_numpy(dtype=float),
        row_column=row_column.ravel(),
        voxel_layer=(voxels[:, 2] - z_low).astype(int),
        voxel_ref=voxel_ref,
        excluded=excluded,
        reference={
            "treatment": treatment,
            "delivered_voxels": int(len(ref_density)),
            "negative_voxels": int((ref_density < 0).sum()),
            "non_finite_voxels": int((~finite).sum()),
            "retained_voxels": int(retained.sum()),
            "retained_surface_m2": retained_total * VOXEL ** 3,
            "assigned_to_trees_share": float(voxel_ref.sum() / retained_total),
            "z_extent_m": [float((z_low + 0.5) * VOXEL), float((z_high + 0.5) * VOXEL)],
        },
    )


def _calibrator(lower):
    return VerticalProfileCalibrator(voxel_size=VOXEL, layer_thickness=VOXEL,
                                     scaling_bounds={"lower": lower, "upper": FIT_BOUNDS["upper"]})


def factor_matrix(data, heights, factors, trees, method=PRIMARY_METHOD, density_type="lad"):
    """S(h) each of ``trees`` gets at each layer centre it occupies; 0 elsewhere."""
    calibrator = _calibrator(method[1])
    calibrator.manual_scaling_factors[density_type] = {
        "factors": dict(zip(heights.tolist(), factors.tolist())), "interpolation_method": method[0],
        "extrapolation_window": 5}
    result = np.zeros((data.n_trees, len(data.layer_z)))
    for tree in trees:
        occupied = np.flatnonzero(data.raw_sum[tree] > 0)
        by_height = calibrator.get_manual_scaling_factors(
            density_type, data.layer_z[occupied], data_z_range=tuple(data.z_range[tree]))
        result[tree, occupied] = [by_height[h] for h in data.layer_z[occupied]]
    return result


def fit_fold(data, calibration, density_type="lad", method=PRIMARY_METHOD):
    """
    S(h) and the global scalar from the calibration trees alone.

    Reads only the rows of ``calibration`` (indices into ``data.tree_ids``).
    Returns None when those trees give no factor table.
    """
    calibration = np.asarray(calibration, dtype=int)
    if len(calibration) == 0:
        return None
    rows = np.isin(data.row_tree, calibration)
    n_voxels, n_layers = len(data.voxel_layer), len(data.layer_z)
    raw = np.bincount(data.row_voxel[rows], data.row_raw[rows], n_voxels)
    ref = data.voxel_ref * np.bincount(data.row_voxel[rows], data.row_share[rows], n_voxels)
    if raw.sum() <= 0 or ref.sum() <= 0:
        return None
    raw = raw * (ref.sum() / raw.sum())     # base scalar, so the factor bounds act on factors near 1

    def layer_mean(values, mask, minimum):
        count = np.bincount(data.voxel_layer[mask], minlength=n_layers)
        total = np.bincount(data.voxel_layer[mask], values[mask], n_layers)
        return np.where(count >= max(1, minimum), total / np.maximum(count, 1), 0.0)

    occupied = raw > 0
    raw_profile = layer_mean(raw, occupied, MIN_OCCUPIED_PER_LAYER)
    target_profile = layer_mean(ref, occupied & (data.voxel_ref != 0), 0)
    with_target = np.flatnonzero(target_profile != 0)
    if len(with_target) == 0:
        return None
    span = slice(with_target[0], with_target[-1] + 1)
    bottoms = data.layer_z - VOXEL / 2
    with contextlib.redirect_stdout(io.StringIO()):
        table = _calibrator(FIT_BOUNDS["lower"]).calculate_vertical_scaling_factors(
            VerticalProfile(bottoms, raw_profile, VOXEL),
            VerticalProfile(bottoms[span], target_profile[span], VOXEL), density_type)
    if len(table) < 2:
        return None
    heights = np.array(sorted(table))
    factors = np.array([table[h] for h in heights], dtype=float)

    applied = factor_matrix(data, heights, factors, calibration, method, density_type)
    calibrated = (data.raw_sum[calibration] * applied[calibration]).sum() * VOXEL ** 3
    if calibrated <= 0:
        return None
    return Fit(heights, factors, float(data.ref_area[calibration].sum() / calibrated))


def predict(data, fit, trees, density_type="lad", method=PRIMARY_METHOD):
    """Calibrated surface (m2) per layer of ``trees``; rows of other trees are 0."""
    applied = factor_matrix(data, fit.heights, fit.factors, trees, method, density_type)
    return data.raw_sum * applied * fit.global_scalar * VOXEL ** 3


# ── fold schemes ───────────────────────────────────────────────────────────

def leave_one_out_folds(n_trees):
    """(calibration, held out) index arrays, one fold per tree."""
    everyone = np.arange(n_trees)
    return [(np.delete(everyone, t), np.array([t])) for t in everyone]


def neighbours(data):
    """For each tree, the other trees sharing at least one voxel column with it."""
    by_column = pd.DataFrame({"column": data.row_column, "tree": data.row_tree}).drop_duplicates()
    pairs = by_column.merge(by_column, on="column")
    touching = pairs[pairs["tree_x"] != pairs["tree_y"]].groupby("tree_x")["tree_y"].unique()
    return [np.sort(touching.get(t, np.array([], dtype=int))) for t in range(data.n_trees)]


def neighbour_folds(data):
    """(calibration, held out, scored tree): the tree and its neighbours are held out together."""
    everyone = np.arange(data.n_trees)
    folds = []
    for tree, near in enumerate(neighbours(data)):
        held_out = np.union1d([tree], near)
        folds.append((np.setdiff1d(everyone, held_out), held_out, tree))
    return folds


def k_draw_folds(n_trees, k, n_draws, seed):
    """``n_draws`` random (calibration, held out) splits with ``k`` calibration trees."""
    if k < 1 or k > n_trees:
        raise ValueError(f"K = {k} calibration trees requested, {n_trees} trees are available")
    rng = np.random.default_rng([seed, k])
    everyone = np.arange(n_trees)
    folds = []
    for _ in range(n_draws):
        calibration = np.sort(rng.choice(n_trees, size=k, replace=False))
        folds.append((calibration, np.setdiff1d(everyone, calibration)))
    return folds


def height_folds(tree_height):
    """(shorter half, taller half) by tree height; the odd tree goes to the taller half."""
    order = np.lexsort((np.arange(len(tree_height)), tree_height))
    half = len(order) // 2
    return np.sort(order[:half]), np.sort(order[half:])


# ── scoring ────────────────────────────────────────────────────────────────

def agreement(predicted, reference):
    """Agreement of per-tree surfaces with the reference; trees without reference surface are left out."""
    predicted, reference = np.asarray(predicted, dtype=float), np.asarray(reference, dtype=float)
    valid = np.isfinite(predicted) & (reference > 0)
    predicted, reference = predicted[valid], reference[valid]
    if len(reference) == 0:
        return {"n_trees": 0}
    error = np.abs(predicted / reference - 1)
    return {
        "n_trees": int(len(reference)),
        "median_abs_error_pct": float(100 * np.median(error)),
        "mean_abs_error_pct": float(100 * error.mean()),
        "surface_weighted_abs_error_pct": float(100 * np.abs(predicted - reference).sum() / reference.sum()),
        "total_bias_pct": float(100 * (predicted.sum() / reference.sum() - 1)),
    }


def both_ranges(data, predicted_layers, trees=None):
    """``agreement`` over the whole reference height extent and below the reliability height."""
    trees = np.arange(data.n_trees) if trees is None else trees
    result = {}
    for name, layers in (("full_height", slice(None)), ("below_5_25_m", data.trusted)):
        occupied = data.layer_z[layers][(data.ref_area[trees][:, layers].sum(axis=0) > 0)]
        result[name] = dict(
            agreement(predicted_layers[trees][:, layers].sum(axis=1), data.ref_area[trees][:, layers].sum(axis=1)),
            z_range_m=[float(occupied.min()), float(occupied.max())] if len(occupied) else None)
    return result


def held_out_predictions(data, folds, density_type):
    """Per-layer surface of the scored tree of each fold; NaN rows where a fold could not be fitted."""
    result = np.full(data.raw_sum.shape, np.nan)
    sizes, failed = [], []
    for fold in folds:
        calibration, held_out = fold[0], fold[1]
        scored = np.array([fold[2]]) if len(fold) == 3 else held_out
        fit = fit_fold(data, calibration, density_type)
        sizes.append(int(len(held_out)))
        if fit is None:
            failed.extend(int(data.tree_ids[t]) for t in scored)
            continue
        result[scored] = predict(data, fit, scored, density_type)[scored]
    return result, sizes, failed


def k_sweep(data, density_type, k_values, n_draws, seed):
    rows = []
    for k in k_values:
        rest_bias, all_bias, rest_error, failed = [], [], [], 0
        for calibration, held_out in k_draw_folds(data.n_trees, k, n_draws, seed):
            fit = fit_fold(data, calibration, density_type)
            if fit is None:
                failed += 1
                continue
            surface = predict(data, fit, np.arange(data.n_trees), density_type).sum(axis=1)
            reference = data.ref_area.sum(axis=1)
            rest_bias.append(surface[held_out].sum() / reference[held_out].sum() - 1)
            all_bias.append(surface.sum() / reference.sum() - 1)
            rest_error.append(np.median(np.abs(surface[held_out] / reference[held_out] - 1)))
        row = {"k": k, "draws": n_draws, "failed_draws": failed}
        for name, values in (("heldout_bias", rest_bias), ("all_trees_bias", all_bias)):
            p05, q25, median, q75, p95 = np.percentile(values, [5, 25, 50, 75, 95]) if values else [np.nan] * 5
            row.update({f"{name}_p05": p05, f"{name}_q25": q25, f"{name}_median": median, f"{name}_q75": q75,
                        f"{name}_p95": p95, f"{name}_iqr": q75 - q25})
        row["heldout_median_abs_tree_error_median"] = float(np.median(rest_error)) if rest_error else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def height_stratified(data, density_type):
    strat_height = data.tree_height
    short, tall = height_folds(strat_height)
    result = {
        "n_short": int(len(short)), "n_tall": int(len(tall)),
        "short_height_m": [float(strat_height[short].min()), float(strat_height[short].max())],
        "tall_height_m": [float(strat_height[tall].min()), float(strat_height[tall].max())],
        "calibrate_short_predict_tall": {},
    }
    for name, method in HEIGHT_METHODS.items():
        fit = fit_fold(data, short, density_type, method)
        if fit is None:
            result["calibrate_short_predict_tall"][name] = {"failed": True}
            continue
        surface = predict(data, fit, tall, density_type, method)
        above = data.layer_z > fit.heights.max()
        within = (data.layer_z >= fit.heights.min()) & ~above
        result["calibrate_short_predict_tall"][name] = dict(
            both_ranges(data, surface, tall),
            table_z_range_m=[float(fit.heights.min()), float(fit.heights.max())],
            table={f"{h:.3f}": float(f) for h, f in zip(fit.heights, fit.factors)},
            total_bias_within_table_pct=float(
                100 * (surface[tall][:, within].sum() / data.ref_area[tall][:, within].sum() - 1)),
            total_bias_above_table_pct=float(
                100 * (surface[tall][:, above].sum() / data.ref_area[tall][:, above].sum() - 1)),
            predicted_surface_share_above_table=float(surface[tall][:, above].sum() / surface[tall].sum()),
            reference_surface_share_above_table=float(
                data.ref_area[tall][:, above].sum() / data.ref_area[tall].sum()))
    fit = fit_fold(data, tall, density_type)
    result["calibrate_tall_predict_short"] = (
        {"failed": True} if fit is None else both_ranges(data, predict(data, fit, short, density_type), short))
    return result


def analyse(data, density_type, k_values=K_VALUES, n_draws=N_DRAWS, seed=SEED):
    """Every fold scheme on one ``TreeData``. Returns (summary, per-tree table, K-curve table)."""
    everyone = np.arange(data.n_trees)
    reference = data.ref_area.sum(axis=1)

    full = fit_fold(data, everyone, density_type)
    in_sample = predict(data, full, everyone, density_type)
    loo, _, loo_failed = held_out_predictions(data, leave_one_out_folds(data.n_trees), density_type)
    near, near_sizes, near_failed = held_out_predictions(data, neighbour_folds(data), density_type)
    usable_k = [k for k in k_values if k < data.n_trees]
    curve = k_sweep(data, density_type, usable_k, n_draws, seed)

    per_tree = pd.DataFrame({
        "tree_id": data.tree_ids,
        "tree_height_m": data.tree_height,
        "reference_surface_m2": reference,
        "reference_surface_below_5_25_m2": data.ref_area[:, data.trusted].sum(axis=1),
        "as_run_surface_m2": data.as_run_area.sum(axis=1),
        "in_sample_surface_m2": in_sample.sum(axis=1),
        "loo_surface_m2": loo.sum(axis=1),
        "loo_surface_below_5_25_m2": loo[:, data.trusted].sum(axis=1),
        "loo_error_pct": 100 * (loo.sum(axis=1) / reference - 1),
        "neighbours_held_out": np.array(near_sizes) - 1,
        "neighbour_fold_surface_m2": near.sum(axis=1),
        "neighbour_fold_error_pct": 100 * (near.sum(axis=1) / reference - 1),
    })
    summary = {
        "reference": data.reference,
        "trees_scored": data.n_trees,
        "trees_excluded": {reason: {"n": len(ids), "tree_ids": ids} for reason, ids in data.excluded.items()},
        "trees_excluded_total": int(sum(len(ids) for ids in data.excluded.values())),
        "reference_surface_scored_trees_m2": float(reference.sum()),
        "full_fit": {"table_z_range_m": [float(full.heights.min()), float(full.heights.max())],
                     "table": {f"{h:.3f}": float(f) for h, f in zip(full.heights, full.factors)},
                     "global_scalar": full.global_scalar},
        "in_sample_as_run": both_ranges(data, data.as_run_area),
        "in_sample_this_fit": both_ranges(data, in_sample),
        "leave_one_tree_out": dict(both_ranges(data, loo), failed_tree_ids=loo_failed),
        "neighbours_held_out": dict(
            both_ranges(data, near), failed_tree_ids=near_failed,
            trees_held_out_per_fold={"min": int(min(near_sizes)), "median": float(np.median(near_sizes)),
                                     "max": int(max(near_sizes))}),
        "k_sweep": {"seed": seed, "draws_per_k": n_draws, "k_values": usable_k,
                    "k_values_refused_as_not_below_tree_count": [k for k in k_values if k >= data.n_trees]},
        "height_stratified": height_stratified(data, density_type),
    }
    return summary, per_tree, curve


# ── inputs ─────────────────────────────────────────────────────────────────

def load_inputs(density_type, treatment=PRIMARY_TREATMENT):
    run, reference_name, expected = TYPES[density_type]
    log = OUTPUT / run / "processing_log.txt"
    if not log.exists() or "Results saved to" not in log.read_text():
        sys.exit(f"ERROR: run has not finished: {OUTPUT / run}")
    reference_path = FIELD_DIR / reference_name
    actual = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    if actual != expected:
        sys.exit(f"ERROR: reference field has sha256 {actual}, expected {expected}: {reference_path}")
    rows = load_field(reference_path)
    field = pd.read_csv(OUTPUT / run / f"all_trees_combined_{density_type}.csv", usecols=FIELD_COLUMNS)
    return build_tree_data(field, rows[:, :3] + VOXEL / 2, best_scan_density(rows), treatment), run


def primary_run_tree_frame(density_type):
    """Height and base of every tree in the primary whole-plot run, where crowns are not clipped."""
    return pd.read_csv(OUTPUT / PRIMARY_RUN / f"all_trees_combined_{density_type}.csv",
                       usecols=["tree_id", "tree_height", "crown_base_height_abs", "crown_base_height_rel"]
                       ).groupby("tree_id").first()


def use_whole_tree_frame(data, frame):
    """
    Give each tree the height and z range of its whole crown.

    The subplot cloud is clipped to the subplot polygon, which cuts some crowns.
    Tree height (the height-stratified split) and the z range ``boundary_taper``
    tapers over are those of the primary whole-plot run, which applies S(h) to
    the whole tree.
    """
    missing = sorted(set(data.tree_ids) - set(frame.index))
    if missing:
        sys.exit(f"ERROR: trees missing from {PRIMARY_RUN}: {missing}")
    frame = frame.loc[data.tree_ids]
    base = (frame["crown_base_height_rel"] - frame["crown_base_height_abs"]).to_numpy(dtype=float)
    data.tree_height = frame["tree_height"].to_numpy(dtype=float)
    data.z_range = np.column_stack([base, base + data.tree_height])
    return data


def run_table_comparison(run, density_type, fit):
    """This script's full-data table against the table the calibration run fitted, bin by bin."""
    path = next((OUTPUT / run / "vertical_calibration").glob(f"*_{density_type}_vertical_scaling_factors.csv"))
    table = pd.read_csv(path)
    # The run labels a bin half a voxel above the voxel centre it was fitted on.
    own = np.interp(table["height_m"] - VOXEL / 2, fit["heights"], fit["shape"], left=np.nan, right=np.nan)
    run_shape = table["scaling_factor"] / table["scaling_factor"].mean()
    ratio = (own / np.nanmean(own)) / run_shape
    return {"run_table": str(path.relative_to(REPO)), "bins_compared": int(np.isfinite(ratio).sum()),
            "shape_ratio_min": float(np.nanmin(ratio)), "shape_ratio_median": float(np.nanmedian(ratio)),
            "shape_ratio_max": float(np.nanmax(ratio)),
            "note": "each table divided by its mean; this script fits on per-tree voxels inside the reference "
                    "columns, the run on the pooled cloud"}


# ── figures ────────────────────────────────────────────────────────────────

INK, MUTED, SERIES = "#1f2933", "#6b7280", "#2563a8"


def _style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=8)
    axis.grid(True, color="#e5e7eb", linewidth=0.6)
    axis.set_axisbelow(True)


def _save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=300, metadata={"Software": None})
    figure.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})


def plot_k_curve(curve, n_trees):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    k = curve["k"]
    axis.fill_between(k, 100 * curve["heldout_bias_p05"], 100 * curve["heldout_bias_p95"], color=SERIES,
                      alpha=0.12, linewidth=0, label="5th to 95th percentile")
    axis.fill_between(k, 100 * curve["heldout_bias_q25"], 100 * curve["heldout_bias_q75"], color=SERIES,
                      alpha=0.30, linewidth=0, label="Interquartile range")
    axis.plot(k, 100 * curve["heldout_bias_median"], color=SERIES, linewidth=2, marker="o", markersize=4,
              label="Median")
    axis.axhline(0, color=INK, linewidth=0.8)
    axis.set_xscale("log")
    axis.set_xticks(list(k))
    axis.set_xticklabels([str(v) for v in k])
    axis.minorticks_off()
    axis.set_xlabel("Calibration trees, K", color=INK, fontsize=9)
    axis.set_ylabel("Leaf area of held-out trees,\ndifference from VoxLAD reference (%)", color=INK, fontsize=9)
    axis.set_title(f"Agreement with the reference by calibration size ({n_trees} subplot trees)", color=INK,
                   fontsize=9, loc="left")
    _style(axis)
    axis.legend(frameon=False, fontsize=8, labelcolor=INK)
    _save(figure, "heldout_k_curve")
    plt.close(figure)


def plot_scatter(per_tree, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = per_tree[np.isfinite(per_tree["loo_surface_m2"]) & (per_tree["loo_surface_m2"] > 0)]
    figure, axis = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    low = 0.5 * min(shown["reference_surface_m2"].min(), shown["loo_surface_m2"].min())
    high = 2 * max(shown["reference_surface_m2"].max(), shown["loo_surface_m2"].max())
    axis.plot([low, high], [low, high], color=INK, linewidth=0.8, label="1:1")
    axis.scatter(shown["reference_surface_m2"], shown["loo_surface_m2"], s=22, color=SERIES, alpha=0.75,
                 edgecolor="white", linewidth=0.6, label="Tree, held out")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal")
    axis.set_xlabel("VoxLAD reference leaf area of the tree (m$^2$)", color=INK, fontsize=9)
    axis.set_ylabel("VoxPy leaf area, tree held out of calibration (m$^2$)", color=INK, fontsize=9)
    stats = summary["leave_one_tree_out"]["full_height"]
    axis.set_title(f"Agreement with the reference, leave-one-tree-out\n"
                   f"n = {stats['n_trees']}, median absolute difference {stats['median_abs_error_pct']:.1f}%",
                   color=INK, fontsize=9, loc="left")
    _style(axis)
    axis.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    _save(figure, "heldout_tree_scatter")
    plt.close(figure)


# ── output ─────────────────────────────────────────────────────────────────

def write_tex(name, value):
    (COMPUTED / f"heldout_{name}.tex").write_text(value)


def write_headline_values(lad, curve):
    loo = lad["leave_one_tree_out"]["full_height"]
    write_tex("n_trees_scored", str(lad["trees_scored"]))
    write_tex("n_trees_excluded", str(lad["trees_excluded_total"]))
    write_tex("loo_median_abs_pct", f"{loo['median_abs_error_pct']:.1f}")
    write_tex("loo_mean_abs_pct", f"{loo['mean_abs_error_pct']:.1f}")
    write_tex("loo_surface_weighted_abs_pct", f"{loo['surface_weighted_abs_error_pct']:.1f}")
    write_tex("loo_below_5_25_median_abs_pct",
              f"{lad['leave_one_tree_out']['below_5_25_m']['median_abs_error_pct']:.1f}")
    write_tex("neighbour_median_abs_pct",
              f"{lad['neighbours_held_out']['full_height']['median_abs_error_pct']:.1f}")
    write_tex("in_sample_median_abs_pct", f"{lad['in_sample_this_fit']['full_height']['median_abs_error_pct']:.1f}")
    for k in (3, 10, 12):
        row = curve[curve["k"] == k]
        if len(row):
            write_tex(f"k{k}_bias_iqr_pct", f"{100 * row['heldout_bias_iqr'].iloc[0]:.1f}")
    tall = lad["height_stratified"]["calibrate_short_predict_tall"]
    for name, result in tall.items():
        if "full_height" in result:
            write_tex(f"short_to_tall_{name}_bias_pct", f"{result['full_height']['total_bias_pct']:+.1f}")


def main():
    COMPUTED.mkdir(parents=True, exist_ok=True)
    result = {
        "meaning": "agreement of VoxPy with the VoxLAD reference on trees held out of calibration; "
                   "the reference is a model, so none of these values is an accuracy",
        "vertical_frame": "z of the source point cloud (scanner project frame), voxel centres; "
                          "not height above ground",
        "reference_reliability_limit_z_m": RELIABILITY_Z,
        "seed": SEED,
        "per_tree_reference_treatment": PRIMARY_TREATMENT,
        "preliminary_august_values": PRELIMINARY,
        "density_types": {},
    }
    for density_type in TYPES:
        data, run = load_inputs(density_type)
        frame = primary_run_tree_frame(density_type)
        summary, per_tree, curve = analyse(use_whole_tree_frame(data, frame), density_type)
        summary["voxpy_run"] = run
        summary["reference_field"] = TYPES[density_type][1]
        full = summary["full_fit"]
        heights = np.array([float(h) for h in full["table"]])
        summary["full_fit"]["against_run_table"] = run_table_comparison(
            run, density_type, {"heights": heights, "shape": np.array(list(full["table"].values()))})

        kept, _ = load_inputs(density_type, "kept")
        use_whole_tree_frame(kept, frame)
        kept_loo, _, kept_failed = held_out_predictions(kept, leave_one_out_folds(kept.n_trees), density_type)
        summary["sensitivity_negative_reference_voxels_kept"] = {
            "reference": kept.reference,
            "trees_scored": kept.n_trees,
            "trees_excluded": {reason: {"n": len(ids), "tree_ids": ids} for reason, ids in kept.excluded.items()},
            "reference_surface_scored_trees_m2": float(kept.ref_area.sum()),
            "leave_one_tree_out": dict(both_ranges(kept, kept_loo), failed_tree_ids=kept_failed),
        }
        result["density_types"][density_type] = summary
        per_tree.to_csv(COMPUTED / f"heldout_per_tree_{density_type}.csv", index=False, float_format="%.6g")
        curve.to_csv(COMPUTED / f"heldout_k_curve_{density_type}.csv", index=False, float_format="%.6g")
        if density_type == "lad":
            write_headline_values(summary, curve)
            plot_k_curve(curve, data.n_trees)
            plot_scatter(per_tree, summary)
        loo = summary["leave_one_tree_out"]["full_height"]
        print(f"{density_type.upper()}: {data.n_trees} trees scored, {summary['trees_excluded_total']} excluded; "
              f"leave-one-tree-out median |difference| {loo['median_abs_error_pct']:.1f}%, "
              f"mean {loo['mean_abs_error_pct']:.1f}%")
    (COMPUTED / "heldout_tree_transfer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
