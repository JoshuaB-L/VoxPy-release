#!/usr/bin/env python3
"""Geometry-derived S(h): expected beam sampling from the scan positions, one scalar.

A probe, not a method of the paper. It asks whether the height factor S(h),
which the paper fits to VoxLAD, can instead be computed from where the scanner
stood. Every threshold, bin and model constant is read from
``geometry_sh_gate.yaml``, which was committed before this script existed; the
script refuses to run when that file has uncommitted changes.

Model (an expected-sampling normalisation in the lineage of Pimont and Soma)
    E_v      = sum over scan positions k of F_kv * r_kv^-2 * exp(-G * tau_kv)
    S_geo(z) = 1 / mean of E_v over the leaf voxels of the layer at z
    A_v      = c * n_v * S_geo(z_v) / voxel volume     (attenuating medium)
    tau_kv   = integral of A along the straight path from scanner k to voxel v
    c        = area per return, set so the subplot LAI equals the litterfall LAI
S_geo and the medium depend on each other and are iterated to a fixed point.

Heights are z of the point cloud (scanner project frame), not height above ground.

Run from anywhere:
    python manuscript/analysis/geometry_sh_probe.py

Writes manuscript/computed/geometry_sh_probe.json, geometry_sh_table.csv and
geometry_sh_scan_positions.csv.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import heldout_tree_transfer as heldout  # noqa: E402

GATE_PATH = Path(__file__).resolve().with_name("geometry_sh_gate.yaml")
COMPUTED = REPO / "manuscript" / "computed"
VOXEL = heldout.VOXEL
POSE_FIELDS = ["X", "Y", "Z", "Roll", "Pitch", "Yaw"]
EXPECTED_POSITIONS = [f"ScanPos{i:03d}" for i in range(1, 90)]
ENVELOPE_MARGIN_M = 5.0
BASE_SEARCH_RADIUS_M = 5.0


class GateError(RuntimeError):
    """The gate file is not the committed one, or an input is not the one it names."""


# ── gate file ──────────────────────────────────────────────────────────────

def load_gate(path=GATE_PATH, require_committed=True):
    """The frozen gate. Refused when the file differs from its committed state."""
    path = Path(path)
    if require_committed:
        state = subprocess.run(["git", "status", "--porcelain", "--", path.name], cwd=path.parent,
                               capture_output=True, text=True, check=True).stdout.strip()
        if state:
            raise GateError(f"{path} has uncommitted changes ({state.split()[0]}); the gate is frozen")
    return yaml.safe_load(path.read_text())


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, expected):
    actual = sha256_of(path)
    if actual != expected:
        raise GateError(f"{path} has sha256 {actual}, the gate names {expected}")
    return path


# ── scan positions ─────────────────────────────────────────────────────────

def load_scan_positions(path, expected_names=EXPECTED_POSITIONS):
    """
    The RiSCAN scan-position export, as VoxLAI/voxlai/sim/sop_record.py reads it.

    Returns (used, excluded): ``used`` a frame of positions with a full pose,
    ``excluded`` a list of {name, reason}. A position is excluded when its row
    is missing, when a pose field is not finite, or when all six pose fields
    are exactly zero (RiSCAN's identity pose for an unregistered position).
    """
    frame = pd.read_csv(path)
    frame = frame.rename(columns={frame.columns[0]: frame.columns[0].lstrip("#")})
    missing_columns = {"Name", *POSE_FIELDS} - set(frame.columns)
    if missing_columns:
        raise GateError(f"{path} is missing columns {sorted(missing_columns)}")
    frame["Name"] = frame["Name"].str.strip()
    excluded = [{"name": name, "reason": "no row in the position record"}
                for name in expected_names if name not in set(frame["Name"])]
    duplicated = frame["Name"][frame["Name"].duplicated(keep=False)].unique()
    excluded += [{"name": name, "reason": "more than one row in the position record"} for name in duplicated]
    pose = frame[POSE_FIELDS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    not_finite = ~np.isfinite(pose).all(axis=1)
    identity = (pose == 0).all(axis=1)
    excluded += [{"name": name, "reason": "a pose field is missing or not finite"} for name in frame["Name"][not_finite]]
    excluded += [{"name": name, "reason": "identity pose (all six fields exactly zero), not a place a scanner stood"}
                 for name in frame["Name"][identity]]
    keep = ~(not_finite | identity | frame["Name"].isin(duplicated).to_numpy())
    used = frame[keep].reset_index(drop=True)
    used[POSE_FIELDS] = pose[keep]
    return used, excluded


def rotation(roll, pitch, yaw):
    """R = Rz(yaw) Ry(pitch) Rx(roll), scanner frame to project frame; angles in degrees."""
    r, p, y = np.radians([roll, pitch, yaw])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def frame_check(positions, medium_field, reference_centres, tree_bases):
    """
    Confront the positions with the frame of the VoxPy cloud.

    Returns (per-position table, names outside the envelope, summary).
    """
    x_low, x_high = medium_field["x"].min(), medium_field["x"].max()
    y_low, y_high = medium_field["y"].min(), medium_field["y"].max()
    over = np.maximum.reduce([x_low - positions["X"], positions["X"] - x_high,
                              y_low - positions["Y"], positions["Y"] - y_high])
    table = pd.DataFrame({"name": positions["Name"], "x": positions["X"], "y": positions["Y"], "z": positions["Z"],
                          "outside_voxel_envelope_m": np.maximum(over, 0.0)})
    heights = []
    for x, y, z in positions[["X", "Y", "Z"]].to_numpy():
        near = np.hypot(tree_bases["x"] - x, tree_bases["y"] - y) <= BASE_SEARCH_RADIUS_M
        heights.append(z - tree_bases["base_z"][near].min() if near.any() else np.nan)
    table["height_above_lowest_tree_base_within_5m_m"] = heights
    outside = table["name"][over > ENVELOPE_MARGIN_M].tolist()

    ref_low, ref_high = reference_centres.min(axis=0) - VOXEL / 2, reference_centres.max(axis=0) + VOXEL / 2
    voxlad = positions[positions["Name"].isin(["ScanPos042", "ScanPos043", "ScanPos053"])]
    inside_reference = {
        row.Name: bool(ref_low[0] <= row.X <= ref_high[0] and ref_low[1] <= row.Y <= ref_high[1])
        for row in voxlad.itertuples()}
    finite = table["height_above_lowest_tree_base_within_5m_m"].dropna()
    summary = {
        "voxel_field_envelope_x_m": [float(x_low), float(x_high)],
        "voxel_field_envelope_y_m": [float(y_low), float(y_high)],
        "positions_strictly_inside_envelope": int((over <= 0).sum()),
        "largest_distance_outside_envelope_m": float(max(over.max(), 0.0)),
        "positions_beyond_5m_margin": outside,
        "voxlad_scan_positions_inside_reference_field_xy": inside_reference,
        "reference_field_xy_extent_m": [[float(ref_low[0]), float(ref_high[0])], [float(ref_low[1]), float(ref_high[1])]],
        "scanner_height_above_lowest_tree_base_within_5m_m": {
            "n": int(len(finite)), "min": float(finite.min()), "median": float(finite.median()),
            "max": float(finite.max()), "positions_without_a_tree_within_5m": int(table.shape[0] - len(finite))},
    }
    return table, outside, summary


# ── medium and path sums ───────────────────────────────────────────────────

class Medium:
    """Points per voxel of every tree, on a dense grid of the shared 0.25 m lattice."""

    def __init__(self, field):
        index = np.column_stack([heldout.grid_index(field[c]) for c in ("x", "y", "z")])
        self.origin = index.min(axis=0)
        self.shape = tuple(index.max(axis=0) - self.origin + 1)
        self.points = np.zeros(self.shape, dtype=np.float32)
        np.add.at(self.points, tuple((index - self.origin).T), field["voxel_points"].to_numpy(dtype=np.float32))
        self.layer_z = (np.arange(self.shape[2]) + self.origin[2] + 0.5) * VOXEL

    def layer_of(self, z):
        """Layer index of a height; heights beyond the grid get its lowest or highest layer."""
        return np.clip(heldout.grid_index(z) - self.origin[2], 0, self.shape[2] - 1)


def path_sums(medium, scanner_xyz, voxel_centres, step):
    """
    For one scanner, the points met along the straight path to each voxel, per layer.

    Returns (n_voxels, n_layers): sum over path samples of points * step, with
    the samples that fall in the target voxel itself left out. Multiplying a
    row by (area per return * S per layer / voxel volume) gives plant area
    along that path.
    """
    delta = voxel_centres - scanner_xyz
    distance = np.linalg.norm(delta, axis=1)
    n_steps = int(np.ceil(distance.max() / step))
    t = (np.arange(n_steps, dtype=np.float32) + 0.5) * step
    result = np.zeros((len(voxel_centres), medium.shape[2]), dtype=np.float32)
    target = heldout.grid_index(voxel_centres) - medium.origin
    for start in range(0, len(voxel_centres), 4000):
        rows = slice(start, start + 4000)
        unit = (delta[rows] / distance[rows, None]).astype(np.float32)
        sample = scanner_xyz.astype(np.float32) + unit[:, None, :] * t[None, :, None]
        index = np.floor(sample / VOXEL).astype(np.int64) - medium.origin
        valid = (t[None, :] < distance[rows, None])
        valid &= ((index >= 0) & (index < np.array(medium.shape))).all(axis=2)
        valid &= (index != target[rows][:, None, :]).any(axis=2)
        row, _ = np.nonzero(valid)
        hit = index[valid]
        weight = medium.points[hit[:, 0], hit[:, 1], hit[:, 2]] * step
        flat = row * medium.shape[2] + hit[:, 2]
        result[rows] = np.bincount(flat, weight, len(unit) * medium.shape[2]).reshape(-1, medium.shape[2])
    return result


def geometric_weight(positions, voxel_centres, field_of_view_deg):
    """(n_positions, n_voxels): F_kv * r_kv^-2. ``field_of_view_deg`` None switches the mask off."""
    weights = np.zeros((len(positions), len(voxel_centres)))
    for k, row in enumerate(positions.itertuples()):
        delta = voxel_centres - np.array([row.X, row.Y, row.Z])
        r2 = (delta ** 2).sum(axis=1)
        weights[k] = 1.0 / r2
        if field_of_view_deg is not None:
            in_scanner = delta @ rotation(row.Roll, row.Pitch, row.Yaw)     # R^T applied to each row
            elevation = np.degrees(np.arcsin(in_scanner[:, 2] / np.sqrt(r2)))
            weights[k] *= (elevation >= field_of_view_deg[0]) & (elevation <= field_of_view_deg[1])
    return weights


def layer_table(values, voxel_layer, n_layers):
    """Mean of ``values`` per layer and the voxel count per layer."""
    count = np.bincount(voxel_layer, minlength=n_layers)
    total = np.bincount(voxel_layer, values, n_layers)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan), count


def hold_ends(profile):
    """Fill layers without a value with the nearest layer that has one (ends held)."""
    known = np.flatnonzero(np.isfinite(profile))
    return np.interp(np.arange(len(profile)), known, profile[known])


def s_geo_from(weights, tau, projection_g, voxel_layer, n_layers):
    """S_geo per medium layer from the geometric weights and the path plant area (None: no attenuation)."""
    expected = (weights if tau is None else weights * np.exp(-projection_g * tau)).sum(axis=0)
    mean_expected, count = layer_table(expected, voxel_layer, n_layers)
    with np.errstate(divide="ignore"):
        return np.where(mean_expected > 0, 1.0 / mean_expected, np.nan), count


def area_per_return(s_layers, anchor_points_by_layer, anchor_area_m2, litterfall_lai):
    """c such that the anchor trees' leaf surface over the anchor area equals the litterfall LAI."""
    return litterfall_lai * anchor_area_m2 / float((anchor_points_by_layer * s_layers).sum())


def fixed_point(weights, paths, projection_g, voxel_layer, n_layers, anchor_points_by_layer, anchor_area_m2,
                litterfall_lai, max_iterations, tolerance):
    """
    Iterate S_geo and the attenuating medium to a fixed point.

    ``paths``: (n_positions, n_voxels, n_layers) path sums. Returns a dict with
    the pure-geometry table, the converged table, c and the iteration record.
    """
    pure, count = s_geo_from(weights, None, projection_g, voxel_layer, n_layers)
    current, record, converged = pure, [], False
    for iteration in range(1, max_iterations + 1):
        filled = hold_ends(current)
        c = area_per_return(filled, anchor_points_by_layer, anchor_area_m2, litterfall_lai)
        tau = (paths @ (c * filled / VOXEL ** 3).astype(np.float32)).astype(float)
        new, _ = s_geo_from(weights, tau, projection_g, voxel_layer, n_layers)
        both = np.isfinite(new) & np.isfinite(current)
        change = float(np.max(np.abs(new[both] / current[both] - 1)))
        record.append({"iteration": iteration, "area_per_return_m2": float(c), "max_relative_change": change})
        current = new
        if change < tolerance:
            converged = True
            break
    filled = hold_ends(current)
    return {"pure": pure, "attenuated": current, "count": count, "converged": converged, "iterations": record,
            "area_per_return_m2": float(area_per_return(filled, anchor_points_by_layer, anchor_area_m2,
                                                         litterfall_lai))}


# ── gate line 1 ────────────────────────────────────────────────────────────

def r2_log(fitted, model):
    """
    R2 of ln(fitted) against ln(model) with slope fixed at 1 and one free offset.

    Returns (R2, largest per-bin ratio after the offset, offset).
    """
    y, x = np.log(np.asarray(fitted, dtype=float)), np.log(np.asarray(model, dtype=float))
    offset = float(np.mean(y - x))
    residual = y - x - offset
    r2 = 1.0 - float((residual ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return r2, float(np.exp(np.abs(residual).max())), offset


def trusted_layers(reference_centres, reference_density, gate):
    """Voxel-centre layers the gate's rule gives, from the reference field."""
    positive = np.isfinite(reference_density) & (reference_density > 0)
    z, count = np.unique(np.round(reference_centres[positive, 2], 6), return_counts=True)
    limit = gate["reliability_limit_label_z_m"]
    return z[(count >= gate["min_positive_reference_voxels"]) & (z + VOXEL / 2 <= limit + 1e-9)]


# ── gate line 2: task 3's folds with S_geo in place of the fitted table ────

GEOMETRY_METHOD = ("boundary_clamp", 0.0)   # every scored layer is inside the table, so nothing is extrapolated


def geometry_fit(data, calibration, heights, factors, global_scalar=None):
    """
    A ``heldout.Fit`` whose table is S_geo. Only the global scalar reads the reference.

    The scalar is set as ``heldout.fit_fold`` sets it: the calibration trees'
    calibrated surface equals their reference surface.
    """
    calibration = np.asarray(calibration, dtype=int)
    if global_scalar is None:
        applied = heldout.factor_matrix(data, heights, factors, calibration, GEOMETRY_METHOD)
        calibrated = (data.raw_sum[calibration] * applied[calibration]).sum() * VOXEL ** 3
        global_scalar = float(data.ref_area[calibration].sum() / calibrated)
    return heldout.Fit(heights, factors, global_scalar)


def leave_one_tree_out(data, heights, factors):
    """Per-layer surface of each tree predicted with the scalar of all the other trees."""
    result = np.full(data.raw_sum.shape, np.nan)
    for calibration, held_out in heldout.leave_one_out_folds(data.n_trees):
        fit = geometry_fit(data, calibration, heights, factors)
        result[held_out] = heldout.predict(data, fit, held_out, method=GEOMETRY_METHOD)[held_out]
    return result


def height_stratified(data, heights, factors, split_z):
    """Scalar from the shorter half, predict the taller half, and the reverse."""
    short, tall = heldout.height_folds(data.tree_height)
    surface = heldout.predict(data, geometry_fit(data, short, heights, factors), tall, method=GEOMETRY_METHOD)
    above = data.layer_z > split_z
    result = {
        "n_short": int(len(short)), "n_tall": int(len(tall)),
        "calibrate_short_predict_tall": dict(
            heldout.both_ranges(data, surface, tall),
            split_z_m=float(split_z),
            total_bias_at_or_below_split_pct=float(
                100 * (surface[tall][:, ~above].sum() / data.ref_area[tall][:, ~above].sum() - 1)),
            total_bias_above_split_pct=float(
                100 * (surface[tall][:, above].sum() / data.ref_area[tall][:, above].sum() - 1))),
    }
    reverse = heldout.predict(data, geometry_fit(data, tall, heights, factors), short, method=GEOMETRY_METHOD)
    result["calibrate_tall_predict_short"] = heldout.both_ranges(data, reverse, short)
    return result


def per_tree_results(data, heights, factors, split_z):
    """Leave-one-tree-out, in-sample and height-stratified agreement of one S(h) table."""
    everyone = np.arange(data.n_trees)
    in_sample = heldout.predict(data, geometry_fit(data, everyone, heights, factors), everyone, method=GEOMETRY_METHOD)
    return {"leave_one_tree_out": heldout.both_ranges(data, leave_one_tree_out(data, heights, factors)),
            "in_sample_scalar_from_all_trees": heldout.both_ranges(data, in_sample),
            "height_stratified": height_stratified(data, heights, factors, split_z)}


def log_slope(points, expected, group=None):
    """
    Slope of ln(points per voxel) on ln(expected sampling) over voxels.

    1 means the point count follows the expected sampling; 0 means it does not
    respond to it. With ``group`` both logs are centred within each group.
    """
    use = (points > 0) & (expected > 0)
    y, x = np.log(points[use]), np.log(expected[use])
    if group is not None:
        frame = pd.DataFrame({"y": y, "x": x, "g": group[use]})
        y = (frame["y"] - frame.groupby("g")["y"].transform("mean")).to_numpy()
        x = (frame["x"] - frame.groupby("g")["x"].transform("mean")).to_numpy()
    else:
        y, x = y - y.mean(), x - x.mean()
    return float((x * y).sum() / (x * x).sum())


# ── main ───────────────────────────────────────────────────────────────────

def verdict_line(passed):
    return "PASS" if passed else "FAIL"


def main():
    gate = load_gate()
    model, lines = gate["model"], gate["gate"]
    COMPUTED.mkdir(parents=True, exist_ok=True)

    # inputs
    table_path = checked(REPO / gate["fitted_table"]["path"], gate["fitted_table"]["sha256"])
    fitted = pd.read_csv(table_path)
    fitted_z = np.round(fitted["height_m"].to_numpy() - gate["fitted_table"]["label_minus_centre_m"], 6)
    reference_path = checked(REPO / gate["trusted_bins"]["reference_field"], gate["trusted_bins"]["reference_field_sha256"])
    reference_rows = heldout.load_field(reference_path)
    reference_centres = reference_rows[:, :3] + VOXEL / 2
    trusted_z = trusted_layers(reference_centres, heldout.best_scan_density(reference_rows), gate["trusted_bins"])
    if not np.allclose(trusted_z, gate["trusted_bins"]["voxel_centre_z_m"]):
        raise GateError(f"the trusted-bin rule gives {trusted_z.tolist()}, the gate lists other bins")

    positions_path = checked((REPO / model["scan_positions"]["path"]).resolve(), model["scan_positions"]["sha256"])
    positions, excluded = load_scan_positions(positions_path)

    medium_field = pd.read_csv(REPO / model["attenuating_medium"], usecols=["x", "y", "z", "voxel_points", "tree_id"])
    primary_lad = pd.read_csv(REPO / "output" / heldout.PRIMARY_RUN / "all_trees_combined_lad.csv",
                              usecols=["x", "y", "z", "voxel_points", "tree_id", "crown_base_height_abs",
                                       "crown_base_height_rel"])
    subplot_lad = pd.read_csv(REPO / "output" / "britz_oak_transect_v005_samecloud" / "all_trees_combined_lad.csv",
                              usecols=["x", "y", "z", "voxel_points", "tree_id"])

    bases = primary_lad.assign(base_z=primary_lad["crown_base_height_rel"] - primary_lad["crown_base_height_abs"])
    lowest = bases[bases["z"] == bases.groupby("tree_id")["z"].transform("min")]
    tree_bases = lowest.groupby("tree_id").agg(x=("x", "mean"), y=("y", "mean"), base_z=("base_z", "first"))
    position_table, outside, frame_summary = frame_check(positions, medium_field, reference_centres, tree_bases)
    excluded += [{"name": name, "reason": "more than 5 m outside the XY envelope of the voxel field"} for name in outside]
    keep = ~positions["Name"].isin(outside)
    positions, position_table = positions[keep].reset_index(drop=True), position_table[keep.to_numpy()]
    position_table = pd.concat([position_table.assign(used=True, reason=""),
                                pd.DataFrame([{"name": e["name"], "used": False, "reason": e["reason"]} for e in excluded])])
    position_table.to_csv(COMPUTED / "geometry_sh_scan_positions.csv", index=False, float_format="%.4f")
    print(f"scan positions: {len(positions)} used, {len(excluded)} excluded "
          f"({', '.join(e['name'] for e in excluded) or 'none'})")

    # geometry
    medium = Medium(medium_field)
    by_voxel = subplot_lad.groupby(["x", "y", "z"], as_index=False)["voxel_points"].sum()
    voxels = by_voxel[["x", "y", "z"]].to_numpy(dtype=float)
    voxel_layer = medium.layer_of(voxels[:, 2])
    n_layers = medium.shape[2]
    scanners = positions[["X", "Y", "Z"]].to_numpy(dtype=float)
    paths = np.stack([path_sums(medium, scanner, voxels, model["ray_step_m"]) for scanner in scanners])

    subplot_trees = np.unique(subplot_lad["tree_id"])
    anchor = primary_lad[primary_lad["tree_id"].isin(subplot_trees)]
    anchor_points = np.bincount(medium.layer_of(anchor["z"].to_numpy()), anchor["voxel_points"].to_numpy(dtype=float),
                                n_layers)
    anchor_area = len(anchor[["x", "y"]].drop_duplicates()) * VOXEL ** 2
    litterfall_lai = model["litterfall_anchor"]["lai"]

    fov = model["vertical_field_of_view_deg"]
    frozen_weights = geometric_weight(positions, voxels, fov)

    def solve(projection_g, field_of_view):
        weights = frozen_weights if field_of_view is fov else geometric_weight(positions, voxels, field_of_view)
        return fixed_point(weights, paths, projection_g, voxel_layer, n_layers, anchor_points, anchor_area,
                           litterfall_lai, model["fixed_point"]["max_iterations"],
                           model["fixed_point"]["converged_when_max_relative_change_of_s_geo_below"])

    solution = solve(model["projection_function_G"], fov)

    def at_layers(profile, z):
        return profile[medium.layer_of(np.asarray(z))]

    # gate line 1
    is_trusted = np.isin(fitted_z, np.round(trusted_z, 6))
    fitted_factor = fitted["scaling_factor"].to_numpy()

    def shape_agreement(profile, bins):
        return r2_log(fitted_factor[bins], at_layers(profile, fitted_z[bins]))

    r2, worst, offset = shape_agreement(solution["attenuated"], is_trusted)
    r2_pure, worst_pure, _ = shape_agreement(solution["pure"], is_trusted)
    r2_untrusted, worst_untrusted, _ = shape_agreement(solution["attenuated"], ~is_trusted & (fitted_z > trusted_z.max()))
    sensitivity = {}
    for name, (g, view) in {"G_0.4": (0.4, fov), "G_0.6": (0.6, fov),
                            "field_of_view_mask_off": (model["projection_function_G"], None)}.items():
        variant = solve(g, view)
        sensitivity[name] = {"r2_log_trusted": shape_agreement(variant["attenuated"], is_trusted)[0],
                             "converged": variant["converged"]}

    # the table, normalised so the trusted bins match the fitted table's level
    scale = np.exp(offset)
    table = pd.DataFrame({
        "voxel_centre_z_m": medium.layer_z,
        "leaf_voxels": solution["count"],
        "s_geo_pure_geometry": solution["pure"] * np.exp(shape_agreement(solution["pure"], is_trusted)[2]),
        "s_geo": solution["attenuated"] * scale,
        "mean_transmission": solution["pure"] / solution["attenuated"],
    })
    table["fitted_table"] = table["voxel_centre_z_m"].round(6).map(dict(zip(fitted_z, fitted_factor)))
    table["trusted_bin"] = np.isin(table["voxel_centre_z_m"].round(6), np.round(trusted_z, 6))
    table["s_geo_over_fitted"] = table["s_geo"] / table["fitted_table"]
    table = table[table["leaf_voxels"] > 0]
    table.to_csv(COMPUTED / "geometry_sh_table.csv", index=False, float_format="%.6g")

    # gate line 2
    data, _ = heldout.load_inputs("lad")
    heldout.use_whole_tree_frame(data, heldout.primary_run_tree_frame("lad"))
    heights = data.layer_z
    factors = at_layers(hold_ends(solution["attenuated"]) * scale, heights)
    everyone = np.arange(data.n_trees)
    applied = heldout.factor_matrix(data, heights, factors, everyone, GEOMETRY_METHOD)
    occupied = data.raw_sum > 0
    if not np.allclose(applied[occupied], np.broadcast_to(factors, applied.shape)[occupied], rtol=1e-9):
        raise GateError("the factor a tree layer received is not the S_geo value of that layer")
    task3 = json.loads((COMPUTED / "heldout_tree_transfer.json").read_text())["density_types"]["lad"]
    short_table_top = task3["height_stratified"]["calibrate_short_predict_tall"]["boundary_taper"]["table_z_range_m"][1]
    per_tree = per_tree_results(data, heights, factors, short_table_top)
    loo_stats, stratified = per_tree["leave_one_tree_out"], per_tree["height_stratified"]
    # litterfall-anchored: leaf area of a voxel = c * points * S_geo; heldout.predict multiplies raw_sum
    # (points / voxel^2) by the factor, the scalar and voxel^3
    litterfall_scalar = solution["area_per_return_m2"] / (scale * VOXEL)
    litterfall = heldout.predict(data, geometry_fit(data, everyone, heights, factors, litterfall_scalar), everyone,
                                 method=GEOMETRY_METHOD)

    # exploratory, added after the first result (commit 76685b2); none of it can change the verdict
    pure_scale = np.exp(shape_agreement(solution["pure"], is_trusted)[2])
    pure_factors = at_layers(hold_ends(solution["pure"]) * pure_scale, heights)
    pure_per_tree = per_tree_results(data, heights, pure_factors, short_table_top)
    g_scan = {f"{g:g}": shape_agreement(solve(g, fov)["attenuated"], is_trusted)[0] for g in (0.02, 0.05, 0.1, 0.2, 0.3)}
    voxel_points = by_voxel["voxel_points"].to_numpy(dtype=float)
    in_trusted = np.isin(np.round(voxels[:, 2], 6), np.round(trusted_z, 6))
    filled = hold_ends(solution["attenuated"])
    path_area = (paths @ (solution["area_per_return_m2"] * filled / VOXEL ** 3).astype(np.float32)).astype(float)
    attenuated_weights = frozen_weights * np.exp(-model["projection_function_G"] * path_area)
    expected_pure, expected_attenuated = frozen_weights.sum(axis=0), attenuated_weights.sum(axis=0)
    strongest = np.argmax(attenuated_weights, axis=0)
    medium_surface = solution["area_per_return_m2"] * float((medium.points.sum(axis=(0, 1)) * filled).sum())
    medium_columns = int((medium.points.sum(axis=2) > 0).sum())
    exploratory = {
        "note": "added after the first result; labelled exploratory under the gate's rules and unable to change the verdict",
        "pure_geometry_per_tree": pure_per_tree,
        "r2_log_trusted_by_projection_G": g_scan,
        "response_of_point_count_to_expected_sampling": {
            "meaning": "slope of ln(points per leaf voxel) on ln(expected sampling) over the leaf voxels of the "
                       "trusted layers; 1 = proportional, 0 = no response",
            "voxels": int(in_trusted.sum()),
            "pure_geometry_all_voxels": log_slope(voxel_points[in_trusted], expected_pure[in_trusted]),
            "pure_geometry_within_layer": log_slope(voxel_points[in_trusted], expected_pure[in_trusted],
                                                    voxels[in_trusted, 2]),
            "with_attenuation_all_voxels": log_slope(voxel_points[in_trusted], expected_attenuated[in_trusted]),
            "with_attenuation_within_layer": log_slope(voxel_points[in_trusted], expected_attenuated[in_trusted],
                                                       voxels[in_trusted, 2]),
        },
        "medium_at_convergence": {
            "whole_plot_plant_area_index_of_medium": medium_surface / (medium_columns * VOXEL ** 2),
            "occupied_columns_area_m2": medium_columns * VOXEL ** 2,
            "median_plant_area_on_path_from_strongest_position_m2_per_m2": float(np.median(
                path_area[strongest, np.arange(len(voxels))])),
        },
    }

    # gate line 3: by construction
    subplot_lai = solution["area_per_return_m2"] * float(
        (anchor_points * hold_ends(solution["attenuated"])).sum()) / anchor_area

    loo_median = loo_stats["full_height"]["median_abs_error_pct"]
    line1 = r2 >= lines["r2_log"]["threshold_min"]
    line2 = loo_median <= lines["heldout_per_tree"]["threshold_max_median_abs_pct"]
    line3 = abs(subplot_lai / lines["litterfall"]["litterfall_lai"] - 1) * 100 <= lines["litterfall"]["tolerance_pct"]
    all_positions_used = len(excluded) == 0
    result = {
        "meaning": "probe of a geometry-derived S(h) against a gate frozen beforehand; an expected-sampling "
                   "normalisation in the lineage of Pimont and Soma, not new physics",
        "vertical_frame": "z of the source point cloud (scanner project frame), voxel centres; not height above ground",
        "gate_file": {"path": str(GATE_PATH.relative_to(REPO)), "sha256": sha256_of(GATE_PATH)},
        "scan_positions": {"rows_expected": len(EXPECTED_POSITIONS), "used": int(len(positions)),
                           "excluded": excluded, "frame_check": frame_summary},
        "model": {"leaf_voxels": int(len(voxels)), "medium_voxels": int((medium.points > 0).sum()),
                  "converged": solution["converged"], "iterations": solution["iterations"],
                  "area_per_return_m2": solution["area_per_return_m2"],
                  "anchor_trees": int(len(subplot_trees)), "anchor_area_m2": float(anchor_area)},
        "gate": {
            "r2_log": {"threshold_min": lines["r2_log"]["threshold_min"], "measured": r2, "result": verdict_line(line1),
                       "trusted_bins": int(is_trusted.sum()), "largest_per_bin_ratio": worst,
                       "ln_offset_fitted_minus_model": offset},
            "heldout_per_tree": {"threshold_max_median_abs_pct": lines["heldout_per_tree"]["threshold_max_median_abs_pct"],
                                 "measured_median_abs_pct": loo_median, "result": verdict_line(line2),
                                 "leave_one_tree_out": loo_stats},
            "litterfall": {"tolerance_pct": lines["litterfall"]["tolerance_pct"], "litterfall_lai": litterfall_lai,
                           "measured_subplot_lai": subplot_lai,
                           "result": "PASS BY CONSTRUCTION" if line3 else "FAIL",
                           "note": "pooled value only; the scalar is anchored on the same value, so the line "
                                   "cannot fail. Leave-one-trap-out was not run: per-trap leaf mass is not on disk."},
        },
        "verdict": "GO" if (line1 and line2 and line3) else "NO-GO",
        "verdict_condition": "a GO is conditional on the leave-one-trap-out test" if (line1 and line2 and line3) else "",
        "reported_not_gating": {
            "pure_geometry": {"r2_log_trusted": r2_pure, "largest_per_bin_ratio": worst_pure},
            "above_reliability_limit_untrusted": {"bins": int((~is_trusted & (fitted_z > trusted_z.max())).sum()),
                                                  "r2_log": r2_untrusted, "largest_per_bin_ratio": worst_untrusted},
            "sensitivity": sensitivity,
            "in_sample_scalar_from_all_trees": per_tree["in_sample_scalar_from_all_trees"],
            "litterfall_anchored_scalar_per_tree": heldout.both_ranges(data, litterfall),
            "height_stratified": stratified,
            "fitted_table_for_comparison": {
                "leave_one_tree_out_median_abs_pct": task3["leave_one_tree_out"]["full_height"]["median_abs_error_pct"],
                "short_to_tall_total_bias_pct":
                    task3["height_stratified"]["calibrate_short_predict_tall"]["boundary_taper"]["full_height"]["total_bias_pct"],
                "short_table_top_z_m": short_table_top},
        },
        "exploratory_after_first_result": exploratory,
        "all_expected_positions_used": all_positions_used,
    }
    (COMPUTED / "geometry_sh_probe.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"model: {len(voxels)} leaf voxels, converged {solution['converged']} after {len(solution['iterations'])} "
          f"iterations, area per return {solution['area_per_return_m2']:.3e} m2")
    print(f"line 1  R2(log) on {int(is_trusted.sum())} trusted bins: {r2:.3f} (pure geometry {r2_pure:.3f}); "
          f"threshold >= {lines['r2_log']['threshold_min']}: {verdict_line(line1)}")
    print(f"line 2  leave-one-tree-out median |difference|: {loo_median:.1f}%; threshold <= "
          f"{lines['heldout_per_tree']['threshold_max_median_abs_pct']:.1f}%: {verdict_line(line2)}")
    print(f"line 3  subplot LAI {subplot_lai:.3f} against litterfall {litterfall_lai}: {result['gate']['litterfall']['result']}")
    print(f"height-stratified, short to tall: {stratified['calibrate_short_predict_tall']['full_height']['total_bias_pct']:+.1f}% "
          f"(fitted table {result['reported_not_gating']['fitted_table_for_comparison']['short_to_tall_total_bias_pct']:+.1f}%)")
    pure_tall = pure_per_tree["height_stratified"]["calibrate_short_predict_tall"]["full_height"]["total_bias_pct"]
    print(f"exploratory, pure geometry: leave-one-tree-out "
          f"{pure_per_tree['leave_one_tree_out']['full_height']['median_abs_error_pct']:.1f}%, short to tall {pure_tall:+.1f}%")
    print(f"VERDICT: {result['verdict']}")


if __name__ == "__main__":
    main()
