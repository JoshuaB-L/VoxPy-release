"""Tests of the geometry-derived S(h) probe (run: python -m pytest manuscript/analysis/test_geometry_sh_probe.py)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geometry_sh_probe as probe  # noqa: E402
import heldout_tree_transfer as heldout  # noqa: E402

HEADER = "#Name,X,Y,Z,Roll,Pitch,Yaw\n"


def write_positions(tmp_path, rows):
    path = tmp_path / "positions.csv"
    path.write_text(HEADER + "".join(row + "\n" for row in rows))
    return path


@pytest.mark.parametrize("row, reason", [
    ("ScanPos002,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000", "identity pose"),
    ("ScanPos002,1.0,2.0,,0.1,0.2,0.3", "not finite"),
    ("ScanPos002,1.0,2.0,abc,0.1,0.2,0.3", "not finite"),
    (None, "no row"),
])
def test_unusable_scan_position_is_excluded_and_listed(tmp_path, row, reason):
    rows = ["ScanPos001,1.0,2.0,-0.5,0.1,0.2,30.0"] + ([row] if row else [])
    used, excluded = probe.load_scan_positions(write_positions(tmp_path, rows), ["ScanPos001", "ScanPos002"])

    assert used["Name"].tolist() == ["ScanPos001"]
    assert [e["name"] for e in excluded] == ["ScanPos002"]
    assert reason in excluded[0]["reason"]


def test_scan_position_given_twice_is_excluded_as_ambiguous(tmp_path):
    rows = ["ScanPos001,1.0,2.0,-0.5,0.1,0.2,30.0", "ScanPos001,4.0,2.0,-0.5,0.1,0.2,30.0",
            "ScanPos002,7.0,2.0,-0.5,0.1,0.2,30.0"]
    used, excluded = probe.load_scan_positions(write_positions(tmp_path, rows), ["ScanPos001", "ScanPos002"])

    assert used["Name"].tolist() == ["ScanPos002"]
    assert {e["name"] for e in excluded} == {"ScanPos001"}
    assert "more than one row" in excluded[0]["reason"]


def test_position_outside_the_voxel_field_frame_is_reported():
    positions = pd.DataFrame({"Name": ["ScanPos001", "ScanPos002"], "X": [1.0, 60.0], "Y": [1.0, 1.0],
                              "Z": [-0.5, -0.5]})
    field = pd.DataFrame({"x": [0.125, 9.875], "y": [0.125, 9.875]})
    bases = pd.DataFrame({"x": [1.0], "y": [2.0], "base_z": [-1.75]})
    reference = np.array([[0.125, 0.125, 0.125], [5.125, 5.125, 0.125]])

    table, outside, summary = probe.frame_check(positions, field, reference, bases)

    assert outside == ["ScanPos002"]
    assert table["height_above_lowest_tree_base_within_5m_m"].iloc[0] == pytest.approx(1.25)
    assert summary["positions_strictly_inside_envelope"] == 1


def test_gate_file_with_uncommitted_changes_is_refused(tmp_path):
    gate = tmp_path / "gate.yaml"
    gate.write_text("gate: {r2_log: {threshold_min: 0.85}}\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org"]
    subprocess.run(git + ["init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(git + ["add", "gate.yaml"], cwd=tmp_path, check=True)
    subprocess.run(git + ["commit", "-q", "-m", "gate"], cwd=tmp_path, check=True)
    assert probe.load_gate(gate)["gate"]["r2_log"]["threshold_min"] == 0.85

    gate.write_text("gate: {r2_log: {threshold_min: 0.5}}\n")

    with pytest.raises(probe.GateError, match="uncommitted"):
        probe.load_gate(gate)


def test_geometric_weight_is_inverse_square_inside_the_field_of_view():
    positions = pd.DataFrame({"Name": ["a"], "X": [0.0], "Y": [0.0], "Z": [0.0], "Roll": [0.0], "Pitch": [0.0],
                              "Yaw": [40.0]})
    voxels = np.array([[2.0, 0.0, 0.0],      # horizontal, 2 m
                       [0.0, 0.0, 3.0],      # straight overhead, outside +65 degrees
                       [3.0, 0.0, -3.0]])    # 45 degrees below, outside -40 degrees

    masked = probe.geometric_weight(positions, voxels, [-40.0, 65.0])
    unmasked = probe.geometric_weight(positions, voxels, None)

    assert masked[0].tolist() == pytest.approx([0.25, 0.0, 0.0])
    assert unmasked[0].tolist() == pytest.approx([0.25, 1 / 9, 1 / 18])


def test_field_of_view_follows_the_tilt_of_the_scanner():
    voxel = np.array([[1.0, 0.0, 3.0]])     # 71.6 degrees above the horizon of a level scanner
    level = pd.DataFrame({"Name": ["a"], "X": [0.0], "Y": [0.0], "Z": [0.0], "Roll": [0.0], "Pitch": [0.0], "Yaw": [0.0]})
    tilted = level.assign(Pitch=-20.0)      # pitched so the +x side of its horizon rises by 20 degrees

    assert probe.geometric_weight(level, voxel, [-40.0, 65.0])[0, 0] == 0.0
    assert probe.geometric_weight(tilted, voxel, [-40.0, 65.0])[0, 0] == pytest.approx(0.1)


def test_path_sum_is_the_path_length_through_a_slab_and_leaves_out_the_target_voxel():
    # 4 x 4 x 12 voxels of 0.25 m; a slab of 2 points per voxel in layers 4 to 7 (z 1.0 to 2.0 m)
    xs, ys, zs = np.meshgrid(np.arange(4), np.arange(4), np.arange(12), indexing="ij")
    centre = lambda i: (i.ravel() + 0.5) * 0.25       # noqa: E731
    field = pd.DataFrame({"x": centre(xs), "y": centre(ys), "z": centre(zs),
                          "voxel_points": np.where((zs.ravel() >= 4) & (zs.ravel() <= 7), 2.0, 0.0)})
    medium = probe.Medium(field)
    scanner = np.array([0.375, 0.375, 0.0])
    above = np.array([[0.375, 0.375, 2.875]])         # straight up, past the slab
    inside = np.array([[0.375, 0.375, 1.875]])        # in the slab's top layer

    through = probe.path_sums(medium, scanner, above, 0.125)
    to_inside = probe.path_sums(medium, scanner, inside, 0.125)

    assert through.sum() == pytest.approx(2.0 * 1.0)                  # 2 points over 1.0 m of slab
    assert through[0, 4:8].tolist() == pytest.approx([0.5] * 4)
    assert to_inside.sum() == pytest.approx(2.0 * 0.75)               # the target voxel's own 0.25 m is left out


def test_r2_log_has_slope_one_and_one_free_offset():
    fitted = np.array([1.0, 2.0, 4.0, 8.0])

    same_shape = probe.r2_log(fitted, 3.7 * fitted)
    half_slope = probe.r2_log(fitted, np.sqrt(fitted))

    assert same_shape[0] == pytest.approx(1.0)
    assert same_shape[1] == pytest.approx(1.0)
    assert same_shape[2] == pytest.approx(-np.log(3.7))
    assert half_slope[0] == pytest.approx(0.75)        # residual is half of the centred ln(fitted)


def test_fixed_point_anchors_the_scalar_on_litterfall_and_attenuation_raises_s_geo():
    weights = np.array([[1.0, 1.0, 0.25, 0.25]])               # one scanner, two voxels in each of two layers
    voxel_layer = np.array([0, 0, 1, 1])
    paths = np.zeros((1, 4, 2), dtype=np.float32)
    paths[0, 2:, 0] = 0.5                                      # the upper voxels are seen through the lower layer
    anchor_points = np.array([100.0, 100.0])

    result = probe.fixed_point(weights, paths, 0.5, voxel_layer, 2, anchor_points, anchor_area_m2=4.0,
                               litterfall_lai=2.0, max_iterations=50, tolerance=1e-6)

    assert result["converged"]
    assert result["pure"].tolist() == pytest.approx([1.0, 4.0])
    assert result["attenuated"][0] == pytest.approx(1.0)
    assert result["attenuated"][1] > 4.0
    lai = result["area_per_return_m2"] * (anchor_points * result["attenuated"]).sum() / 4.0
    assert lai == pytest.approx(2.0)


def small_stand():
    rng = np.random.default_rng(3)
    rows, centres, density = [], [], []
    for tree in range(1, 6):
        for layer in range(4):
            for dx in range(3):
                position = (0.125 + tree, 0.125 + 0.25 * dx, 0.125 + 0.25 * layer)
                rows.append(dict(zip("xyz", position), voxel_points=int(rng.integers(40, 400)), density_value=1.0,
                                 tree_id=tree, tree_height=1.0, crown_base_height_abs=0.5, crown_base_height_rel=0.5))
                centres.append(position)
                density.append(float(rng.uniform(0.2, 2.0)))
    return pd.DataFrame(rows), np.array(centres), np.array(density)


def test_held_out_tree_does_not_set_the_scalar_it_is_predicted_with():
    field, centres, density = small_stand()
    data = heldout.build_tree_data(field, centres, density)
    changed = density.copy()
    changed[centres[:, 0] == 1.125] *= 5.0                     # the reference of tree 1 only
    data_changed = heldout.build_tree_data(field, centres, changed)
    factors = np.array([1.0, 1.5, 2.0, 3.0])

    prediction = probe.leave_one_tree_out(data, data.layer_z, factors)
    prediction_changed = probe.leave_one_tree_out(data_changed, data.layer_z, factors)

    assert np.allclose(prediction[0], prediction_changed[0])           # tree 1 is unmoved by its own reference
    assert not np.allclose(prediction[1], prediction_changed[1])       # the trees it calibrates do move
    full = probe.geometry_fit(data, np.arange(5), data.layer_z, factors)
    surface = heldout.predict(data, full, np.arange(5), method=probe.GEOMETRY_METHOD)
    assert surface.sum() == pytest.approx(data.ref_area.sum())         # scalar: calibrated surface = reference surface
    assert surface[0, 3] / surface[0, 0] == pytest.approx(3.0 * data.raw_sum[0, 3] / data.raw_sum[0, 0])


def test_log_slope_recovers_the_exponent_and_ignores_differences_between_layers():
    rng = np.random.default_rng(5)
    expected = rng.uniform(0.1, 3.0, 400)
    layer = np.repeat([0.125, 0.375], 200)
    points = 50.0 * expected ** 0.3 * np.where(layer > 0.2, 40.0, 1.0)     # the upper layer holds 40 times the leaf

    assert probe.log_slope(points, expected, layer) == pytest.approx(0.3)
    assert probe.log_slope(points[:200], expected[:200]) == pytest.approx(0.3)
    assert probe.log_slope(points, np.where(layer > 0.2, 2.0, 1.0) * expected) != pytest.approx(0.3, abs=0.05)
