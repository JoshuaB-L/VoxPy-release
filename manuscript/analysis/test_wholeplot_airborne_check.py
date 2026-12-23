"""Tests of the whole-plot airborne check (run: python -m pytest manuscript/analysis/test_wholeplot_airborne_check.py)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import wholeplot_airborne_check as check  # noqa: E402

# The project origin in the airborne frame: ETRS89 / UTM 33N and DHHN2016 height of the
# project location recorded in project.rsp (52.877943351 N, 13.834964964 E, 84.613 m ellipsoidal).
ORIGIN_E, ORIGIN_N, ORIGIN_H = 421595.2151, 5859328.5025, 46.7201


def square(low, high):
    return np.array([[low, low], [high, low], [high, high], [low, high]], dtype=float)


def ground_of(vertices):
    return check.GroundArea(polygon_sha256="test", area_m2=float(check.polygon_area(vertices)), rule=check.INSIDE_RULE)


def test_compare_refuses_indices_over_different_ground_areas():
    polygon = ground_of(square(0.0, 2.0))
    occupied_columns = replace(polygon, area_m2=3.5, rule="occupied voxel columns")
    voxpy = check.AreaIndex("VoxPy", 3.09, 10.8, occupied_columns)
    airborne = check.AreaIndex("AMAPVox airborne", 2.5, 10.0, polygon)
    with pytest.raises(check.GroundAreaMismatchError, match="different ground areas"):
        check.compare(airborne, voxpy)
    same = check.compare(airborne, check.AreaIndex("VoxPy", 2.0, 8.0, polygon))
    assert same["ratio"] == pytest.approx(1.25)
    assert same["ground_area_m2"] == pytest.approx(4.0)


def test_project_origin_maps_to_zero():
    xyz = check.airborne_to_project([ORIGIN_E], [ORIGIN_N], [ORIGIN_H])
    assert np.abs(xyz).max() < 2e-3


def test_airborne_index_of_a_voxel_file_over_a_polygon(tmp_path):
    # 4 x 4 x 2 voxels of 1 m with their corner on the project origin; PAD = 1 everywhere it is
    # sampled (T = exp(-0.5)), one voxel of the 2 x 2 columns inside the polygon unsampled.
    lines = ["VOXEL SPACE", "#build-version:test", "#fraction-digits:8",
             f"#max_corner:({ORIGIN_E + 4}, {ORIGIN_N + 4}, {ORIGIN_H + 2})",
             f"#min_corner:({ORIGIN_E}, {ORIGIN_N}, {ORIGIN_H})", "#nrecordmax:0", "#nsubvoxel:1",
             "#res:(1.0, 1.0, 1.0)", "#split:(4, 4, 2)", "i j k nbEchos nbSampling transmittance"]
    for i in range(4):
        for j in range(4):
            for k in range(2):
                unsampled = (i, j, k) == (1, 1, 0)
                lines.append(f"{i} {j} {k} 1 {0 if unsampled else 10} {'NaN' if unsampled else np.exp(-0.5)}")
    path = tmp_path / "space.vox"
    path.write_text("\n".join(lines) + "\n")

    space = check.read_voxel_space(path)
    vertices = square(0.0, 2.0)
    index, profile, detail = check.airborne_area_index(space, check.plant_area_density(space), vertices,
                                                       ground_of(vertices))
    true_per_grid = 1.0 / 0.99966          # UTM grid metres are shorter than true metres here
    assert detail["columns_inside"] == 4
    assert detail["column_area_m2"] == pytest.approx(true_per_grid ** 2, rel=1e-4)
    assert index.value == pytest.approx(7 * true_per_grid ** 2 / 4.0, rel=1e-4)
    assert detail["pai_layer_mean_filled"] == pytest.approx(8 * true_per_grid ** 2 / 4.0, rel=1e-4)
    assert profile["pai_layer"].sum() == pytest.approx(index.value)
    assert profile["z_centre_m"].to_numpy() == pytest.approx([0.5, 1.5], abs=2e-3)


def write_space(path, rows, split=(4, 4, 2)):
    lines = ["VOXEL SPACE", "#build-version:test", "#fraction-digits:8",
             f"#max_corner:({ORIGIN_E + split[0]}, {ORIGIN_N + split[1]}, {ORIGIN_H + split[2]})",
             f"#min_corner:({ORIGIN_E}, {ORIGIN_N}, {ORIGIN_H})", "#nrecordmax:0", "#nsubvoxel:1",
             "#res:(1.0, 1.0, 1.0)", f"#split:({split[0]}, {split[1]}, {split[2]})",
             "i j k nbEchos nbSampling transmittance"]
    path.write_text("\n".join(lines + rows) + "\n")
    return check.read_voxel_space(path)


def test_voxels_left_out_of_a_voxel_file_are_unsampled(tmp_path):
    # AMAPVox with "skip empty voxels" writes only the voxels a pulse crossed.
    space = write_space(tmp_path / "sparse.vox", ["0 0 0 2 10 0.5", "3 3 1 0 4 1"])
    assert space.pulses.sum() == 14 and space.pulses[0, 0, 0] == 10 and space.pulses[1, 1, 1] == 0
    assert space.transmittance[3, 3, 1] == 1.0 and np.isnan(space.transmittance[1, 1, 1])
    with pytest.raises(SystemExit, match="outside"):
        write_space(tmp_path / "wrong.vox", ["4 0 0 0 1 1"])


def test_pad_table_gives_one_field_per_column_and_a_capped_copy_stays_below_the_cap(tmp_path):
    rows = [f"{i} {j} {k} 1 200 0.5" for i in range(4) for j in range(4) for k in range(2)]
    space = write_space(tmp_path / "space.vox", rows)
    table = tmp_path / "pad.csv"
    table.write_text("i,j,k,pad_as_published\n" + "".join(
        f"{i},{j},{k},{'' if (i, j, k) == (0, 0, 0) else 4.0}\n" for i in range(4) for j in range(4) for k in range(2)))
    pad = check.read_pad_table(table, space)["pad_as_published"]
    assert np.isnan(pad[0, 0, 0]) and pad[1, 1, 1] == 4.0
    other_space = write_space(tmp_path / "other.vox", rows[:-1])
    with pytest.raises(SystemExit, match="another space"):
        check.read_pad_table(table, other_space)


def test_a_polygon_the_airborne_space_does_not_cover_is_reported_uncovered(tmp_path):
    rows = [f"{i} {j} {k} 1 200 0.5" for i in range(4) for j in range(4) for k in range(2)]
    space = write_space(tmp_path / "space.vox", rows)
    field = check.pd.DataFrame({"x": [0.5, 1.5, 2.5], "y": [0.5, 1.5, 2.5], "z": [0.125] * 3, "density_value": [1.0] * 3})
    variants = {"pad": np.full(space.split, 1.0)}
    inside, outside = square(0.0, 2.0), square(2.0, 6.0)          # the second reaches 2 m past the space
    covered, _ = check.polygon_report(space, variants, field, inside, ground_of(inside))
    uncovered, _ = check.polygon_report(space, variants, field, outside, ground_of(outside))
    assert covered["covered"] and covered["covered_fraction"] == pytest.approx(1.0, abs=1e-3)
    assert not uncovered["covered"] and uncovered["covered_fraction"] == pytest.approx(0.25, abs=1e-3)
    assert covered["airborne"]["pad"]["comparison"]["ground_area_m2"] == pytest.approx(4.0)
