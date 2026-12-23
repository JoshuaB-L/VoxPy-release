"""
Area indices written by ``manuscript/analysis/v005_area_indices.py``.

A small synthetic run set: tree 1 is the subplot tree (one column, leaf
densities 4 and 12 m2/m3 below and above z = 5.25 m), tree 2 stands outside it
(one column, 8 m2/m3). Only the primary whole-plot run has finished.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).parent.parent / "manuscript" / "analysis" / "v005_area_indices.py"
spec = importlib.util.spec_from_file_location("v005_area_indices", SCRIPT)
v005 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v005)

VOXELS = [  # x, y, z, density, tree_id
    (0.125, 0.125, 5.125, 4.0, 1),
    (0.125, 0.125, 5.375, 12.0, 1),
    (10.125, 10.125, 1.125, 8.0, 2),
]


def write_run(output_root: Path, run: str, voxels: list) -> None:
    run_dir = output_root / run
    run_dir.mkdir(parents=True)
    pd.DataFrame(voxels, columns=["x", "y", "z", "density_value", "tree_id"]).assign(density_type="LAD").to_csv(
        run_dir / "all_trees_combined_density.csv", index=False)
    (run_dir / "processing_log.txt").write_text(f"Results saved to: output/{run}\n")
    (run_dir / "run_manifest.json").write_text(json.dumps(
        {"config": {"path": f"input/{run}_config.yaml", "sha256": "0" * 64}, "code": {"commit": "0" * 40}}))


@pytest.fixture
def result(tmp_path) -> dict:
    write_run(tmp_path, v005.SUBPLOT_RUN, VOXELS[:2])
    write_run(tmp_path, v005.TREATMENTS["boundary_taper"], VOXELS)
    (tmp_path / v005.TREATMENTS["last_value"]).mkdir()  # started, no "Results saved to" yet
    hull = tmp_path / "hull.txt"
    hull.write_text("0 0\n1 0\n1 1\n0 1\n")
    return v005.collect(output_root=tmp_path, hull_path=hull)


def test_area_index_is_surface_over_occupied_columns(result):
    primary = result["treatments"]["boundary_taper"]

    assert primary["whole_plot"]["lai"]["value"] == pytest.approx(3.0)       # 0.375 m2 over 2 columns
    assert primary["whole_plot"]["lai"]["area_m2"] == pytest.approx(0.125)
    assert primary["subplot_full_crown"]["lai"]["value"] == pytest.approx(4.0)  # tree 1: 0.25 m2 over 1 column
    assert primary["subplot_full_crown"]["trees"] == 1
    assert primary["subplot_polygon_footprint"]["lai"]["value"] == pytest.approx(4.0)
    assert primary["subplot_polygon_ground"]["lai"]["value"] == pytest.approx(0.25)  # 0.25 m2 over the 1 m2 polygon
    assert primary["leaf_share_above_reliability_z"] == pytest.approx(0.5)   # 12 of 24


def test_primary_lai_more_than_five_percent_from_published_is_flagged(result):
    flag = result["primary_flag"]["whole_plot"]

    assert flag["lai_change_pct"] == pytest.approx(100 * (3.0 - 2.42) / 2.42)
    assert flag["exceeds_limit"] is True


def test_every_finished_treatment_gets_the_five_percent_rule(tmp_path):
    write_run(tmp_path, v005.SUBPLOT_RUN, VOXELS[:2])
    for treatment, outside_density in [("boundary_taper", 4.84), ("last_value", 5.2), ("slope_unclamped", 4.5)]:
        write_run(tmp_path, v005.TREATMENTS[treatment], [VOXELS[2][:3] + (outside_density, 2)])
    hull = tmp_path / "hull.txt"
    hull.write_text("0 0\n1 0\n1 1\n0 1\n")

    result = v005.collect(output_root=tmp_path, hull_path=hull)

    lai = {name: t["whole_plot"]["lai"]["value"] for name, t in result["treatments"].items()}
    assert lai == {"boundary_taper": pytest.approx(1.21), "last_value": pytest.approx(1.3),
                   "slope_unclamped": pytest.approx(1.125)}
    assert result["treatments_exceeding_flag_limit"] == ["boundary_taper", "last_value", "slope_unclamped"]
    assert result["treatments"]["last_value"]["lai_flag"]["whole_plot"]["exceeds_limit"] is True


def test_surface_is_split_at_the_table_height_range(tmp_path):
    write_run(tmp_path, v005.SUBPLOT_RUN, VOXELS[:2])
    write_run(tmp_path, v005.TREATMENTS["boundary_taper"], VOXELS)
    hull = tmp_path / "hull.txt"
    hull.write_text("0 0\n1 0\n1 1\n0 1\n")

    result = v005.collect(output_root=tmp_path, hull_path=hull,
                          table_ranges={"lai": (2.0, 5.25), "wai": (0.0, 1.0), "pai": (0.0, 1.0)})

    split = result["treatments"]["boundary_taper"]["surface_by_table_range"]["lai"]
    assert (split["below_m2"], split["within_m2"], split["above_m2"]) == (
        pytest.approx(8.0 * 0.25 ** 3), pytest.approx(4.0 * 0.25 ** 3), pytest.approx(12.0 * 0.25 ** 3))


def test_unfinished_treatments_are_pending_and_give_no_range(result):
    assert result["pending_treatments"] == ["last_value", "slope_unclamped"]
    assert result["treatments"]["last_value"] == {
        "run": "britz_oak_whole_plot_v005_last_value", "status": "pending"}
    assert result["range_across_treatments"] is None
    values = v005.tex_values(result)
    assert values["v005_boundary_taper_lai_wholeplot"] == "3.00"
    assert all(name.startswith("v005_boundary_taper_") for name in values)


def test_range_is_given_once_every_treatment_has_finished(tmp_path):
    write_run(tmp_path, v005.SUBPLOT_RUN, VOXELS[:2])
    for treatment, top_density in [("boundary_taper", 12.0), ("last_value", 20.0), ("slope_unclamped", 4.0)]:
        write_run(tmp_path, v005.TREATMENTS[treatment],
                  [VOXELS[0], (0.125, 0.125, 5.375, top_density, 1), VOXELS[2]])
    hull = tmp_path / "hull.txt"
    hull.write_text("0 0\n1 0\n1 1\n0 1\n")

    result = v005.collect(output_root=tmp_path, hull_path=hull)

    assert result["pending_treatments"] == []
    assert result["range_across_treatments"]["whole_plot"]["lai"] == {
        "min": pytest.approx(2.0), "max": pytest.approx(4.0)}
    values = v005.tex_values(result)
    assert (values["v005_lai_wholeplot_min"], values["v005_lai_wholeplot_max"]) == ("2.00", "4.00")
