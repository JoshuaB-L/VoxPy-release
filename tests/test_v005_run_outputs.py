"""
Acceptance checks on the v005 run outputs under ``output/``.

The outputs are generated data (not tracked); a run that has not finished on
this machine is skipped, not passed. Heights are z of the source point cloud
(scanner project frame), not height above ground.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

REPO_ROOT = Path(__file__).parent.parent
VOXEL_SIZE = 0.25
PRIMARY = "britz_oak_whole_plot_v005_boundary_taper"
RUNS = [
    PRIMARY,
    "britz_oak_whole_plot_v005_last_value",
    "britz_oak_whole_plot_v005_slope_unclamped",
    "britz_oak_transect_v005_samecloud",
    "britz_oak_transect_v005_samecloud_wad_registered",
]


def finished_run_dir(run: str) -> Path:
    run_dir = REPO_ROOT / "output" / run
    log = run_dir / "processing_log.txt"
    if not log.exists() or "Results saved to" not in log.read_text():
        pytest.skip(f"{run} has not finished on this machine")
    return run_dir


def implied_vertical_factors(field: pd.DataFrame) -> pd.Series:
    """Per-voxel height factor: density over the globally scaled point density."""
    globally_scaled = field["voxel_points"] / VOXEL_SIZE ** 3 * VOXEL_SIZE * field["scaling_factor"]
    return field["density_value"] / globally_scaled


def layers_repeating_one_factor(field: pd.DataFrame, above_z: float) -> list:
    """Consecutive layers above ``above_z`` whose median height factor is identical."""
    upper = field[field["z"] > above_z]
    medians = implied_vertical_factors(upper).groupby(upper["z"]).median().sort_index()
    same = np.isclose(medians.to_numpy()[1:], medians.to_numpy()[:-1], rtol=1e-9, atol=0.0)
    return [(float(a), float(b)) for a, b in zip(medians.index[:-1][same], medians.index[1:][same])]


def tallest_tree_top(field: pd.DataFrame):
    """(tree_height, z of the top of the tallest tree, z of the top edge of its field)."""
    tallest = field.loc[field["tree_height"].idxmax()]
    base_z = tallest["crown_base_height_rel"] - tallest["crown_base_height_abs"]
    tree_field = field[field["tree_id"] == tallest["tree_id"]]
    return (float(tallest["tree_height"]), float(base_z + tallest["tree_height"]),
            float(tree_field["z"].max() + VOXEL_SIZE / 2))


@pytest.fixture(scope="module")
def primary_lad() -> pd.DataFrame:
    return pd.read_csv(finished_run_dir(PRIMARY) / "all_trees_combined_lad.csv")


def test_primary_field_reaches_top_of_tallest_tree(primary_lad):
    tree_height, tree_top_z, field_top_z = tallest_tree_top(primary_lad)

    assert tree_height == pytest.approx(11.31, abs=0.005)
    assert field_top_z >= tree_top_z


def test_primary_has_no_repeated_factor_above_6_5_m(primary_lad):
    assert layers_repeating_one_factor(primary_lad, above_z=6.5) == []


@pytest.mark.parametrize("run", RUNS)
def test_finished_run_has_manifest_of_its_config(run):
    run_dir = finished_run_dir(run)

    manifest = json.loads((run_dir / "run_manifest.json").read_text())

    config = REPO_ROOT / manifest["config"]["path"]
    assert config.name == f"{run}_config.yaml"
    assert manifest["config"]["sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert len(manifest["code"]["commit"]) == 40
    assert manifest["vertical_calibration"]["reference_fields"]
