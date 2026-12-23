"""Tests for data loading and aggregation utilities."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import data_loader as dl
import plot_utils as pu

CFG = pu.load_config(Path(__file__).parent.parent / "config.yaml")
DATA_CFG = CFG["data"]


def test_load_scaling_factors():
    sf = dl.load_scaling_factors(DATA_CFG["scaling_factors_dir"])
    assert "lad" in sf, "LAD scaling factors not loaded"
    assert "wad" in sf, "WAD scaling factors not loaded"
    assert "pad" in sf, "PAD scaling factors not loaded"
    for dtype in ["lad", "wad", "pad"]:
        h, f = sf[dtype]
        assert len(h) > 5, f"{dtype}: too few height points"
        assert len(h) == len(f), f"{dtype}: height/factor length mismatch"
        assert np.all(np.diff(h) > 0), f"{dtype}: heights not sorted"
        assert np.all(f > 0), f"{dtype}: negative scaling factors"


def test_load_reference_profiles():
    ref = dl.load_reference_profiles(DATA_CFG["calibration_config"])
    assert len(ref) > 0, "No reference profiles loaded"
    for dtype in ref:
        h, d = ref[dtype]
        assert len(h) > 0, f"{dtype}: empty reference profile"
        assert len(h) == len(d), f"{dtype}: height/density length mismatch"


def test_load_combined_density_transect():
    df = dl.load_combined_density(DATA_CFG["transect_dir"])
    assert len(df) > 1000, f"Transect too few rows: {len(df)}"
    for col in ["x", "y", "z", "density_type", "density_value", "tree_id"]:
        assert col in df.columns, f"Missing column: {col}"
    assert set(df["density_type"].unique()) == {"LAD", "WAD", "PAD"}


def test_load_combined_density_whole_plot():
    df = dl.load_combined_density(DATA_CFG["whole_plot_dir"])
    assert len(df) > 100000, f"Whole-plot too few rows: {len(df)}"
    assert df["tree_id"].nunique() > 100, "Too few trees in whole-plot"


def test_aggregate_tree_metrics():
    df = dl.load_combined_density(DATA_CFG["whole_plot_dir"])
    trees = dl.aggregate_tree_metrics(df)
    assert len(trees) > 100, f"Too few trees after aggregation: {len(trees)}"
    for col in ["lai", "wai", "pai", "tree_height", "crown_diameter"]:
        assert col in trees.columns, f"Missing metric: {col}"
    assert "crown_volume" in trees.columns, "Derived crown_volume missing"
    assert "leaf_wood_ratio" in trees.columns, "Derived leaf_wood_ratio missing"


def test_build_density_profile():
    df = dl.load_combined_density(DATA_CFG["transect_dir"])
    h, d = dl.build_density_profile(df, "LAD")
    assert len(h) > 5, "Too few profile layers"
    assert len(h) == len(d), "Height/density length mismatch"
    assert np.all(d >= 0), "Negative density values in profile"


def test_build_global_only_profile():
    df = dl.load_combined_density(DATA_CFG["transect_dir"])
    sf = dl.load_scaling_factors(DATA_CFG["scaling_factors_dir"])
    sf_h, sf_v = sf["lad"]
    h, d = dl.build_global_only_profile(df, "LAD", sf_h, sf_v)
    assert len(h) > 5, "Too few global-only profile layers"
    assert np.all(d >= 0), "Negative global-only density"
