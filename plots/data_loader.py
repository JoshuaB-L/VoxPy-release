"""
Data loading and aggregation utilities for VoxPy publication figures.

Handles loading of combined density CSVs, vertical scaling factors,
VoxLAD reference models, and per-tree metric aggregation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


# ── Vertical Scaling Factors ─────────────────────────────────────────

def load_scaling_factors(
    sf_dir: str | Path,
    density_types: List[str] = ("lad", "wad", "pad"),
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load height-indexed vertical scaling factors from CSV files.

    Args:
        sf_dir: Directory containing ``*_{dtype}_vertical_scaling_factors.csv``.
        density_types: Density types to load (lowercase).

    Returns:
        Dictionary mapping density type to (heights, factors) arrays,
        both sorted by height ascending.
    """
    sf_dir = Path(sf_dir)
    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for dtype in density_types:
        path = sf_dir / f"all_trees_scans_{dtype}_vertical_scaling_factors.csv"
        if not path.exists():
            print(f"  Warning: scaling factors not found: {path}")
            continue
        df = pd.read_csv(path)
        idx = np.argsort(df["height_m"].values)
        result[dtype] = (
            df["height_m"].values[idx],
            df["scaling_factor"].values[idx],
        )
    return result


# ── VoxLAD Reference Profiles ────────────────────────────────────────

def load_reference_profiles(
    calibration_config_path: str | Path,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load VoxLAD reference vertical profiles from calibration model files.

    Reads the calibration config YAML to locate VoxLAD file paths, then
    loads and computes per-height-layer mean density.

    Args:
        calibration_config_path: Path to the transect calibration YAML.

    Returns:
        Dictionary mapping density type (lowercase) to
        (layer_centres, mean_density) arrays.
    """
    config_path = Path(calibration_config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Calibration config not found: {config_path}")

    with open(config_path) as fh:
        config = yaml.safe_load(fh)

    cal_models = config.get("vertical_calibration", {}).get("calibration_models", {})
    voxel_size = config.get("general", {}).get("voxel_size", 0.25)
    layer_thickness = config.get("general", {}).get("layer_thickness", 0.25)

    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for model_name, model_cfg in cal_models.items():
        model_type = model_cfg.get("model_type", "")
        file_paths = model_cfg.get("file_paths", {})

        for dtype, fpath in file_paths.items():
            dtype_lower = dtype.lower()
            fp = Path(fpath)
            if not fp.exists():
                print(f"  Warning: reference model file not found: {fp}")
                continue

            if model_type == "voxlad":
                df = _load_voxlad_file(fp, voxel_size)
            else:
                continue

            if df is None or len(df) == 0:
                continue

            # Build vertical profile
            heights, densities = _build_vertical_profile(
                df["z"].values, df["density"].values, layer_thickness
            )
            result[dtype_lower] = (heights, densities)

    return result


def _load_voxlad_file(path: Path, voxel_size: float) -> Optional[pd.DataFrame]:
    """Load a VoxLAD output file and shift coordinates to voxel centres."""
    try:
        df = pd.read_csv(
            path, sep=r"\s+", skiprows=1,
            names=["x", "y", "z",
                   "lad_1", "pct_1", "lad_2", "pct_2",
                   "lad_3", "pct_3", "best_scan"],
        )
        df["density"] = df.apply(
            lambda r: r[f"lad_{int(r.best_scan)}"], axis=1
        )
        # Shift from bottom-corner to voxel centre
        unique_z = np.sort(df["z"].unique())
        if len(unique_z) > 1:
            diffs = np.diff(unique_z)
            vs = np.min(diffs[diffs > 1e-6])
        else:
            vs = voxel_size
        half = vs / 2.0
        df["z"] = df["z"] + half
        df = df[df["density"] > 0]
        return df[["x", "y", "z", "density"]]
    except Exception as exc:
        print(f"  Error loading VoxLAD file {path}: {exc}")
        return None


def _build_vertical_profile(
    z: np.ndarray,
    density: np.ndarray,
    layer_thickness: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean density per height layer.

    Returns:
        (layer_centres, mean_density) arrays.
    """
    z_min = np.floor(z.min() / layer_thickness) * layer_thickness
    z_max = np.ceil(z.max() / layer_thickness) * layer_thickness
    bins = np.arange(z_min, z_max + layer_thickness, layer_thickness)

    centres: List[float] = []
    means: List[float] = []
    for i in range(len(bins) - 1):
        mask = (z >= bins[i]) & (z < bins[i + 1])
        if mask.sum() > 0:
            centres.append(bins[i] + layer_thickness / 2)
            means.append(float(density[mask].mean()))

    return np.array(centres), np.array(means)


# ── Combined Density Data ────────────────────────────────────────────

def load_combined_density(data_dir: str | Path) -> pd.DataFrame:
    """Load the all_trees_combined_density.csv from a VoxPy output dir.

    Args:
        data_dir: VoxPy output directory containing the combined CSV.

    Returns:
        DataFrame with all voxel-level density data.
    """
    path = Path(data_dir) / "all_trees_combined_density.csv"
    if not path.exists():
        raise FileNotFoundError(f"Combined density CSV not found: {path}")
    return pd.read_csv(path)


def aggregate_tree_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate voxel-level data to per-tree metrics.

    Takes the first occurrence of each tree_id (metrics are replicated
    across voxel rows) and returns one row per tree.

    Args:
        df: Combined density DataFrame.

    Returns:
        DataFrame with columns: tree_id, lai, wai, pai, tree_height,
        crown_diameter, crown_base_height_rel, dbh, plus derived metrics.
    """
    cols = [
        "tree_id", "lai", "wai", "pai", "tree_height",
        "crown_diameter", "crown_base_height_abs",
        "crown_base_height_rel", "dbh",
    ]
    available = [c for c in cols if c in df.columns]
    trees = df.groupby("tree_id")[available].first().reset_index(drop=True)

    # Derive crown volume (approximation: half-ellipsoid)
    if "crown_diameter" in trees.columns and "tree_height" in trees.columns:
        crown_radius = trees["crown_diameter"] / 2.0
        # Crown length = tree_height - crown_base_height_abs (use rel as proxy)
        if "crown_base_height_rel" in trees.columns:
            crown_length = trees["tree_height"] + trees["crown_base_height_rel"]
        else:
            crown_length = trees["tree_height"] * 0.7  # fallback
        crown_length = crown_length.clip(lower=0.1)
        trees["crown_volume"] = (2.0 / 3.0) * np.pi * crown_radius**2 * crown_length

    # Leaf:wood ratio
    if "lai" in trees.columns and "wai" in trees.columns:
        trees["leaf_wood_ratio"] = np.where(
            trees["wai"] > 0.01,
            trees["lai"] / trees["wai"],
            np.nan,
        )

    return trees


# ── Vertical Profile Construction ────────────────────────────────────

def build_density_profile(
    df: pd.DataFrame,
    density_type: str,
    layer_thickness: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a mean vertical density profile from voxel-level data.

    Args:
        df: Combined density DataFrame.
        density_type: "LAD", "WAD", or "PAD".
        layer_thickness: Height bin size in metres.

    Returns:
        (layer_centres, mean_density) arrays.
    """
    sub = df[df["density_type"] == density_type]
    if len(sub) == 0:
        return np.array([]), np.array([])
    return _build_vertical_profile(
        sub["z"].values, sub["density_value"].values, layer_thickness
    )


def build_global_only_profile(
    df: pd.DataFrame,
    density_type: str,
    sf_heights: np.ndarray,
    sf_values: np.ndarray,
    layer_thickness: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct a global-only (uncalibrated) vertical density profile.

    Divides out the vertical scaling factors to recover the pre-calibration
    density values.

    Args:
        df: Combined density DataFrame (already calibrated).
        density_type: "LAD", "WAD", or "PAD".
        sf_heights: Scaling factor height array.
        sf_values: Scaling factor value array.
        layer_thickness: Height bin size.

    Returns:
        (layer_centres, mean_density) arrays.
    """
    sub = df[df["density_type"] == density_type].copy()
    if len(sub) == 0:
        return np.array([]), np.array([])

    factors = np.interp(sub["z"].values, sf_heights, sf_values)
    factors = np.maximum(factors, 0.01)  # Prevent division by near-zero
    sub["global_density"] = sub["density_value"].values / factors

    return _build_vertical_profile(
        sub["z"].values, sub["global_density"].values, layer_thickness
    )


# ── Pre-computed Scaling Comparison Profiles ──────────────────────────

def load_scaling_comparison_profiles(
    data_dir: str | Path,
) -> Optional[pd.DataFrame]:
    """Load pre-computed scaling comparison profiles from VoxPy output.

    These profiles are computed by VoxPy's ScalingComparisonEngine during
    processing and represent the authoritative plot-level vertical profiles
    (global-only, calibrated, and reference model).

    Args:
        data_dir: VoxPy output directory containing scaling_comparison/.

    Returns:
        DataFrame with columns: height_m, global_only_{lad,wad,pad},
        calibrated_{lad,wad,pad}, reference_{lad,wad,pad}.
        Returns None if not found.
    """
    sc_dir = Path(data_dir) / "scaling_comparison"
    if not sc_dir.exists():
        return None

    # Try both naming conventions
    for name in [
        "all_trees_scans_scaling_comparison_profiles.csv",
        "whole_plot_scaling_comparison_profiles.csv",
    ]:
        path = sc_dir / name
        if path.exists():
            return pd.read_csv(path)

    return None
