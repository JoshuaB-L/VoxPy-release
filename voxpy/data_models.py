"""
Data models and containers for VoxPy v7.

This module contains all the dataclasses and type definitions used throughout
the VoxPy analysis pipeline, including results containers, metrics structures,
and calibration model definitions.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, List
import numpy.typing as npt


@dataclass
class DBHResult:
    """Container for DBH calculation results."""
    diameter: float
    center: Tuple[float, float]
    points_used: npt.NDArray
    quality_score: float
    height: float
    window_size: float


@dataclass
class TreeMetrics:
    """Container for tree metrics."""
    tree_height: float
    crown_diameter: float
    crown_base_height: float
    crown_base_height_absolute: float
    dbh: float
    total_leaf_area: float
    total_wood_area: float
    total_plant_area: float
    lai: float
    wai: float
    pai: float
    pca_id: int
    tree_id: int


@dataclass
class ScanMetrics:
    """Container for scan metrics."""
    total_leaf_area: float
    total_wood_area: float
    total_plant_area: float
    lai: float
    wai: float
    pai: float
    leaf_projection_area: float
    wood_projection_area: float
    plant_projection_area: float
    processing_time: float
    scan_positions: List[int]
    scaling_factor_lad: float
    scaling_factor_wad: float
    scaling_factor_pad: float
    scaling_mode: str


@dataclass
class DensityGrid:
    """Container for density grid results."""
    voxel_centers: np.ndarray
    density_values: np.ndarray
    voxel_point_counts: np.ndarray
    grid_dims: np.ndarray
    bounds: np.ndarray


@dataclass
class VerticalProfile:
    """Container for vertical density profile."""
    heights: np.ndarray
    density_values: np.ndarray
    layer_thickness: float


@dataclass
class CalibrationModel:
    """Container for calibration model data."""
    name: str
    file_path: str
    data: pd.DataFrame
    vertical_profile: VerticalProfile