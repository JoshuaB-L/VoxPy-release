"""
VoxPy v7 - Tree and Scan Analysis Tool with Vertical Profile Calibration

A comprehensive tool for analyzing tree point cloud data and calculating 
leaf area density (LAD), wood area density (WAD), and plant area density (PAD).

Features:
- Tree-level and scan-level analysis
- Vertical profile calibration
- Hemispherical photo integration
- DBH calculation with robust circle fitting
- Multiple file format support (ASC, LAS)
- Flexible column structure configuration

Authors: VoxPy Development Team
Version: 7.0
"""

__version__ = "7.0"
__author__ = "VoxPy Development Team"

# Import order is important to avoid circular imports
from .data_models import (
    DBHResult,
    TreeMetrics,
    ScanMetrics,
    DensityGrid,
    VerticalProfile,
    CalibrationModel
)
from .config import VoxPyConfig
from .dbh_calculator import DBHCalculator
from .vertical_calibrator import VerticalProfileCalibrator
from .scaling_comparison import ScalingComparisonEngine
from .analyzer import VoxPyAnalyzer

__all__ = [
    'VoxPyAnalyzer',
    'VoxPyConfig',
    'DBHResult',
    'TreeMetrics', 
    'ScanMetrics',
    'DensityGrid',
    'VerticalProfile',
    'CalibrationModel',
    'DBHCalculator',
    'VerticalProfileCalibrator',
    'ScalingComparisonEngine'
]