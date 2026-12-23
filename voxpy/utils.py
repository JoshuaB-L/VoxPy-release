"""
Utility functions for VoxPy v7.

This module contains helper functions and utilities used throughout
the VoxPy analysis pipeline.
"""

import numpy as np
import warnings
from typing import Tuple, Dict, List, Any
from pathlib import Path
import logging


def setup_logging(log_level: str = "INFO", log_file: str = None) -> logging.Logger:
    """
    Set up logging configuration for VoxPy.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger('voxpy')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def validate_point_cloud_data(points: np.ndarray) -> bool:
    """
    Validate point cloud data format and content.
    
    Args:
        points: Point cloud array
        
    Returns:
        True if valid, False otherwise
    """
    if points is None or len(points) == 0:
        warnings.warn("Empty point cloud data")
        return False
    
    if points.ndim != 2:
        warnings.warn("Point cloud data must be 2D array")
        return False
    
    if points.shape[1] < 4:
        warnings.warn("Point cloud data must have at least 4 columns (x, y, z, classification)")
        return False
    
    # Check for valid coordinates
    if np.any(np.isnan(points[:, :3])) or np.any(np.isinf(points[:, :3])):
        warnings.warn("Point cloud contains invalid coordinates (NaN or Inf)")
        return False
    
    # Check classification values
    unique_classes = np.unique(points[:, 3])
    valid_classes = {0, 1, 2}  # 0: unknown, 1: leaf, 2: wood
    if not set(unique_classes).issubset(valid_classes):
        warnings.warn(f"Point cloud contains invalid classification values: {unique_classes}")
        return False
    
    return True


def calculate_point_statistics(points: np.ndarray) -> Dict[str, Any]:
    """
    Calculate basic statistics for point cloud data.
    
    Args:
        points: Point cloud array
        
    Returns:
        Dictionary of statistics
    """
    stats = {}
    
    if len(points) == 0:
        return stats
    
    # Basic counts
    stats['total_points'] = len(points)
    stats['leaf_points'] = np.sum(points[:, 3] == 1)
    stats['wood_points'] = np.sum(points[:, 3] == 2)
    stats['unknown_points'] = np.sum(points[:, 3] == 0)
    
    # Spatial extents
    stats['x_min'] = np.min(points[:, 0])
    stats['x_max'] = np.max(points[:, 0])
    stats['y_min'] = np.min(points[:, 1])
    stats['y_max'] = np.max(points[:, 1])
    stats['z_min'] = np.min(points[:, 2])
    stats['z_max'] = np.max(points[:, 2])
    
    # Dimensions
    stats['width'] = stats['x_max'] - stats['x_min']
    stats['depth'] = stats['y_max'] - stats['y_min']
    stats['height'] = stats['z_max'] - stats['z_min']
    
    # Point density
    if stats['width'] > 0 and stats['depth'] > 0:
        area = stats['width'] * stats['depth']
        stats['point_density_per_m2'] = stats['total_points'] / area
    else:
        stats['point_density_per_m2'] = 0
    
    return stats


def print_point_statistics(points: np.ndarray, title: str = "Point Cloud Statistics") -> None:
    """
    Print formatted point cloud statistics.
    
    Args:
        points: Point cloud array
        title: Title for the statistics output
    """
    stats = calculate_point_statistics(points)
    
    print(f"\n{title}")
    print("=" * len(title))
    
    if not stats:
        print("No statistics available (empty point cloud)")
        return
    
    print(f"Total points: {stats['total_points']:,}")
    print(f"  Leaf points: {stats['leaf_points']:,} ({stats['leaf_points']/stats['total_points']*100:.1f}%)")
    print(f"  Wood points: {stats['wood_points']:,} ({stats['wood_points']/stats['total_points']*100:.1f}%)")
    print(f"  Unknown points: {stats['unknown_points']:,} ({stats['unknown_points']/stats['total_points']*100:.1f}%)")
    
    print(f"\nSpatial extents:")
    print(f"  X: {stats['x_min']:.2f} to {stats['x_max']:.2f} m (width: {stats['width']:.2f} m)")
    print(f"  Y: {stats['y_min']:.2f} to {stats['y_max']:.2f} m (depth: {stats['depth']:.2f} m)")
    print(f"  Z: {stats['z_min']:.2f} to {stats['z_max']:.2f} m (height: {stats['height']:.2f} m)")
    
    print(f"\nPoint density: {stats['point_density_per_m2']:.1f} points/m²")


def check_memory_requirements(points: np.ndarray, voxel_size: float) -> Dict[str, Any]:
    """
    Estimate memory requirements for processing.
    
    Args:
        points: Point cloud array
        voxel_size: Voxel size in meters
        
    Returns:
        Dictionary with memory estimates
    """
    memory_info = {}
    
    if len(points) == 0:
        return memory_info
    
    # Calculate domain bounds
    x_min, x_max = np.min(points[:, 0]), np.max(points[:, 0])
    y_min, y_max = np.min(points[:, 1]), np.max(points[:, 1])
    z_min, z_max = np.min(points[:, 2]), np.max(points[:, 2])
    
    # Calculate grid dimensions
    nx = int(np.ceil((x_max - x_min) / voxel_size))
    ny = int(np.ceil((y_max - y_min) / voxel_size))
    nz = int(np.ceil((z_max - z_min) / voxel_size))
    
    total_voxels = nx * ny * nz
    
    # Estimate memory usage (rough estimates)
    bytes_per_float64 = 8
    bytes_per_int32 = 4
    
    # For each density grid (LAD, WAD, PAD)
    voxel_centers_memory = total_voxels * 3 * bytes_per_float64  # x, y, z coordinates
    density_values_memory = total_voxels * bytes_per_float64
    point_counts_memory = total_voxels * bytes_per_int32
    
    memory_per_grid = voxel_centers_memory + density_values_memory + point_counts_memory
    total_memory = memory_per_grid * 3  # LAD, WAD, PAD
    
    memory_info['total_voxels'] = total_voxels
    memory_info['grid_dimensions'] = (nx, ny, nz)
    memory_info['memory_per_grid_mb'] = memory_per_grid / (1024 * 1024)
    memory_info['total_memory_mb'] = total_memory / (1024 * 1024)
    memory_info['total_memory_gb'] = total_memory / (1024 * 1024 * 1024)
    
    return memory_info


def print_memory_estimate(points: np.ndarray, voxel_size: float) -> None:
    """
    Print memory usage estimates.
    
    Args:
        points: Point cloud array
        voxel_size: Voxel size in meters
    """
    memory_info = check_memory_requirements(points, voxel_size)
    
    if not memory_info:
        print("Cannot estimate memory requirements (empty point cloud)")
        return
    
    print(f"\nMemory Requirements Estimate")
    print("=" * 30)
    print(f"Voxel size: {voxel_size} m")
    print(f"Grid dimensions: {memory_info['grid_dimensions']} (x × y × z)")
    print(f"Total voxels: {memory_info['total_voxels']:,}")
    print(f"Memory per density grid: {memory_info['memory_per_grid_mb']:.1f} MB")
    print(f"Total memory (all grids): {memory_info['total_memory_mb']:.1f} MB ({memory_info['total_memory_gb']:.2f} GB)")
    
    # Warnings for large memory usage
    if memory_info['total_memory_gb'] > 8:
        print(f"⚠️  WARNING: High memory usage estimated ({memory_info['total_memory_gb']:.1f} GB)")
        print("Consider using a larger voxel size or processing in chunks")
    elif memory_info['total_memory_gb'] > 4:
        print(f"⚠️  CAUTION: Moderate memory usage estimated ({memory_info['total_memory_gb']:.1f} GB)")


def validate_configuration(config: Dict[str, Any]) -> List[str]:
    """
    Validate VoxPy configuration for common issues.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of validation error messages
    """
    errors = []
    
    # Check required sections
    required_sections = ['general', 'io', 'density']
    for section in required_sections:
        if section not in config:
            errors.append(f"Missing required configuration section: {section}")
    
    if errors:  # Don't continue if major sections are missing
        return errors
    
    # Validate general settings
    general = config.get('general', {})
    voxel_size = general.get('voxel_size', 0.25)
    if voxel_size <= 0 or voxel_size > 5.0:
        errors.append(f"Invalid voxel_size: {voxel_size}. Must be between 0 and 5.0 meters")
    
    layer_thickness = general.get('layer_thickness', 0.25)
    if layer_thickness <= 0 or layer_thickness > 5.0:
        errors.append(f"Invalid layer_thickness: {layer_thickness}. Must be between 0 and 5.0 meters")
    
    # Validate I/O settings
    io = config.get('io', {})
    if 'source_path' not in io:
        errors.append("Missing required configuration: io.source_path")
    else:
        source_path = Path(io['source_path'])
        if not source_path.exists():
            errors.append(f"Source path does not exist: {source_path}")
    
    # Validate density settings
    density = config.get('density', {})
    scaling_factors = density.get('scaling_factors', {})
    for density_type in ['lad', 'wad', 'pad']:
        factor = scaling_factors.get(density_type, 0)
        if factor <= 0 or factor > 1:
            errors.append(f"Invalid scaling factor for {density_type}: {factor}. Must be between 0 and 1")
    
    max_values = {
        'max_lad': density.get('max_lad', 100.0),
        'max_wad': density.get('max_wad', 100.0),
        'max_pad': density.get('max_pad', 200.0)
    }
    
    for param, value in max_values.items():
        if value <= 0 or value > 1000:
            errors.append(f"Invalid {param}: {value}. Must be between 0 and 1000")
    
    return errors


def format_processing_time(seconds: float) -> str:
    """
    Format processing time in a human-readable format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f} minutes"
    else:
        hours = seconds / 3600
        return f"{hours:.1f} hours"


def create_progress_bar(current: int, total: int, width: int = 50) -> str:
    """
    Create a simple text progress bar.
    
    Args:
        current: Current progress value
        total: Total progress value
        width: Width of the progress bar in characters
        
    Returns:
        Progress bar string
    """
    if total == 0:
        return "[" + " " * width + "] 0%"
    
    progress = min(current / total, 1.0)
    filled = int(width * progress)
    bar = "█" * filled + "░" * (width - filled)
    percentage = progress * 100
    
    return f"[{bar}] {percentage:.1f}% ({current}/{total})"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value to return if division by zero
        
    Returns:
        Division result or default value
    """
    if denominator == 0 or np.isnan(denominator) or np.isinf(denominator):
        return default
    
    result = numerator / denominator
    
    if np.isnan(result) or np.isinf(result):
        return default
    
    return result


def ensure_directory(path: Path) -> Path:
    """
    Ensure that a directory exists, creating it if necessary.
    
    Args:
        path: Directory path
        
    Returns:
        Path object for the directory
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_list(directory: Path, pattern: str) -> List[Path]:
    """
    Get a list of files matching a pattern in a directory.
    
    Args:
        directory: Directory to search
        pattern: File pattern (e.g., "*.asc", "*Tree*.las")
        
    Returns:
        List of matching file paths
    """
    directory = Path(directory)
    if not directory.exists():
        return []
    
    try:
        return list(directory.glob(pattern))
    except Exception as e:
        warnings.warn(f"Error searching for files with pattern '{pattern}': {str(e)}")
        return []


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted size string
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"


def print_system_info():
    """Print system information relevant to VoxPy processing."""
    import platform
    import psutil
    import multiprocessing
    
    print("\nSystem Information")
    print("=" * 20)
    print(f"Platform: {platform.system()} {platform.release()}")
    print(f"Python version: {platform.python_version()}")
    print(f"CPU cores: {multiprocessing.cpu_count()}")
    
    # Memory information
    memory = psutil.virtual_memory()
    print(f"Total RAM: {format_file_size(memory.total)}")
    print(f"Available RAM: {format_file_size(memory.available)} ({memory.percent:.1f}% used)")
    
    # Disk space
    disk = psutil.disk_usage('.')
    print(f"Disk space: {format_file_size(disk.free)} free of {format_file_size(disk.total)}")


def validate_numpy_version():
    """Check if NumPy version is compatible."""
    import numpy as np
    
    min_version = "1.18.0"
    current_version = np.__version__
    
    if np.__version__ < min_version:
        warnings.warn(f"NumPy version {current_version} is older than recommended minimum {min_version}")


def validate_dependencies():
    """Validate that all required dependencies are available."""
    required_packages = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'scipy': 'scipy',
        'matplotlib': 'matplotlib',
        'yaml': 'PyYAML'
    }
    
    optional_packages = {
        'laspy': 'laspy'
    }
    
    missing_required = []
    missing_optional = []
    
    # Check required packages
    for package, pip_name in required_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing_required.append(pip_name)
    
    # Check optional packages
    for package, pip_name in optional_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing_optional.append(pip_name)
    
    if missing_required:
        raise ImportError(f"Missing required packages: {', '.join(missing_required)}")
    
    if missing_optional:
        print(f"Optional packages not available: {', '.join(missing_optional)}")
        print("Some features may be limited.")
    
    print("All required dependencies are available.")
    validate_numpy_version()