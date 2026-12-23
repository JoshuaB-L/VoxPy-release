"""
Main analyzer module for VoxPy v7.

This module contains the VoxPyAnalyzer class, which is the core analysis engine
for processing tree and scan point cloud data with vertical profile calibration.

Vertical Calibration Features:
- Scaling factor bounds: Configured via config['vertical_calibration']['scaling_factor_bounds']
  Default bounds are lower=0.1, upper=20.0 (set in config.py)
- Interpolation: Uses linear interpolation (np.interp) between calibration heights
  for smooth density profiles without step-function artifacts
- Extrapolation: Heights outside calibration range are clamped to boundary values
"""

import numpy as np
import pandas as pd
import warnings
import time
import multiprocessing
import concurrent.futures
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict, Any, Set
from datetime import datetime

# Import analysis modules
from .data_models import (
    TreeMetrics, ScanMetrics, DensityGrid, VerticalProfile
)
from .dbh_calculator import DBHCalculator
from .vertical_calibrator import VerticalProfileCalibrator
from .scaling_comparison import ScalingComparisonEngine
from .config import VoxPyConfig

# Add import for laspy library with conditional import
try:
    import laspy
except ImportError:
    laspy = None

# Try to import hemiphoto module
try:
    import hemiphoto_from_pointcloud_002
except ImportError:
    hemiphoto_from_pointcloud_002 = None

# Set up warning format
warnings.formatwarning = lambda msg, *args, **kwargs: f"Warning: {msg}\n"


class VoxPyAnalyzer:
    """Main analyzer class for VoxPy v7 with vertical profile calibration."""
    
    def __init__(self, config: VoxPyConfig):
        """
        Initialize analyzer with the provided configuration.
        
        Args:
            config: VoxPyConfig object containing validated configuration
        """
        self.config = config.get_config()
        self.mode = self.config['general']['mode']
        self.voxel_size = self.config['general']['voxel_size']
        self.layer_thickness = self.config['general']['layer_thickness']
        self.enable_plotting = self.config['general']['enable_plotting']
        self.grid_origin_mode = self.config['general'].get('grid_origin_mode', 'data')

        # Tree output mode: individual (default), combined, or both
        self.tree_output_mode = self.config['io'].get('tree_output_mode', 'individual')
        self._shared_grid_bounds = None  # Set during multi-tree processing
        self._current_tree_z_range = None  # Set per-tree for stretch extrapolation

        # IO configuration
        self.file_format = self.config['io'].get('file_format', 'auto')
        self.point_class_override = self.config['io'].get('point_class_override', {})
        
        # Density parameters
        density_config = self.config['density']
        self.scaling_mode = density_config['scaling_mode']
        self.scaling_factors = density_config['scaling_factors']
        self.target_values = density_config['target_values']
        self.max_lad = density_config['max_lad']
        self.max_wad = density_config['max_wad']
        self.max_pad = density_config['max_pad']

        # FIX(fn-1.1): Configurable minimum voxel point threshold.
        # Voxels with fewer points than this threshold are excluded from density
        # calculations, preventing sparse voxels (e.g., above canopy) from creating
        # unreliable density estimates and extreme vertical scaling factors.
        self.min_voxel_points = density_config.get('min_voxel_points', 3)
        
        # Vertical calibration configuration
        cal_config = self.config['vertical_calibration']
        self.z_scale_factor_mode = cal_config['z_scale_factor']
        self.use_vertical_calibration = self.z_scale_factor_mode != 'original'
        self.is_manual_vertical_mode = self.z_scale_factor_mode in ['profile_calibration_with_target_manual', 'profile_calibration_only_manual']

        # Calibration mode: multiplicative (default), additive, or hybrid
        # - multiplicative: calibrated = raw * scale_factor
        # - additive: calibrated = raw + offset
        # - hybrid: calibrated = raw * scale_factor + offset
        self.calibration_mode = cal_config.get('calibration_mode', 'multiplicative')

        # Storage for offset factors (used in additive/hybrid modes)
        self.vertical_offset_factors = {}

        # Diagnostic option for outputting raw (uncalibrated) profiles
        self.output_raw_profile = cal_config.get('output_raw_profile', False)

        # Initialize vertical profile calibrator
        if self.use_vertical_calibration:
            # Get scaling bounds from configuration (defaults set in config.py: lower=0.1, upper=20.0)
            # Note: Removed hardcoded 10.0 fallback - config.py now ensures defaults exist
            scaling_bounds = cal_config.get('scaling_factor_bounds', {'lower': 0.1, 'upper': 20.0})
            
            self.calibrator = VerticalProfileCalibrator(
                voxel_size=self.voxel_size,
                layer_thickness=self.layer_thickness,
                scaling_bounds=scaling_bounds  # NEW: Pass scaling bounds to calibrator
            )
            
            if self.is_manual_vertical_mode:
                # Load manual scaling factors
                manual_config = cal_config.get('manual_z_scale_factors', {})
                if manual_config:
                    success = self.calibrator.load_manual_scaling_factors(manual_config)
                    if not success:
                        print("Warning: Failed to load manual scaling factors. Falling back to original scaling mode.")
                        self.use_vertical_calibration = False
                        self.z_scale_factor_mode = 'original'
                    else:
                        print("Successfully loaded manual scaling factors for vertical profile calibration")
                        self.calibrator.print_calibration_summary()
                else:
                    print("Warning: No manual scaling factors configuration found. Falling back to original scaling mode.")
                    self.use_vertical_calibration = False
                    self.z_scale_factor_mode = 'original'
            else:
                # Load calibration models
                calibration_models = cal_config.get('calibration_models', {})
                loaded_models = 0
                
                for model_name, model_config in calibration_models.items():
                    model_type = model_config['model_type']
                    
                    if self.calibrator.load_calibration_model(model_name, model_config, model_type):
                        loaded_models += 1
                
                if loaded_models == 0:
                    print("Warning: No calibration models loaded successfully. Falling back to original scaling mode.")
                    self.use_vertical_calibration = False
                    self.z_scale_factor_mode = 'original'
                else:
                    print(f"Successfully loaded {loaded_models} calibration models for vertical profile calibration")
                    self.calibrator.print_calibration_summary()
        else:
            self.calibrator = None
        
        # Tree metrics mode parameters
        if self.mode in ['all_trees', 'selected_trees', 'all_trees_scans', 'selected_trees_scans']:
            self.tree_metrics_mode = self.config['trees'].get('tree_metrics_mode', 'all_tree_metrics')
            self.selected_metrics = self.config['trees'].get('selected_metrics', [])
        else:
            self.tree_metrics_mode = 'no_tree_metrics'
            self.selected_metrics = []
        
        # Determine if we're in manual mode
        self.is_manual_mode = self.scaling_mode.startswith('manual')
        
        # Determine if we're using hemiphoto mode
        self.is_hemiphoto_mode = self.scaling_mode == 'hemiphoto'
        
        # Initialize hemiphoto generator if needed
        if self.is_hemiphoto_mode and 'hemiphoto' in self.config and self.config['hemiphoto'].get('enabled', True):
            if hemiphoto_from_pointcloud_002 is not None:
                self.hemiphoto_generator = hemiphoto_from_pointcloud_002.HemiphotoGenerator(
                    self.config, 
                    voxel_size=self.voxel_size,
                    default_scaling_factor=0.0005819,
                    missing_type_default=0.000099
                )
            else:
                print("Warning: Hemiphoto module not available. Using default scaling factors.")
                self.hemiphoto_generator = None
        else:
            self.hemiphoto_generator = None
        
        # Default values for scaling factors
        self.default_scaling_factor = 0.0005819  # Global default
        self.missing_type_default = 0.000099  # Default for missing types
        
        # Initialize file I/O handler (import locally to avoid circular imports)
        from .file_io import FileIOHandler
        self.file_handler = FileIOHandler(self.config)
        
        # Initialize results storage
        self.results = {}
        self.individual_scaling_factors = {}
        self.vertical_scaling_factors = {}  # Store height-specific scaling factors
        self.implied_targets = {}  # NEW: Store implied target values for consistency

        # Initialize scaling comparison engine
        self.scaling_comparison = ScalingComparisonEngine(self.config)

        # Initialize DBH calculator if in tree modes
        if self.mode in ['all_trees', 'selected_trees', 'all_trees_scans', 'selected_trees_scans']:
            dbh_config = self.config['trees']['dbh']
            self.dbh_calculator = DBHCalculator(
                height=dbh_config['height'],
                window_size=dbh_config['window_size'],
                min_points=dbh_config['min_points'],
                min_diameter=dbh_config['min_diameter'],
                max_diameter=dbh_config['max_diameter'],
                ransac_iterations=dbh_config['ransac_iterations']
            )
            
            # Set tree-specific parameters
            self.ground_vegetation_height = self.config['trees']['ground_vegetation_height']
            self.min_points_threshold = self.config['trees']['min_points_threshold']
            self.vertical_window = self.config['trees']['vertical_window']
    
    def run(self):
        """Run analysis based on the configured mode."""
        mode = self.mode
        io_config = self.config['io']
        source_path = Path(io_config['source_path'])
        output_dir = Path(io_config['output_dir'])
        output_prefix = io_config['output_prefix']
        
        print(f"\nRunning VoxPy v7 in '{mode}' mode")
        print(f"Source: {source_path}")
        print(f"Output: {output_dir}")
        
        if self.use_vertical_calibration:
            print(f"Vertical calibration mode: {self.z_scale_factor_mode}")
        
        # Create output directory
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Process hemispherical photos if enabled
        if self.is_hemiphoto_mode and self.hemiphoto_generator:
            hemiphoto_config = self.config['hemiphoto']
            target_point_cloud = hemiphoto_config.get('target_point_cloud')
            
            if target_point_cloud:
                print("\nProcessing hemispherical photos for scaling factor derivation...")
                derived_factors = self.hemiphoto_generator.process_hemiphotos(target_point_cloud)
                
                # Update scaling factors based on hemiphoto mode
                hemiphoto_mode = hemiphoto_config.get('mode', 'global')
                use_derived_scaling = hemiphoto_config.get('use_derived_scaling', True)
                
                if use_derived_scaling:
                    if hemiphoto_mode in ['granular', 'granular_selected']:
                        # Store individual scaling factors
                        self.individual_scaling_factors = derived_factors
                        print(f"Using individual scaling factors from {len(self.individual_scaling_factors)} camera positions")
                    else:
                        # Apply global scaling factors
                        self.scaling_factors = derived_factors
                        print(f"Using global scaling factors from hemispherical photos: LAD={derived_factors['lad']:.8f}, "
                              f"WAD={derived_factors['wad']:.8f}, PAD={derived_factors['pad']:.8f}")
        
        # Run the appropriate mode
        if mode == 'all_trees':
            self.process_all_trees(source_path, output_dir)
        elif mode == 'selected_trees':
            selected_trees = self.config['trees']['selected_trees']
            self.process_selected_trees(source_path, selected_trees, output_dir)
        elif mode == 'scans':
            scan_positions = self.config['scans']['scan_positions']
            self.process_combined_scans(source_path, scan_positions, output_prefix, output_dir)
        elif mode == 'all_trees_scans':
            scan_positions = self.config['scans']['scan_positions']
            self.process_all_trees_from_scans(source_path, scan_positions, output_dir)
        elif mode == 'selected_trees_scans':
            scan_positions = self.config['scans']['scan_positions']
            selected_trees = self.config['trees']['selected_trees']
            self.process_selected_trees_from_scans(source_path, scan_positions, selected_trees, output_dir)

        # Postprocess scaling comparison (re-plot from previously saved CSVs)
        if self.scaling_comparison.enabled and self.scaling_comparison.mode == 'postprocess':
            source = Path(self.scaling_comparison.sc_config.get('postprocess_source_dir') or output_dir)
            if self.scaling_comparison.load_comparison_data(source / "scaling_comparison"):
                plot_dir = output_dir / "scaling_comparison"
                plot_dir.mkdir(exist_ok=True)
                self.scaling_comparison.generate_plots(plot_dir, output_prefix)

    # Common Core Methods
    
    def calculate_projection_area(self, points: np.ndarray) -> float:
        """Calculate ground projection area using all points."""
        if len(points) == 0:
            return 0.0

        # Project all points to 2D grid
        x_grid = np.round(points[:, 0] / self.voxel_size) * self.voxel_size
        y_grid = np.round(points[:, 1] / self.voxel_size) * self.voxel_size
        unique_positions = set(zip(x_grid, y_grid))
        return len(unique_positions) * (self.voxel_size ** 2)
    
    def calculate_area_metrics(self, points: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float, float]:
        """
        Calculate LAI, WAI, PAI and their component areas using separate projection areas.
        """
        try:
            # Get points by type
            leaf_mask = points[:, 3] == 1
            wood_mask = points[:, 3] == 2
            
            leaf_points = points[leaf_mask]
            wood_points = points[wood_mask]
            
            # Determine if we have each type of point
            has_leaf_points = len(leaf_points) > 0
            has_wood_points = len(wood_points) > 0
            has_both_types = has_leaf_points and has_wood_points
            
            if not has_leaf_points and not has_wood_points:
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            
            # Only create plant_points if both leaf and wood points exist
            if has_both_types:
                plant_points = np.vstack((leaf_points, wood_points))
            elif has_leaf_points:
                plant_points = leaf_points
            else:
                plant_points = wood_points
            
            # Calculate separate projection areas
            leaf_projection_area = self.calculate_projection_area(leaf_points) if has_leaf_points else 0.0
            wood_projection_area = self.calculate_projection_area(wood_points) if has_wood_points else 0.0
            plant_projection_area = self.calculate_projection_area(plant_points)
            
            # Calculate component areas
            voxel_volume = self.voxel_size ** 3
            
            # LAD grid and total leaf area (only if we have leaf points)
            if has_leaf_points:
                lad_grid = self.calculate_voxel_grid_for_type(leaf_points[:, :3], 'lad')
                has_lad_voxels = len(lad_grid.voxel_centers) > 0
                total_leaf_area = np.sum(lad_grid.density_values) * voxel_volume if has_lad_voxels else 0.0
                # Calculate LAI only if we have both area and projection area
                lai = total_leaf_area / leaf_projection_area if total_leaf_area > 0 and leaf_projection_area > 0 else 0.0
            else:
                total_leaf_area = 0.0
                lai = 0.0
            
            # WAD grid and total wood area (only if we have wood points)
            if has_wood_points:
                wad_grid = self.calculate_voxel_grid_for_type(wood_points[:, :3], 'wad')
                has_wad_voxels = len(wad_grid.voxel_centers) > 0
                total_wood_area = np.sum(wad_grid.density_values) * voxel_volume if has_wad_voxels else 0.0
                # Calculate WAI only if we have both area and projection area
                wai = total_wood_area / wood_projection_area if total_wood_area > 0 and wood_projection_area > 0 else 0.0
            else:
                total_wood_area = 0.0
                wai = 0.0
            
            # PAD grid and total plant area - only if both leaf and wood points exist
            if has_both_types:
                pad_grid = self.calculate_voxel_grid_for_type(plant_points[:, :3], 'pad')
                has_pad_voxels = len(pad_grid.voxel_centers) > 0
                total_plant_area = np.sum(pad_grid.density_values) * voxel_volume if has_pad_voxels else 0.0
                # Calculate PAI only if we have both area and projection area
                pai = total_plant_area / plant_projection_area if total_plant_area > 0 and plant_projection_area > 0 else 0.0
            else:
                # For single type, plant area is the same as the available type
                total_plant_area = total_leaf_area if has_leaf_points else total_wood_area
                pai = lai if has_leaf_points else wai
            
            return (lai, wai, pai, 
                total_leaf_area, total_wood_area, total_plant_area,
                leaf_projection_area, wood_projection_area, plant_projection_area)
                
        except Exception as e:
            warnings.warn(f"Error calculating area metrics: {str(e)}")
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    
    def _get_current_scan_position(self, points: np.ndarray) -> Optional[int]:
        """
        Determine the current scan position from the points.
        
        Args:
            points: Array of point coordinates and classifications
            
        Returns:
            Scan position ID or None if not determinable
        """
        # Try to extract scan position from points
        # This implementation depends on how scan positions are encoded in the point cloud
        # For example, if points have a scan_position attribute or if the file name contains the scan position
        
        # Method 1: Check if points have scan position as column 5 or 6
        if points.shape[1] >= 6:
            # Try column 5 (index 4) first
            try:
                scan_positions = points[:, 4].astype(int)
                unique_positions = np.unique(scan_positions)
                if len(unique_positions) == 1:
                    return int(unique_positions[0])
            except:
                pass
            
            # Try column 6 (index 5) next
            try:
                scan_positions = points[:, 5].astype(int)
                unique_positions = np.unique(scan_positions)
                if len(unique_positions) == 1:
                    return int(unique_positions[0])
            except:
                pass
        
        # Method 2: Use the current scan positions from config
        # Default to the first scan position
        scan_positions = self.config['scans'].get('scan_positions', [])
        if scan_positions:
            return scan_positions[0]
        
        # No scan position could be determined
        return None
    
    def get_scaling_factor_for_scan(self, scan_position: int, density_type: str) -> float:
        """
        Get the appropriate scaling factor for a scan position and density type.
        
        Args:
            scan_position: Scan position ID
            density_type: Density type (lad, wad, pad)
            
        Returns:
            Scaling factor value
        """
        # If in hemiphoto mode with individual scaling factors
        if self.is_hemiphoto_mode and self.hemiphoto_generator:
            hemiphoto_mode = self.config['hemiphoto'].get('mode', 'global')
            
            if hemiphoto_mode in ['granular', 'granular_selected'] and scan_position in self.individual_scaling_factors:
                # Return individual scaling factor for this scan position
                return self.individual_scaling_factors[scan_position].get(density_type, self.default_scaling_factor)
        
        # Default to global scaling factor
        return self.scaling_factors.get(density_type, self.default_scaling_factor)
    
    def calculate_density(self, points: np.ndarray, density_type: str, scan_position: Optional[int] = None) -> float:
        """
        Calculate density for a single voxel with optional vertical calibration.

        Supports three calibration modes:
        - multiplicative: calibrated = raw * scale_factor (default)
        - additive: calibrated = raw + offset
        - hybrid: calibrated = raw * scale_factor + offset

        Negative densities are clamped to 0.0.
        """
        # FIX(fn-1.1): Use configurable minimum voxel point threshold instead of
        # hardcoded value. Voxels below this threshold are excluded to prevent sparse
        # voxels from producing unreliable density estimates and extreme scaling factors.
        if len(points) < self.min_voxel_points:
            return 0.0

        try:
            volume = self.voxel_size ** 3
            density = len(points) / volume
            base_density = density * self.voxel_size

            # Determine current scan position if not provided and in hemiphoto mode
            if scan_position is None and self.is_hemiphoto_mode:
                scan_position = self._get_current_scan_position(points)

            # Use the appropriate scaling factor for this density type and scan position
            if self.is_hemiphoto_mode and scan_position is not None:
                scaling_factor = self.get_scaling_factor_for_scan(scan_position, density_type.lower())
            else:
                scaling_factor = self.scaling_factors.get(density_type.lower(), self.default_scaling_factor)

            # Initialize offset to 0 (used only in additive/hybrid modes)
            offset = 0.0

            # Apply vertical calibration if enabled
            if self.use_vertical_calibration:
                voxel_height = np.mean(points[:, 2])  # Use mean height of points in voxel

                if self.is_manual_vertical_mode:
                    # Use manual scaling factors (multiplicative mode only for manual)
                    # Pass data_z_range for height_normalized mode (ignored by other methods)
                    manual_factors = self.calibrator.get_manual_scaling_factors(
                        density_type.lower(), np.array([voxel_height]),
                        data_z_range=self._current_tree_z_range
                    )
                    if manual_factors and voxel_height in manual_factors:
                        vertical_factor = manual_factors[voxel_height]
                        scaling_factor *= vertical_factor
                else:
                    # Use derived vertical calibration factors based on calibration_mode
                    density_type_lower = density_type.lower()

                    # Apply multiplicative factor if in multiplicative or hybrid mode
                    if self.calibration_mode in ['multiplicative', 'hybrid']:
                        if density_type_lower in self.vertical_scaling_factors:
                            height_factors = self.vertical_scaling_factors[density_type_lower]
                            if height_factors:
                                heights = np.array(sorted(height_factors.keys()))
                                factors = np.array([height_factors[h] for h in heights])
                                # FIX: Use left=1.0, right=1.0 to avoid extrapolating
                                # boundary calibration factors to voxels outside the
                                # calibration overlap range. Outside that range we have
                                # no reference model data, so the scientifically correct
                                # default is factor=1.0 (no vertical adjustment).
                                # Previously np.interp flat-extrapolated the boundary
                                # factor, which caused extreme density values when the
                                # boundary factor was large (e.g. PAD factor 13.5x at
                                # the lowest overlap height applied to all voxels below).
                                vertical_factor = np.interp(voxel_height, heights, factors,
                                                            left=1.0, right=1.0)
                                scaling_factor *= vertical_factor

                    # Apply additive offset if in additive or hybrid mode
                    if self.calibration_mode in ['additive', 'hybrid']:
                        if density_type_lower in self.vertical_offset_factors:
                            height_offsets = self.vertical_offset_factors[density_type_lower]
                            if height_offsets:
                                heights = np.array(sorted(height_offsets.keys()))
                                offsets = np.array([height_offsets[h] for h in heights])
                                # FIX: Use left=0.0, right=0.0 to avoid extrapolating
                                # boundary offsets outside the calibration overlap range.
                                # Offset=0.0 means no additive adjustment.
                                offset = np.interp(voxel_height, heights, offsets,
                                                   left=0.0, right=0.0)

            # Calculate final density value based on calibration mode
            if self.calibration_mode == 'additive' and self.use_vertical_calibration:
                # Additive: calibrated = raw + offset (no scaling factor applied)
                density_value = base_density + offset
            else:
                # Multiplicative or Hybrid: apply scaling factor first
                density_value = base_density * scaling_factor
                if self.calibration_mode == 'hybrid' and self.use_vertical_calibration:
                    # Hybrid: also add offset
                    density_value += offset

            # Clamp negative densities to 0.0 (important for additive/hybrid modes)
            # Then clip to max bounds
            if density_type == 'lad':
                return np.clip(density_value, 0.0, self.max_lad)
            elif density_type == 'wad':
                return np.clip(density_value, 0.0, self.max_wad)
            else:  # pad
                return np.clip(density_value, 0.0, self.max_pad)

        except Exception as e:
            warnings.warn(f"Error calculating {density_type}: {str(e)}")
            return 0.0
    
    def _compute_shared_grid_bounds(self, points: np.ndarray) -> np.ndarray:
        """Compute grid bounds from the full combined point cloud.

        Returns shape (3, 2): [[x_min, x_max], [y_min, y_max], [z_min, z_max]]
        with origins snapped according to grid_origin_mode.
        """
        x_min, x_max = self._snap_grid_origin(np.min(points[:, 0]), np.max(points[:, 0]))
        y_min, y_max = self._snap_grid_origin(np.min(points[:, 1]), np.max(points[:, 1]))
        z_min, z_max = self._snap_grid_origin(np.min(points[:, 2]), np.max(points[:, 2]))
        return np.array([[x_min, x_max], [y_min, y_max], [z_min, z_max]])

    def _snap_grid_origin(self, data_min: float, data_max: float) -> Tuple[float, float]:
        """Compute grid origin and extent for one axis based on grid_origin_mode.

        Args:
            data_min: Minimum coordinate value from the point cloud.
            data_max: Maximum coordinate value from the point cloud.

        Returns:
            (grid_min, grid_max) — the grid boundaries for this axis.
        """
        vs = self.voxel_size

        if self.grid_origin_mode == 'floor':
            # Match VoxLAD v3: snap origin to floor(data_min), extent to ceil(data_max).
            # This places grid boundaries on integer-metre values, stepping in voxel_size.
            grid_min = np.floor(data_min)
            grid_max = np.ceil(data_max)
        elif self.grid_origin_mode == 'aligned':
            # Snap origin to the nearest voxel_size boundary at or below data_min.
            # This produces round voxel-size multiples (e.g. 0.00, 0.25, 0.50, ...)
            # without requiring integer-metre alignment.
            grid_min = np.floor(data_min / vs) * vs
            grid_max = np.ceil(data_max / vs) * vs
        else:
            # 'data' mode (original behaviour): tight fit to data with small buffer.
            buffer = vs * 0.01
            grid_min = data_min - buffer
            grid_max = data_max + buffer

        return grid_min, grid_max

    def chunk_domain(self, points: np.ndarray, n_chunks: int = None) -> List[Dict]:
        """Divide the domain into chunks for parallel processing."""
        if n_chunks is None:
            n_chunks = max(1, multiprocessing.cpu_count() - 1)

        if self._shared_grid_bounds is not None:
            # Use the shared grid ORIGIN for phase alignment, but restrict the
            # iteration extent to only voxels covering this call's points.
            # This keeps voxel centres on the same global grid across trees
            # without iterating over the full shared domain for each tree.
            vs = self.voxel_size
            origin = self._shared_grid_bounds[:, 0]  # [x_origin, y_origin, z_origin]

            pts_min = np.min(points[:, :3], axis=0)
            pts_max = np.max(points[:, :3], axis=0)

            x_min = origin[0] + np.floor((pts_min[0] - origin[0]) / vs) * vs
            x_max = origin[0] + np.ceil((pts_max[0] - origin[0]) / vs) * vs
            y_min = origin[1] + np.floor((pts_min[1] - origin[1]) / vs) * vs
            y_max = origin[1] + np.ceil((pts_max[1] - origin[1]) / vs) * vs
            z_min = origin[2] + np.floor((pts_min[2] - origin[2]) / vs) * vs
            z_max = origin[2] + np.ceil((pts_max[2] - origin[2]) / vs) * vs
        else:
            x_min, x_max = self._snap_grid_origin(np.min(points[:, 0]), np.max(points[:, 0]))
            y_min, y_max = self._snap_grid_origin(np.min(points[:, 1]), np.max(points[:, 1]))
            z_min, z_max = self._snap_grid_origin(np.min(points[:, 2]), np.max(points[:, 2]))
        
        nx = int(np.ceil((x_max - x_min) / self.voxel_size))
        ny = int(np.ceil((y_max - y_min) / self.voxel_size))
        nz = int(np.ceil((z_max - z_min) / self.voxel_size))
        
        dims = [nx, ny, nz]
        split_dim = np.argmax(dims)
        split_size = dims[split_dim] // n_chunks
        
        chunks = []
        for i in range(n_chunks):
            if split_dim == 0:
                start_i = i * split_size
                end_i = (i + 1) * split_size if i < n_chunks - 1 else nx
                chunk = {
                    'bounds': np.array([
                        [x_min + start_i * self.voxel_size, x_min + end_i * self.voxel_size],
                        [y_min, y_max],
                        [z_min, z_max]
                    ]),
                    'indices': ((start_i, end_i), (0, ny), (0, nz))
                }
            elif split_dim == 1:
                start_j = i * split_size
                end_j = (i + 1) * split_size if i < n_chunks - 1 else ny
                chunk = {
                    'bounds': np.array([
                        [x_min, x_max],
                        [y_min + start_j * self.voxel_size, y_min + end_j * self.voxel_size],
                        [z_min, z_max]
                    ]),
                    'indices': ((0, nx), (start_j, end_j), (0, nz))
                }
            else:
                start_k = i * split_size
                end_k = (i + 1) * split_size if i < n_chunks - 1 else nz
                chunk = {
                    'bounds': np.array([
                        [x_min, x_max],
                        [y_min, y_max],
                        [z_min + start_k * self.voxel_size, z_min + end_k * self.voxel_size]
                    ]),
                    'indices': ((0, nx), (0, ny), (start_k, end_k))
                }
            chunks.append(chunk)
        
        return chunks
    
    def process_chunk_density(self, chunk: Dict, points: np.ndarray, density_type: str) -> Tuple[List, List, List, List]:
        """Process a single domain chunk for density calculation."""
        bounds = chunk['bounds']
        indices = chunk['indices']
        
        mask_x = (points[:, 0] >= bounds[0, 0]) & (points[:, 0] < bounds[0, 1])
        mask_y = (points[:, 1] >= bounds[1, 0]) & (points[:, 1] < bounds[1, 1])
        mask_z = (points[:, 2] >= bounds[2, 0]) & (points[:, 2] < bounds[2, 1])
        chunk_points = points[mask_x & mask_y & mask_z]
        
        # Determine scan position if in hemiphoto mode
        scan_position = None
        if self.is_hemiphoto_mode:
            scan_position = self._get_current_scan_position(points)
        
        voxel_centers = []
        density_values = []
        voxel_coords = []
        point_counts = []
        
        for i in range(indices[0][0], indices[0][1]):
            x_start = bounds[0, 0] + (i - indices[0][0]) * self.voxel_size
            x_end = x_start + self.voxel_size
            
            for j in range(indices[1][0], indices[1][1]):
                y_start = bounds[1, 0] + (j - indices[1][0]) * self.voxel_size
                y_end = y_start + self.voxel_size
                
                for k in range(indices[2][0], indices[2][1]):
                    z_start = bounds[2, 0] + (k - indices[2][0]) * self.voxel_size
                    z_end = z_start + self.voxel_size
                    
                    center = np.array([
                        x_start + self.voxel_size/2,
                        y_start + self.voxel_size/2,
                        z_start + self.voxel_size/2
                    ])
                    
                    if len(chunk_points) > 0:
                        mask_x = (chunk_points[:, 0] >= x_start) & (chunk_points[:, 0] < x_end)
                        mask_y = (chunk_points[:, 1] >= y_start) & (chunk_points[:, 1] < y_end)
                        mask_z = (chunk_points[:, 2] >= z_start) & (chunk_points[:, 2] < z_end)
                        voxel_points = chunk_points[mask_x & mask_y & mask_z]
                        point_count = len(voxel_points)
                        density = self.calculate_density(voxel_points, density_type, scan_position)
                    else:
                        point_count = 0
                        density = 0.0
                    
                    voxel_centers.append(center)
                    density_values.append(density)
                    voxel_coords.append([i, j, k])
                    point_counts.append(point_count)
        
        return voxel_centers, density_values, voxel_coords, point_counts
    
    def calculate_voxel_grid_for_type(self, points: np.ndarray, density_type: str) -> DensityGrid:
        """Calculate density grid for points using parallel processing."""
        if len(points) < 10:
            return DensityGrid(
                voxel_centers=np.array([]),
                density_values=np.array([]),
                voxel_point_counts=np.array([]),
                grid_dims=np.array([0, 0, 0]),
                bounds=np.array([[0, 0], [0, 0], [0, 0]])
            )

        n_workers = multiprocessing.cpu_count()
        chunks = self.chunk_domain(points, n_workers)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(self.process_chunk_density, chunk, points, density_type)
                for chunk in chunks
            ]

            voxel_centers = []
            density_values = []
            voxel_coords = []
            point_counts = []

            for future in concurrent.futures.as_completed(futures):
                try:
                    centers, densities, coords, counts = future.result()
                    voxel_centers.extend(centers)
                    density_values.extend(densities)
                    voxel_coords.extend(coords)
                    point_counts.extend(counts)
                except Exception as e:
                    warnings.warn(f"Error processing chunk: {str(e)}")
                    continue

        if not voxel_centers:
            return DensityGrid(
                voxel_centers=np.array([]),
                density_values=np.array([]),
                voxel_point_counts=np.array([]),
                grid_dims=np.array([0, 0, 0]),
                bounds=np.array([[0, 0], [0, 0], [0, 0]])
            )

        voxel_centers = np.array(voxel_centers)
        density_values = np.array(density_values)
        voxel_coords = np.array(voxel_coords)
        point_counts = np.array(point_counts)

        bounds = np.array([
            [np.min(points[:, 0]), np.max(points[:, 0])],
            [np.min(points[:, 1]), np.max(points[:, 1])],
            [np.min(points[:, 2]), np.max(points[:, 2])]
        ])

        grid_dims = np.ceil((bounds[:, 1] - bounds[:, 0]) / self.voxel_size).astype(int)

        return DensityGrid(
            voxel_centers=voxel_centers,
            density_values=density_values,
            voxel_point_counts=point_counts,
            grid_dims=grid_dims,
            bounds=bounds
        )
    
    def calculate_vertical_profile(self, voxel_grid: DensityGrid, density_type: str = 'lad',
                                    occupied_only: bool = False,
                                    min_occupied_per_layer: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate vertical density profile from 3D voxel grid.

        Args:
            voxel_grid: DensityGrid containing voxel centers and density values
            density_type: Type of density ('lad', 'wad', 'pad')
            occupied_only: If True, only average voxels with density > 0.
                FIX(fn-1.1b): This makes VoxPy profile computation consistent with
                how calibration model profiles are computed (which pre-filter zero-
                density voxels). Without this, the VoxPy profile at height layers
                with many empty voxels is drastically diluted, producing extreme
                vertical scaling factors (e.g., 700x+).
            min_occupied_per_layer: Minimum number of occupied (density > 0) voxels
                required in a height layer for the profile value to be computed.
                Layers below this threshold are set to 0 density (which causes them
                to be skipped in scaling factor calculation). Default 0 = no filter.

        Returns:
            Tuple of (heights, density_profile) arrays
        """
        if len(voxel_grid.voxel_centers) == 0:
            return np.array([]), np.array([])

        z_min, z_max = voxel_grid.bounds[2]
        heights = np.arange(z_min, z_max + self.layer_thickness, self.layer_thickness)
        density_profile = np.zeros(len(heights) - 1)

        centers = voxel_grid.voxel_centers
        values = voxel_grid.density_values

        # Calculate profile for each layer
        for i in range(len(heights) - 1):
            layer_mask = (centers[:, 2] >= heights[i]) & (centers[:, 2] < heights[i + 1])
            if np.any(layer_mask):
                layer_values = values[layer_mask]

                if occupied_only:
                    # FIX(fn-1.1b): Only average occupied voxels (density > 0),
                    # matching the way calibration target profiles are computed.
                    layer_values = layer_values[layer_values > 0]

                if len(layer_values) >= max(1, min_occupied_per_layer):
                    density_profile[i] = np.mean(layer_values)
                # else: stays 0.0 — layer is too sparse to be reliable

        return heights[:-1], density_profile

    def save_raw_profiles(self, voxpy_profiles: Dict[str, VerticalProfile], output_dir: Path) -> None:
        """
        Save raw (uncalibrated) VoxPy vertical profiles to CSV files for diagnostic analysis.

        This method outputs profiles before vertical calibration is applied, allowing comparison
        with target (VoxLAD) profiles to diagnose whether shape mismatch originates in:
        - (A) Voxelization - Raw shape already differs from target
        - (B) Calibration - Raw shape matches, calibration logic is the problem

        Args:
            voxpy_profiles: Dictionary mapping density type to VerticalProfile objects
            output_dir: Output directory path
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        print("\n=== Saving Raw (Uncalibrated) VoxPy Profiles for Diagnostic Analysis ===")

        for density_type, profile in voxpy_profiles.items():
            if len(profile.heights) == 0:
                print(f"  Skipping {density_type.upper()}: empty profile")
                continue

            # Create DataFrame with raw profile data
            df = pd.DataFrame({
                'height_m': profile.heights + profile.layer_thickness / 2,  # Layer centers
                f'raw_{density_type}_density': profile.density_values,
                'layer_bottom': profile.heights,
                'layer_top': profile.heights + profile.layer_thickness
            })

            # Calculate cumulative/integrated values
            layer_area = profile.layer_thickness
            df[f'cumulative_{density_type[0]}ai'] = df[f'raw_{density_type}_density'].cumsum() * layer_area

            # Save to CSV
            filename = f"raw_voxpy_{density_type}_profile.csv"
            filepath = output_path / filename
            df.to_csv(filepath, index=False)

            print(f"  Saved {density_type.upper()} raw profile: {filepath}")
            print(f"    Height range: {profile.heights.min():.2f}m to {profile.heights.max():.2f}m")
            print(f"    Density range: {profile.density_values.min():.4f} to {profile.density_values.max():.4f}")
            print(f"    Total {density_type[0].upper()}AI: {profile.density_values.sum() * layer_area:.4f}")

        # Also save combined profile for easy comparison
        if voxpy_profiles:
            # Get common height range
            all_heights = set()
            for profile in voxpy_profiles.values():
                all_heights.update(profile.heights.tolist())
            all_heights = sorted(all_heights)

            if all_heights:
                combined_data = {'height_m': [h + self.layer_thickness / 2 for h in all_heights]}

                for density_type, profile in voxpy_profiles.items():
                    # Create lookup for this profile
                    height_to_density = dict(zip(profile.heights.tolist(), profile.density_values.tolist()))
                    combined_data[f'raw_{density_type}'] = [height_to_density.get(h, 0.0) for h in all_heights]

                combined_df = pd.DataFrame(combined_data)
                combined_filepath = output_path / "raw_voxpy_combined_profiles.csv"
                combined_df.to_csv(combined_filepath, index=False)
                print(f"  Saved combined raw profiles: {combined_filepath}")

        print("=== Raw Profile Export Complete ===\n")

    # 6. CLEAN UP derive_scaling_factors METHOD - REMOVE TARGET ADJUSTMENT LOGIC
    def derive_scaling_factors(self, points: np.ndarray) -> Dict[str, float]:
        """
        Derive scaling factors based on target area index values and vertical profile calibration.
        
        This method calculates scaling factors and, when in global mode with partial targets,
        computes implied target values for consistency in subsequent calibration stages.
    
        Args:
            points: Array of point coordinates and classifications
    
        Returns:
            Dictionary of scaling factors for different density types
        """
        # Clear any previous implied targets
        self.implied_targets = {}
        
        # If in hemiphoto mode and we already have scaling factors, use those
        if self.is_hemiphoto_mode and self.hemiphoto_generator:
            hemiphoto_mode = self.config['hemiphoto'].get('mode', 'global')
    
            if hemiphoto_mode in ['granular', 'granular_selected']:
                scan_position = self._get_current_scan_position(points)
    
                if scan_position is not None and scan_position in self.individual_scaling_factors:
                    print(f"Using individual scaling factors for scan position {scan_position} from hemispherical photos")
                    derived_factors = self.individual_scaling_factors[scan_position]
                else:
                    print(f"Warning: No individual scaling factors found for scan position {scan_position}")
                    print("Using default scaling factors")
                    derived_factors = {
                        'lad': self.missing_type_default,
                        'wad': self.missing_type_default,
                        'pad': self.missing_type_default
                    }
            else:
                if any(value != self.default_scaling_factor for value in self.scaling_factors.values()):
                    print("Using global scaling factors from hemispherical photos")
                    derived_factors = self.scaling_factors
                else:
                    derived_factors = {
                        'lad': self.missing_type_default,
                        'wad': self.missing_type_default,
                        'pad': self.missing_type_default
                    }
        else:
            # Standard scaling factor derivation process
            print("Starting scaling factor derivation with parallel processing...")
            start_time = time.time()
    
            # Initialize scaling factors dictionary
            derived_factors = {
                'lad': self.missing_type_default,
                'wad': self.missing_type_default,
                'pad': self.missing_type_default
            }
    
            # Get points by type
            leaf_mask = points[:, 3] == 1
            wood_mask = points[:, 3] == 2
            leaf_points = points[leaf_mask]
            wood_points = points[wood_mask]
    
            # Determine if we have each type of point
            has_leaf_points = len(leaf_points) > 0
            has_wood_points = len(wood_points) > 0
            has_both_types = has_leaf_points and has_wood_points
    
            # Only create plant_points if both types exist
            if has_both_types:
                plant_points = np.vstack((leaf_points, wood_points))
            elif has_leaf_points:
                plant_points = leaf_points
            elif has_wood_points:
                plant_points = wood_points
            else:
                plant_points = np.array([])
    
            # Calculate projection areas for implied target calculation
            leaf_projection_area = self.calculate_projection_area(leaf_points) if has_leaf_points else 0.0
            wood_projection_area = self.calculate_projection_area(wood_points) if has_wood_points else 0.0
            plant_projection_area = self.calculate_projection_area(plant_points) if len(plant_points) > 0 else 0.0
    
            # Mode 1 or Mode 5: global or full_global_default - derive from the provided targets
            if self.scaling_mode in ["global", "full_global_default"]:
                global_factor = self.default_scaling_factor
                primary_target_type = None
                primary_target_value = None
                
                # Determine primary target and derive global factor
                if self.target_values.get('pai') is not None and has_both_types:
                    global_factor = self._derive_single_scaling_factor(plant_points, self.target_values['pai'], 'PAI')
                    primary_target_type = 'pai'
                    primary_target_value = self.target_values['pai']
                elif self.target_values.get('lai') is not None and has_leaf_points:
                    global_factor = self._derive_single_scaling_factor(leaf_points, self.target_values['lai'], 'LAI')
                    primary_target_type = 'lai'
                    primary_target_value = self.target_values['lai']
                elif self.target_values.get('wai') is not None and has_wood_points:
                    global_factor = self._derive_single_scaling_factor(wood_points, self.target_values['wai'], 'WAI')
                    primary_target_type = 'wai'
                    primary_target_value = self.target_values['wai']
    
                # Apply global factor to all density types
                for density_type in derived_factors:
                    derived_factors[density_type] = global_factor
    
                # Calculate implied targets for missing values
                if primary_target_type and primary_target_value is not None:
                    self._calculate_implied_targets(
                        points, derived_factors, primary_target_type, primary_target_value,
                        leaf_projection_area, wood_projection_area, plant_projection_area,
                        has_leaf_points, has_wood_points, has_both_types
                    )
    
            # Mode 2: granular - derive individually for each provided target
            else:
                if self.target_values.get('lai') is not None and has_leaf_points:
                    derived_factors['lad'] = self._derive_single_scaling_factor(leaf_points, self.target_values['lai'], 'LAI')
    
                if self.target_values.get('wai') is not None and has_wood_points:
                    derived_factors['wad'] = self._derive_single_scaling_factor(wood_points, self.target_values['wai'], 'WAI')
    
                if self.target_values.get('pai') is not None and has_both_types:
                    derived_factors['pad'] = self._derive_single_scaling_factor(plant_points, self.target_values['pai'], 'PAI')
    
            processing_time = time.time() - start_time
            print(f"Scaling factor derivation completed in {processing_time:.2f} seconds")
            print(f"Base scaling factors: LAD={derived_factors['lad']:.8f}, WAD={derived_factors['wad']:.8f}, PAD={derived_factors['pad']:.8f}")
            
            if self.implied_targets:
                print("\nImplied target values calculated:")
                for key, value in self.implied_targets.items():
                    print(f"  {key.upper()}: {value:.4f}")
    
        # Apply vertical profile calibration if enabled (for non-manual modes only)
        if self.use_vertical_calibration and self.calibrator and not self.is_manual_vertical_mode:
            print(f"\nApplying vertical profile calibration using mode: {self.z_scale_factor_mode}")

            # Calculate VoxPy vertical profiles for each density type
            voxpy_profiles = {}

            # FIX(fn-1.1b): Use occupied_only=True so VoxPy profiles only average
            # voxels with density > 0, matching how calibration target profiles are
            # computed. Also apply min_occupied_per_layer to skip height layers with
            # too few occupied voxels (unreliable for scaling factor computation).
            min_occ = self.config['vertical_calibration'].get('min_occupied_voxels_per_layer', 3)

            if has_leaf_points:
                temp_factors = self.scaling_factors.copy()
                self.scaling_factors['lad'] = derived_factors['lad']
                lad_grid = self.calculate_voxel_grid_for_type(leaf_points[:, :3], 'lad')
                self.scaling_factors = temp_factors

                heights, profile_values = self.calculate_vertical_profile(
                    lad_grid, 'lad', occupied_only=True, min_occupied_per_layer=min_occ)
                if len(heights) > 0:
                    voxpy_profiles['lad'] = VerticalProfile(heights, profile_values, self.layer_thickness)
                    if self.scaling_comparison.enabled:
                        # Use occupied_only=True to match VoxLAD reference profile averaging
                        # (VoxLAD pre-filters density > 0, so its profile is occupied-only)
                        go_h, go_v = self.calculate_vertical_profile(lad_grid, 'lad', occupied_only=True)
                        if len(go_h) > 0:
                            self.scaling_comparison.capture_global_only_data(
                                'lad', lad_grid, VerticalProfile(go_h, go_v, self.layer_thickness))

            if has_wood_points:
                temp_factors = self.scaling_factors.copy()
                self.scaling_factors['wad'] = derived_factors['wad']
                wad_grid = self.calculate_voxel_grid_for_type(wood_points[:, :3], 'wad')
                self.scaling_factors = temp_factors

                heights, profile_values = self.calculate_vertical_profile(
                    wad_grid, 'wad', occupied_only=True, min_occupied_per_layer=min_occ)
                if len(heights) > 0:
                    voxpy_profiles['wad'] = VerticalProfile(heights, profile_values, self.layer_thickness)
                    if self.scaling_comparison.enabled:
                        go_h, go_v = self.calculate_vertical_profile(wad_grid, 'wad', occupied_only=True)
                        if len(go_h) > 0:
                            self.scaling_comparison.capture_global_only_data(
                                'wad', wad_grid, VerticalProfile(go_h, go_v, self.layer_thickness))

            if has_both_types:
                temp_factors = self.scaling_factors.copy()
                self.scaling_factors['pad'] = derived_factors['pad']
                pad_grid = self.calculate_voxel_grid_for_type(plant_points[:, :3], 'pad')
                self.scaling_factors = temp_factors

                heights, profile_values = self.calculate_vertical_profile(
                    pad_grid, 'pad', occupied_only=True, min_occupied_per_layer=min_occ)
                if len(heights) > 0:
                    voxpy_profiles['pad'] = VerticalProfile(heights, profile_values, self.layer_thickness)
                    if self.scaling_comparison.enabled:
                        go_h, go_v = self.calculate_vertical_profile(pad_grid, 'pad', occupied_only=True)
                        if len(go_h) > 0:
                            self.scaling_comparison.capture_global_only_data(
                                'pad', pad_grid, VerticalProfile(go_h, go_v, self.layer_thickness))

            # Output raw (uncalibrated) profiles for diagnostic analysis if enabled
            if self.output_raw_profile and voxpy_profiles:
                output_dir = Path(self.config['io']['output_dir'])
                self.save_raw_profiles(voxpy_profiles, output_dir)

            # Calculate vertical calibration factors for each density type
            # Supports three modes: multiplicative (default), additive, or hybrid
            self.vertical_scaling_factors = {}
            self.vertical_offset_factors = {}
            availability = self.calibrator.get_available_density_types()

            print(f"\nCalibration mode: {self.calibration_mode}")

            for density_type in ['lad', 'wad', 'pad']:
                if density_type in voxpy_profiles and availability.get(density_type, False):
                    target_profile = self.calibrator.get_target_vertical_profile(density_type)

                    if target_profile is not None:
                        voxpy_profile = voxpy_profiles[density_type]

                        # Capture reference profile for scaling comparison
                        if self.scaling_comparison.enabled and self.scaling_comparison.include_reference:
                            self.scaling_comparison.set_reference_profile(density_type, target_profile)

                        # Use the new unified calibration factor calculation
                        calibration_result = self.calibrator.calculate_vertical_calibration_factors(
                            voxpy_profile, target_profile, density_type, self.calibration_mode
                        )

                        # Store scale factors if available (multiplicative or hybrid mode)
                        if calibration_result.get('scale_factors'):
                            self.vertical_scaling_factors[density_type] = calibration_result['scale_factors']
                            print(f"Applied {len(calibration_result['scale_factors'])} scale factors to {density_type.upper()}")

                        # Store offset factors if available (additive or hybrid mode)
                        if calibration_result.get('offsets'):
                            self.vertical_offset_factors[density_type] = calibration_result['offsets']
                            print(f"Applied {len(calibration_result['offsets'])} offset values to {density_type.upper()}")

                        if not calibration_result.get('scale_factors') and not calibration_result.get('offsets'):
                            print(f"Warning: Could not calculate calibration factors for {density_type.upper()}")
                    else:
                        print(f"Warning: No target profile available for {density_type.upper()} calibration")
                elif density_type in voxpy_profiles and not availability.get(density_type, False):
                    print(f"Warning: No calibration models available for {density_type.upper()}, falling back to original scaling mode")

        # NOTE: Target adjustment logic removed from here - now handled separately in apply_vertical_calibration_target_adjustment

        return derived_factors
    
    def _derive_single_scaling_factor(self, points: np.ndarray, target_value: float, index_type: str) -> float:
        """
        Derive a single scaling factor based on a target area index value.
        
        Args:
            points: Array of point coordinates and classification for a single type
            target_value: Target area index value (LAI, WAI, or PAI)
            index_type: String indicating the area index type (LAI, WAI, or PAI)
            
        Returns:
            Calculated scaling factor to achieve target value
        """
        print(f"Deriving scaling factor for {index_type} = {target_value}")
        
        if len(points) == 0:
            print(f"Warning: No points found for {index_type} scaling factor calculation")
            return self.missing_type_default
        
        # Calculate ground projection area
        projection_area = self.calculate_projection_area(points)
        
        if projection_area <= 0:
            print(f"Warning: Invalid projection area for {index_type} scaling factor calculation")
            return self.missing_type_default
        
        # Calculate domain bounds and divide into chunks for parallel processing
        n_workers = multiprocessing.cpu_count()
        chunks = self.chunk_domain(points, n_workers)
        
        # Process chunks in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(self._process_scaling_factor_chunk, chunk, points)
                for chunk in chunks
            ]
            
            # Collect results
            total_point_density = 0
            occupied_voxels = 0
            
            for future in concurrent.futures.as_completed(futures):
                try:
                    chunk_density, chunk_occupied = future.result()
                    total_point_density += chunk_density
                    occupied_voxels += chunk_occupied
                except Exception as e:
                    print(f"Error processing chunk for {index_type} scaling factor: {str(e)}")
                    continue
        
        if occupied_voxels == 0 or total_point_density == 0:
            print(f"Warning: No occupied voxels found for {index_type} scaling factor calculation")
            return self.missing_type_default
        
        # Calculate total unscaled area
        voxel_volume = self.voxel_size ** 3
        unscaled_total_area = total_point_density * voxel_volume * self.voxel_size
        
        # Calculate index value without scaling factor
        unscaled_value = unscaled_total_area / projection_area
        
        if unscaled_value <= 0:
            print(f"Warning: Invalid unscaled {index_type} for scaling factor calculation")
            return self.missing_type_default
        
        # Calculate scaling factor to achieve target value
        derived_scaling_factor = target_value / unscaled_value
        
        print(f"  Target {index_type}: {target_value:.4f}")
        print(f"  Unscaled {index_type}: {unscaled_value:.4f}")
        print(f"  Projection area: {projection_area:.2f} m²")
        print(f"  Total points: {len(points)}")
        print(f"  Occupied voxels: {occupied_voxels}")
        print(f"  Derived scaling factor: {derived_scaling_factor:.8f}")
        
        return derived_scaling_factor
    
    def _calculate_implied_targets(self, points: np.ndarray, scaling_factors: Dict[str, float],
                                  primary_target_type: str, primary_target_value: float,
                                  leaf_projection_area: float, wood_projection_area: float, 
                                  plant_projection_area: float, has_leaf_points: bool,
                                  has_wood_points: bool, has_both_types: bool) -> None:
        """
        Calculate implied target values for missing area indices in global scaling mode.

        This ensures consistency between the initial scaling and vertical calibration stages
        by computing what the area indices would be with the derived global scaling factor.

        Args:
            points: Array of point coordinates and classifications
            scaling_factors: Dictionary of derived scaling factors
            primary_target_type: The type of target that was explicitly provided ('lai', 'wai', or 'pai')
            primary_target_value: The value of the primary target
            leaf_projection_area: Ground projection area of leaf points
            wood_projection_area: Ground projection area of wood points
            plant_projection_area: Ground projection area of plant points
            has_leaf_points: Whether leaf points exist
            has_wood_points: Whether wood points exist
            has_both_types: Whether both leaf and wood points exist
        """
        voxel_volume = self.voxel_size ** 3

        # Get points by type
        leaf_mask = points[:, 3] == 1
        wood_mask = points[:, 3] == 2
        leaf_points = points[leaf_mask] if has_leaf_points else np.array([])
        wood_points = points[wood_mask] if has_wood_points else np.array([])

        # Temporarily apply the derived scaling factors for calculation
        original_scaling_factors = self.scaling_factors.copy()
        self.scaling_factors = scaling_factors.copy()

        try:
            # Calculate grids with the new scaling factors
            if primary_target_type == 'lai':
                # LAI was provided, calculate implied WAI and PAI
                if self.target_values.get('wai') is None and has_wood_points and wood_projection_area > 0:
                    wad_grid = self.calculate_voxel_grid_for_type(wood_points[:, :3], 'wad')
                    if len(wad_grid.voxel_centers) > 0:
                        total_wood_area = np.sum(wad_grid.density_values) * voxel_volume
                        implied_wai = total_wood_area / wood_projection_area
                        self.implied_targets['wai'] = implied_wai
                        print(f"Calculated implied WAI: {implied_wai:.4f}")

                # FIX(fn-1.2): Compute implied PAI from the actual PAD grid instead of
                # naively summing LAI + WAI. PAI, LAI, and WAI use different projection
                # areas (plant, leaf, wood), so PAI != LAI + WAI in general.
                # Previously this caused PAI to be inflated in calibration mode.
                if self.target_values.get('pai') is None and has_both_types and plant_projection_area > 0:
                    plant_pts = np.vstack((leaf_points, wood_points))
                    pad_grid = self.calculate_voxel_grid_for_type(plant_pts[:, :3], 'pad')
                    if len(pad_grid.voxel_centers) > 0:
                        total_plant_area = np.sum(pad_grid.density_values) * voxel_volume
                        implied_pai = total_plant_area / plant_projection_area
                        self.implied_targets['pai'] = implied_pai
                        print(f"Calculated implied PAI: {implied_pai:.4f}")

            elif primary_target_type == 'wai':
                # WAI was provided, calculate implied LAI and PAI
                if self.target_values.get('lai') is None and has_leaf_points and leaf_projection_area > 0:
                    lad_grid = self.calculate_voxel_grid_for_type(leaf_points[:, :3], 'lad')
                    if len(lad_grid.voxel_centers) > 0:
                        total_leaf_area = np.sum(lad_grid.density_values) * voxel_volume
                        implied_lai = total_leaf_area / leaf_projection_area
                        self.implied_targets['lai'] = implied_lai
                        print(f"Calculated implied LAI: {implied_lai:.4f}")

                # FIX(fn-1.2): Compute implied PAI from the actual PAD grid instead of
                # naively summing LAI + WAI (see explanation above).
                if self.target_values.get('pai') is None and has_both_types and plant_projection_area > 0:
                    plant_pts = np.vstack((leaf_points, wood_points))
                    pad_grid = self.calculate_voxel_grid_for_type(plant_pts[:, :3], 'pad')
                    if len(pad_grid.voxel_centers) > 0:
                        total_plant_area = np.sum(pad_grid.density_values) * voxel_volume
                        implied_pai = total_plant_area / plant_projection_area
                        self.implied_targets['pai'] = implied_pai
                        print(f"Calculated implied PAI: {implied_pai:.4f}")

            elif primary_target_type == 'pai':
                # PAI was provided, calculate implied LAI and WAI proportionally
                if has_both_types and plant_projection_area > 0:
                    # Calculate the current LAI and WAI with the global scaling
                    if self.target_values.get('lai') is None and has_leaf_points and leaf_projection_area > 0:
                        lad_grid = self.calculate_voxel_grid_for_type(leaf_points[:, :3], 'lad')
                        if len(lad_grid.voxel_centers) > 0:
                            total_leaf_area = np.sum(lad_grid.density_values) * voxel_volume
                            implied_lai = total_leaf_area / leaf_projection_area
                            self.implied_targets['lai'] = implied_lai
                            print(f"Calculated implied LAI: {implied_lai:.4f}")

                    if self.target_values.get('wai') is None and has_wood_points and wood_projection_area > 0:
                        wad_grid = self.calculate_voxel_grid_for_type(wood_points[:, :3], 'wad')
                        if len(wad_grid.voxel_centers) > 0:
                            total_wood_area = np.sum(wad_grid.density_values) * voxel_volume
                            implied_wai = total_wood_area / wood_projection_area
                            self.implied_targets['wai'] = implied_wai
                            print(f"Calculated implied WAI: {implied_wai:.4f}")

        finally:
            # Restore original scaling factors
            self.scaling_factors = original_scaling_factors
    
    def _process_scaling_factor_chunk(self, chunk: Dict, points: np.ndarray) -> Tuple[float, int]:
        """Process a single chunk for scaling factor calculation."""
        bounds = chunk['bounds']
        indices = chunk['indices']
        voxel_volume = self.voxel_size ** 3
        
        # Get points in this chunk
        mask_x = (points[:, 0] >= bounds[0, 0]) & (points[:, 0] < bounds[0, 1])
        mask_y = (points[:, 1] >= bounds[1, 0]) & (points[:, 1] < bounds[1, 1])
        mask_z = (points[:, 2] >= bounds[2, 0]) & (points[:, 2] < bounds[2, 1])
        chunk_points = points[mask_x & mask_y & mask_z]
        
        total_density = 0
        occupied_count = 0
        
        for i in range(indices[0][0], indices[0][1]):
            x_start = bounds[0, 0] + (i - indices[0][0]) * self.voxel_size
            x_end = x_start + self.voxel_size
            
            for j in range(indices[1][0], indices[1][1]):
                y_start = bounds[1, 0] + (j - indices[1][0]) * self.voxel_size
                y_end = y_start + self.voxel_size
                
                for k in range(indices[2][0], indices[2][1]):
                    z_start = bounds[2, 0] + (k - indices[2][0]) * self.voxel_size
                    z_end = z_start + self.voxel_size
                    
                    # Count points in this voxel
                    if len(chunk_points) > 0:
                        mask_x = (chunk_points[:, 0] >= x_start) & (chunk_points[:, 0] < x_end)
                        mask_y = (chunk_points[:, 1] >= y_start) & (chunk_points[:, 1] < y_end)
                        mask_z = (chunk_points[:, 2] >= z_start) & (chunk_points[:, 2] < z_end)
                        voxel_points = chunk_points[mask_x & mask_y & mask_z]
                        point_count = len(voxel_points)
                        
                        # FIX(fn-1.1): Apply configurable min_voxel_points threshold
                        # to the scaling factor chunk processing as well, ensuring
                        # consistency between density grid and scaling factor derivation.
                        if point_count >= self.min_voxel_points:
                            point_density = point_count / voxel_volume
                            total_density += point_density
                            occupied_count += 1

        return total_density, occupied_count

    # Tree analysis methods
    
    def calculate_dbh(self, points: np.ndarray) -> float:
        """Calculate DBH using robust circle fitting."""
        if self.tree_metrics_mode == 'no_tree_metrics' or (
            self.tree_metrics_mode == 'selected_tree_metrics' and 'dbh' not in self.selected_metrics):
            return 0.0
            
        result = self.dbh_calculator.calculate_dbh(points)
        return result.diameter if result is not None else 0.0
    
    def calculate_crown_base_height(self, points: np.ndarray) -> float:
        """
        Calculate crown base height dynamically by finding significant cluster of leaf points.
        """
        if self.tree_metrics_mode == 'no_tree_metrics' or (
            self.tree_metrics_mode == 'selected_tree_metrics' and 
            'crown_base_height' not in self.selected_metrics and 
            'crown_base_height_absolute' not in self.selected_metrics):
            return 0.0
            
        try:
            # Get leaf and wood points
            leaf_mask = points[:, 3] == 1
            wood_mask = points[:, 3] == 2

            if not np.any(leaf_mask) or not np.any(wood_mask):
                return 0.0

            leaf_points = points[leaf_mask]
            wood_points = points[wood_mask]

            # Get wood base height (lowest wood point)
            wood_base = np.min(wood_points[:, 2])

            # Create vertical windows from wood base up
            z_min = np.min(leaf_points[:, 2])
            z_max = np.max(leaf_points[:, 2])

            # Scan upward in vertical windows until we find enough points
            current_height = wood_base
            while current_height <= z_max:
                # Count leaf points in current window
                window_mask = (leaf_points[:, 2] >= current_height) & \
                            (leaf_points[:, 2] < current_height + self.vertical_window)
                points_in_window = np.sum(window_mask)

                if points_in_window >= self.min_points_threshold:
                    return current_height

                current_height += self.vertical_window/2  # Overlap windows for smoother scanning

            # If no significant cluster found, use traditional method
            return np.min(leaf_points[:, 2]) - wood_base

        except Exception as e:
            warnings.warn(f"Error calculating crown base height: {str(e)}")
            return 0.0
    
    def filter_ground_vegetation(self, points: np.ndarray, max_radius: float = 0.3, min_radius: float = 0.05) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Filter ground vegetation points using circular pattern detection for tree stem.
        """
        try:
            # Get wood points below ground vegetation height
            wood_mask = points[:, 3] == 2
            wood_points = points[wood_mask]
            z_min = np.min(wood_points[:, 2])
            low_points_mask = wood_points[:, 2] < (z_min + self.ground_vegetation_height)
            low_points = wood_points[low_points_mask]

            if len(low_points) < 10:
                return wood_points, np.array([]), {}

            # Project points to 2D
            points_2d = low_points[:, :2]

            # Use RANSAC to fit circle to stem points
            best_inliers = []
            best_center = None
            best_radius = 0
            n_iterations = 50

            for _ in range(n_iterations):
                # Randomly sample 3 points
                sample_idx = np.random.choice(len(points_2d), 3, replace=False)
                sample_points = points_2d[sample_idx]

                # Fit circle to three points
                try:
                    # Calculate circle parameters
                    A = np.vstack([2*sample_points[:,0], 2*sample_points[:,1], np.ones(3)]).T
                    b = sample_points[:,0]**2 + sample_points[:,1]**2
                    x = np.linalg.solve(A, b)
                    center = x[:2]
                    radius = np.sqrt(x[2] + center[0]**2 + center[1]**2)

                    # Check if radius is within expected range
                    if min_radius <= radius <= max_radius:
                        # Count inliers
                        distances = np.sqrt((points_2d[:,0] - center[0])**2 + 
                                         (points_2d[:,1] - center[1])**2)
                        inliers = np.abs(distances - radius) < 0.02  # 2cm tolerance

                        if sum(inliers) > len(best_inliers):
                            best_inliers = inliers
                            best_center = center
                            best_radius = radius

                except np.linalg.LinAlgError:
                    continue
                
            if best_center is None:
                return wood_points, np.array([]), {}

            # Get stem points using final circle parameters
            distances = np.sqrt((points_2d[:,0] - best_center[0])**2 + 
                              (points_2d[:,1] - best_center[1])**2)
            stem_mask = np.abs(distances - best_radius) < 0.05  # 5cm tolerance

            # Split points into stem and ground vegetation
            stem_indices = np.where(low_points_mask)[0][stem_mask]
            vegetation_indices = np.where(low_points_mask)[0][~stem_mask]

            # Combine stem points with wood points above ground vegetation height
            high_points = wood_points[~low_points_mask]
            stem_points = np.vstack((wood_points[stem_indices], high_points)) if len(high_points) > 0 else wood_points[stem_indices]
            ground_vegetation_points = wood_points[vegetation_indices]

            stem_params = {
                'center': best_center,
                'radius': best_radius,
                'points_2d': points_2d,
                'stem_mask': stem_mask
            }

            return stem_points, ground_vegetation_points, stem_params

        except Exception as e:
            warnings.warn(f"Error filtering ground vegetation: {str(e)}")
            return points, np.array([]), {}
    
    def calculate_tree_metrics(self, points: np.ndarray, pca_id: int, tree_id: int) -> TreeMetrics:
        """Calculate comprehensive tree metrics using consistent area calculations."""
        try:
            # If metrics calculation is disabled, return default values
            if self.tree_metrics_mode == 'no_tree_metrics':
                return TreeMetrics(
                    tree_height=0.0,
                    crown_diameter=0.0,
                    crown_base_height=0.0,
                    crown_base_height_absolute=0.0,
                    dbh=0.0,
                    total_leaf_area=0.0,
                    total_wood_area=0.0,
                    total_plant_area=0.0,
                    lai=0.0,
                    wai=0.0,
                    pai=0.0,
                    pca_id=pca_id,
                    tree_id=tree_id
                )
                
            # Ensure points are numeric
            points = points.astype(float)

            wood_mask = points[:, 3] == 2
            leaf_mask = points[:, 3] == 1

            # Check if we have points based on classification override
            if self.point_class_override.get('enabled', False):
                override_value = self.point_class_override.get('value', '')
                if override_value == 'all_wood' and not np.any(wood_mask):
                    raise ValueError("No wood points found despite all-wood override")
                elif override_value == 'all_leaf' and not np.any(leaf_mask):
                    raise ValueError("No leaf points found despite all-leaf override")
            else:
                # Original check when no override is enabled
                if not np.any(wood_mask) and not np.any(leaf_mask):
                    raise ValueError("No wood or leaf points found")

            # Get the available points
            wood_points = points[wood_mask] if np.any(wood_mask) else np.array([])
            leaf_points = points[leaf_mask] if np.any(leaf_mask) else np.array([])

            # Adjust metrics calculation based on available point types
            has_wood = len(wood_points) > 0
            has_leaf = len(leaf_points) > 0

            # Initialize values
            tree_height = 0.0
            crown_diameter = 0.0
            crown_base_height = 0.0
            absolute_cbh = 0.0
            dbh = 0.0
            
            # Calculate tree_height if selected
            if self.tree_metrics_mode == 'all_tree_metrics' or 'tree_height' in self.selected_metrics:
                if has_wood or has_leaf:
                    tree_height = np.max(points[:, 2]) - np.min(points[:, 2])
            
            # Calculate crown_diameter if selected
            if self.tree_metrics_mode == 'all_tree_metrics' or 'crown_diameter' in self.selected_metrics:
                if has_wood or has_leaf:
                    crown_diameter = max(
                        np.max(points[:, 0]) - np.min(points[:, 0]),
                        np.max(points[:, 1]) - np.min(points[:, 1])
                    )
            
            # Calculate crown base heights if selected
            if self.tree_metrics_mode == 'all_tree_metrics' or 'crown_base_height' in self.selected_metrics or 'crown_base_height_absolute' in self.selected_metrics:
                if has_wood:
                    wood_base = np.min(wood_points[:, 2])
                    if has_leaf:
                        crown_base_height = self.calculate_crown_base_height(points)
                    else:
                        # For wood-only points, use a default method
                        crown_base_height = wood_base + 1.3  # Default to 1.3m above base
                    absolute_cbh = crown_base_height - wood_base
                elif has_leaf:
                    # For leaf-only, take the minimum height as base
                    leaf_base = np.min(leaf_points[:, 2])
                    crown_base_height = leaf_base
                    absolute_cbh = 0  # No wood to calculate from
            
            # Calculate DBH only if selected and we have wood points
            if (self.tree_metrics_mode == 'all_tree_metrics' or 'dbh' in self.selected_metrics) and has_wood:
                dbh = self.calculate_dbh(points)

            # Use calculate_area_metrics for consistent calculations
            lai, wai, pai, total_leaf_area, total_wood_area, total_plant_area, _, _, _ = \
                self.calculate_area_metrics(points)

            return TreeMetrics(
                tree_height=tree_height,
                crown_diameter=crown_diameter,
                crown_base_height=crown_base_height,
                crown_base_height_absolute=absolute_cbh,
                dbh=dbh,
                total_leaf_area=total_leaf_area,
                total_wood_area=total_wood_area,
                total_plant_area=total_plant_area,
                lai=lai,
                wai=wai,
                pai=pai,
                pca_id=pca_id,
                tree_id=tree_id
            )

        except Exception as e:
            warnings.warn(f"Error calculating tree metrics: {str(e)}")
            return TreeMetrics(
                tree_height=np.nan,
                crown_diameter=np.nan,
                crown_base_height=np.nan,
                crown_base_height_absolute=np.nan,
                dbh=0.0,
                total_leaf_area=0.0,
                total_wood_area=0.0,
                total_plant_area=0.0,
                lai=0.0,
                wai=0.0,
                pai=0.0,
                pca_id=pca_id,
                tree_id=tree_id
            )

    # Processing methods
    
    # 1. ADD THE NEW TARGET ADJUSTMENT METHOD TO VoxPyAnalyzer CLASS
    def apply_vertical_calibration_target_adjustment(self, points: np.ndarray) -> None:
        """
        Apply vertical calibration target adjustment to achieve target area index values.

        This method uses both explicit target values from configuration and implied targets
        calculated during scaling factor derivation to ensure consistency across all density types.

        Args:
            points: Array of point coordinates and classifications
        """
        if not self.use_vertical_calibration or not self.calibrator:
            return

        if self.z_scale_factor_mode not in ['profile_calibration_with_target', 'profile_calibration_with_target_manual']:
            return

        print(f"\nApplying vertical calibration target adjustment for mode: {self.z_scale_factor_mode}")

        # Get points by type
        leaf_mask = points[:, 3] == 1
        wood_mask = points[:, 3] == 2
        leaf_points = points[leaf_mask]
        wood_points = points[wood_mask]

        # Determine if we have each type of point
        has_leaf_points = len(leaf_points) > 0
        has_wood_points = len(wood_points) > 0
        has_both_types = has_leaf_points and has_wood_points

        # Only create plant_points if both types exist
        if has_both_types:
            plant_points = np.vstack((leaf_points, wood_points))
        elif has_leaf_points:
            plant_points = leaf_points
        elif has_wood_points:
            plant_points = wood_points
        else:
            plant_points = np.array([])

        print("Adjusting base scaling factors to maintain target area index values...")

        # Process each density type
        for density_type in ['lad', 'wad', 'pad']:
            target_key = {'lad': 'lai', 'wad': 'wai', 'pad': 'pai'}[density_type]

            # Check for explicit target first, then implied target
            target_value = self.target_values.get(target_key)
            if target_value is None and self.implied_targets:
                target_value = self.implied_targets.get(target_key)
                if target_value is not None:
                    print(f"Using implied target value for {target_key.upper()}: {target_value:.4f}")

            if target_value is None:
                print(f"No target value (explicit or implied) for {target_key.upper()}, skipping adjustment")
                continue
            
            # Determine if we have vertical scaling factors for this density type
            has_vertical_factors = False
            if self.is_manual_vertical_mode:
                has_vertical_factors = density_type in self.calibrator.manual_scaling_factors
            else:
                has_vertical_factors = density_type in self.vertical_scaling_factors

            if not has_vertical_factors:
                print(f"No vertical scaling factors available for {density_type.upper()}, skipping target adjustment")
                continue
            
            # Get the appropriate point set
            if density_type == 'lad' and has_leaf_points:
                points_subset = leaf_points
            elif density_type == 'wad' and has_wood_points:
                points_subset = wood_points
            elif density_type == 'pad' and has_both_types:
                points_subset = plant_points
            else:
                print(f"No appropriate points available for {density_type.upper()}, skipping adjustment")
                continue
            
            # Calculate what the area index would be with current scaling factor and vertical calibration
            current_scaling_factor = self.scaling_factors[density_type]

            # Calculate test grid with current settings (this will apply vertical calibration)
            test_grid = self.calculate_voxel_grid_for_type(points_subset[:, :3], density_type)

            if len(test_grid.voxel_centers) > 0:
                # Calculate current area index
                test_area = np.sum(test_grid.density_values) * (self.voxel_size ** 3)
                projection_area = self.calculate_projection_area(points_subset)

                if projection_area > 0:
                    current_index = test_area / projection_area

                    print(f"Current {target_key.upper()} with vertical calibration: {current_index:.4f}")
                    print(f"Target {target_key.upper()}: {target_value:.4f}")

                    if current_index > 0:
                        adjustment_factor = target_value / current_index
                        self.scaling_factors[density_type] *= adjustment_factor

                        print(f"Adjusted {density_type.upper()} scaling factor from {current_scaling_factor:.8f} to {self.scaling_factors[density_type]:.8f}")
                        print(f"Adjustment factor: {adjustment_factor:.3f} to achieve target {target_key.upper()}={target_value:.4f}")
                    else:
                        print(f"Warning: Current {target_key.upper()} is zero, cannot adjust scaling factor")
                else:
                    print(f"Warning: Invalid projection area for {density_type.upper()}, cannot adjust scaling factor")
            else:
                print(f"Warning: No voxels generated for {density_type.upper()}, cannot adjust scaling factor")  
    
    def _run_scaling_comparison(self, grids: Dict[str, DensityGrid],
                                output_dir: Path, prefix: str) -> None:
        """Capture calibrated profiles and trigger comparison output."""
        if not self.scaling_comparison.enabled or self.scaling_comparison.mode != 'runtime':
            return

        # Use occupied_only=True to match VoxLAD reference profile averaging
        # (VoxLAD pre-filters density > 0, so its profile is occupied-only)
        for dtype, grid in grids.items():
            if len(grid.voxel_centers) > 0:
                heights, vals = self.calculate_vertical_profile(grid, dtype, occupied_only=True)
                if len(heights) > 0:
                    self.scaling_comparison.capture_calibrated_profile(
                        dtype, VerticalProfile(heights, vals, self.layer_thickness))

        sc_dir = output_dir / "scaling_comparison"
        sc_dir.mkdir(exist_ok=True)
        self.scaling_comparison.save_global_only_grids(sc_dir, prefix)
        self.scaling_comparison.save_comparison_profiles(sc_dir, prefix)
        self.scaling_comparison.generate_plots(sc_dir, prefix)

    # 2. UPDATE process_all_trees METHOD
    def process_all_trees(self, base_dir: Union[str, Path], output_dir: Union[str, Path]) -> None:
        """
        Process all trees in the base directory and save results to CSV files.

        Args:
            base_dir: Base directory containing tree point cloud files
            output_dir: Output directory for results
        """
        # Convert paths to Path objects
        base_dir = Path(base_dir)
        output_dir = Path(output_dir)

        # Initialize log file
        log_file = output_dir / "processing_log.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing started at: {timestamp}\n")
            f.write(f"Mode: all_trees\n")
            f.write(f"VoxPy Version: v7 with vertical profile calibration\n")
            f.write(f"File format: {self.file_format}\n")
            f.write(f"Point class override: {self.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.point_class_override.get('value', 'none')}\n")
            f.write(f"Tree metrics mode: {self.tree_metrics_mode}\n")
            if self.tree_metrics_mode == 'selected_tree_metrics':
                f.write(f"Selected metrics: {', '.join(self.selected_metrics)}\n")
            f.write(f"Vertical calibration: {self.use_vertical_calibration}\n")
            if self.use_vertical_calibration:
                f.write(f"Calibration mode: {self.z_scale_factor_mode}\n")
                if self.calibrator:
                    f.write(f"Calibration models: {len(self.calibrator.calibration_models)}\n")
            f.write(f"{'='*50}\n")

        # Get all tree files (both ASC and LAS)
        tree_files_asc = list(base_dir.glob("*Tree*.asc"))
        tree_files_las = list(base_dir.glob("*Tree*.las"))
        tree_files = tree_files_asc + tree_files_las

        if not tree_files:
            print(f"No tree files found in {base_dir}")
            with open(log_file, 'a') as f:
                f.write("No tree files found in directory\n")
            return

        print(f"Found {len(tree_files)} trees to process ({len(tree_files_asc)} ASC, {len(tree_files_las)} LAS)")

        # Determine scaling factors if not in manual mode or hemiphoto mode
        if not self.is_manual_mode and not self.is_hemiphoto_mode:
            print("\nReading sample data for scaling factor derivation...")
            sample_points = []
            sample_count = min(5, len(tree_files))

            for i in range(sample_count):
                try:
                    points = self.file_handler.read_point_cloud_file(tree_files[i])
                    sample_points.append(points)
                except Exception as e:
                    print(f"Error reading file {tree_files[i]}: {str(e)}")

            if sample_points:
                combined_points = np.vstack(sample_points)
                derived_factors = self.derive_scaling_factors(combined_points)
                self.scaling_factors = derived_factors
            else:
                print("Warning: Could not derive scaling factors, using defaults")
        elif self.is_hemiphoto_mode:
            print("\nUsing scaling factors derived from hemispherical photos")
        else:
            print("\nUsing manually provided scaling factors")

        # CRITICAL FIX: Apply vertical calibration target adjustment regardless of manual mode
        if not self.is_manual_mode and not self.is_hemiphoto_mode and sample_points:
            combined_points = np.vstack(sample_points)
            self.apply_vertical_calibration_target_adjustment(combined_points)
        elif self.is_manual_mode or self.is_hemiphoto_mode:
            # For manual/hemiphoto modes, we need to read sample data specifically for target adjustment
            if self.use_vertical_calibration and self.z_scale_factor_mode in ['profile_calibration_with_target', 'profile_calibration_with_target_manual']:
                print("\nReading sample data for vertical calibration target adjustment...")
                sample_points_for_adjustment = []
                sample_count = min(3, len(tree_files))  # Use fewer samples for adjustment only

                for i in range(sample_count):
                    try:
                        points = self.file_handler.read_point_cloud_file(tree_files[i])
                        sample_points_for_adjustment.append(points)
                    except Exception as e:
                        print(f"Error reading file {tree_files[i]} for target adjustment: {str(e)}")

                if sample_points_for_adjustment:
                    combined_points_for_adjustment = np.vstack(sample_points_for_adjustment)
                    self.apply_vertical_calibration_target_adjustment(combined_points_for_adjustment)

        # Initialize tracking variables
        processed_count = 0
        skipped_count = 0
        failed_count = 0
        start_time = time.time()

        # Process all trees
        for file_path in tree_files:
            try:
                tree_id = file_path.stem.split(' - Tree ')[-1].split('_')[0]
                tree_output = output_dir / f"tree_{tree_id}_results.csv"

                if tree_output.exists():
                    print(f"\nSkipping tree {tree_id} - already processed")
                    with open(log_file, 'a') as f:
                        f.write(f"Tree {tree_id}: Skipped - already processed\n")
                    skipped_count += 1
                    continue
                
                print(f"\nProcessing tree {tree_id} ({processed_count + 1}/{len(tree_files) - skipped_count})")
                print(f"File format: {file_path.suffix}")
                if self.use_vertical_calibration:
                    print(f"Vertical calibration: {self.z_scale_factor_mode}")
                tree_start_time = time.time()

                try:
                    points = self.file_handler.read_point_cloud_file(file_path)
                    if len(points) == 0:
                        raise ValueError("No valid points found")

                    # Process tree and save results
                    self._process_single_tree(points, tree_id, output_dir)

                    processed_count += 1
                    tree_time = time.time() - tree_start_time

                    log_message = f"Tree {tree_id}: Processed successfully in {tree_time:.1f} seconds\n"
                    print(log_message.strip())
                    with open(log_file, 'a') as f:
                        f.write(log_message)

                except Exception as e:
                    failed_count += 1
                    log_message = f"Tree {tree_id}: Failed - {str(e)}\n"
                    print(log_message.strip())
                    with open(log_file, 'a') as f:
                        f.write(log_message)

            except Exception as e:
                failed_count += 1
                log_message = f"Tree {file_path.name}: Error - {str(e)}\n"
                print(log_message.strip())
                with open(log_file, 'a') as f:
                    f.write(log_message)
                continue
            
        # Save vertical calibration data if enabled
        if self.use_vertical_calibration:
            self.file_handler.save_vertical_calibration_data(
                output_dir, "all_trees", 
                self.vertical_scaling_factors,
                self.calibrator.calibration_models if self.calibrator else {}
            )

        # Generate final summary
        total_time = time.time() - start_time
        avg_time = total_time / processed_count if processed_count > 0 else 0

        summary = f"""
    Processing Summary:
    Total trees found: {len(tree_files)}
    Successfully processed: {processed_count}
    Skipped (already processed): {skipped_count}
    Failed: {failed_count}
    Total processing time: {total_time:.1f} seconds
    Average time per tree: {avg_time:.1f} seconds

    Results saved to: {output_dir}
    Vertical Calibration: {'Enabled' if self.use_vertical_calibration else 'Disabled'}
    """
        if self.use_vertical_calibration:
            summary += f"Calibration mode: {self.z_scale_factor_mode}\n"
            if self.calibrator:
                summary += f"Calibration models used: {len(self.calibrator.calibration_models)}\n"

        print(summary)

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(summary)
            f.write(f"{'='*50}\n")

    def _process_single_tree(self, points: np.ndarray, tree_id: str, output_dir: Path) -> None:
        """Process a single tree and save results."""
        # Get basic information
        pca_id = int(pd.Series(points[:, 4]).mode().iloc[0])
        
        # Calculate crown base height
        crown_base_height = self.calculate_crown_base_height(points)
        wood_base = np.min(points[points[:, 3] == 2][:, 2])
        absolute_cbh = crown_base_height - wood_base
        
        print(f"Calculated crown base height (absolute): {absolute_cbh:.2f} m")
        print(f"Calculated crown base height (relative): {crown_base_height:.2f} m")
        
        # Filter ground vegetation
        stem_points, ground_veg_points, stem_params = self.filter_ground_vegetation(points)
        
        # Get points for different components
        leaf_mask = points[:, 3] == 1
        height_mask = points[:, 2] >= crown_base_height
        leaf_points = points[leaf_mask & height_mask]
        wood_points = stem_points[stem_points[:, 2] >= crown_base_height]
        
        # Determine if we have each type of point
        has_leaf_points = len(leaf_points) > 0
        has_wood_points = len(wood_points) > 0
        has_both_types = has_leaf_points and has_wood_points
        
        if has_both_types:
            plant_points = np.vstack((leaf_points, wood_points))
        elif has_leaf_points:
            plant_points = leaf_points
        elif has_wood_points:
            plant_points = wood_points
        else:
            plant_points = np.array([])
        
        print(f"Leaf points (above crown base): {len(leaf_points)}")
        print(f"Wood points (stem only): {len(wood_points)}")
        print(f"Ground vegetation points: {len(ground_veg_points)}")
        print(f"Total plant points: {len(plant_points)}")

        # Set tree z range for height_normalized and boundary_taper modes.
        # Other interpolation methods ignore this value.
        if len(points) > 0:
            self._current_tree_z_range = (float(np.min(points[:, 2])),
                                          float(np.max(points[:, 2])))
        else:
            self._current_tree_z_range = None

        # Calculate area metrics
        lai, wai, pai, total_leaf_area, total_wood_area, total_plant_area, leaf_proj_area, wood_proj_area, plant_proj_area = \
            self.calculate_area_metrics(points)
        
        print(f"\nTree Metrics:")
        print(f"LAI: {lai:.4f}, WAI: {wai:.4f}, PAI: {pai:.4f}")
        
        # Initialize empty density grids
        lad_grid = DensityGrid(
            voxel_centers=np.array([]),
            density_values=np.array([]),
            voxel_point_counts=np.array([]),
            grid_dims=np.array([0, 0, 0]),
            bounds=np.array([[0, 0], [0, 0], [0, 0]])
        )
        
        wad_grid = DensityGrid(
            voxel_centers=np.array([]),
            density_values=np.array([]),
            voxel_point_counts=np.array([]),
            grid_dims=np.array([0, 0, 0]),
            bounds=np.array([[0, 0], [0, 0], [0, 0]])
        )
        
        pad_grid = DensityGrid(
            voxel_centers=np.array([]),
            density_values=np.array([]),
            voxel_point_counts=np.array([]),
            grid_dims=np.array([0, 0, 0]),
            bounds=np.array([[0, 0], [0, 0], [0, 0]])
        )
        
        # Calculate density grids only if corresponding points exist
        if has_leaf_points:
            lad_grid = self.calculate_voxel_grid_for_type(leaf_points[:, :3], 'lad')
            print(f"LAD grid contains {len(lad_grid.voxel_centers)} voxels")
        else:
            print("No leaf points found, LAD grid is empty")
        
        if has_wood_points:
            wad_grid = self.calculate_voxel_grid_for_type(wood_points[:, :3], 'wad')
            print(f"WAD grid contains {len(wad_grid.voxel_centers)} voxels")
        else:
            print("No wood points found, WAD grid is empty")
        
        # Only calculate PAD grid if BOTH leaf AND wood points exist
        if has_both_types:
            pad_grid = self.calculate_voxel_grid_for_type(plant_points[:, :3], 'pad')
            print(f"PAD grid contains {len(pad_grid.voxel_centers)} voxels")
        else:
            print("PAD grid not calculated - requires both leaf and wood points")
        
        # Calculate tree metrics
        tree_metrics = self.calculate_tree_metrics(points, pca_id, int(tree_id))
        
        # Store results
        self.results[tree_id] = {
            'lad_grid': lad_grid,
            'wad_grid': wad_grid,
            'pad_grid': pad_grid,
            'heights': self.calculate_vertical_profile(lad_grid, 'lad')[0],
            'lad_profile': self.calculate_vertical_profile(lad_grid, 'lad')[1],
            'wad_profile': self.calculate_vertical_profile(wad_grid, 'wad')[1],
            'pad_profile': self.calculate_vertical_profile(pad_grid, 'pad')[1],
            'lai': lai,
            'wai': wai,
            'pai': pai,
            'points': points,
            'stem_points': wood_points,
            'ground_vegetation_points': ground_veg_points,
            'stem_params': stem_params,
            'metrics': tree_metrics,
            'crown_base_height': crown_base_height,
            'crown_base_height_absolute': absolute_cbh,
            'leaf_projection_area': leaf_proj_area,
            'wood_projection_area': wood_proj_area,
            'plant_projection_area': plant_proj_area
        }
        
        # Export tree results to CSV (skip individual files if combined-only mode)
        if self.tree_output_mode in ('individual', 'both'):
            csv_data, lad_data, wad_data, pad_data = self._prepare_tree_results_data(tree_id)

            # Save combined file
            df = pd.DataFrame(csv_data)
            df.to_csv(output_dir / f"tree_{tree_id}_results.csv", index=False)
            print(f"Saved {len(csv_data)} density points for tree {tree_id}")

            # Save separate density files
            lad_df = pd.DataFrame(lad_data)
            wad_df = pd.DataFrame(wad_data)
            pad_df = pd.DataFrame(pad_data)

            lad_df.to_csv(output_dir / f"tree_{tree_id}_lad.csv", index=False)
            wad_df.to_csv(output_dir / f"tree_{tree_id}_wad.csv", index=False)
            pad_df.to_csv(output_dir / f"tree_{tree_id}_pad.csv", index=False)

            print(f"Saved {len(lad_data)} LAD points, {len(wad_data)} WAD points, {len(pad_data)} PAD points")
        else:
            print(f"Skipping individual file output for tree {tree_id} (tree_output_mode: {self.tree_output_mode})")

    def _prepare_tree_results_data(self, tree_id: str) -> Tuple[List, List, List, List]:
        """
        Prepare tree density results data for CSV export, with separate data for each density type.
        
        Returns:
            Tuple of (combined_data, lad_data, wad_data, pad_data)
        """
        if tree_id not in self.results:
            raise ValueError(f"No results found for tree {tree_id}")
            
        result = self.results[tree_id]
        metrics = result['metrics']
        
        # Initialize data lists
        combined_data = []
        lad_data = []
        wad_data = []
        pad_data = []
        
        # Get density grids
        lad_grid = result['lad_grid']
        wad_grid = result['wad_grid']
        pad_grid = result['pad_grid']
        
        # Check if grids have any voxels
        has_lad_voxels = len(lad_grid.voxel_centers) > 0
        has_wad_voxels = len(wad_grid.voxel_centers) > 0
        has_pad_voxels = len(pad_grid.voxel_centers) > 0
        
        # Prepare common columns
        common_cols = {
            'lai': metrics.lai,
            'wai': metrics.wai,
            'pai': metrics.pai,
            'total_leaf_area': metrics.total_leaf_area,
            'total_wood_area': metrics.total_wood_area,
            'total_plant_area': metrics.total_plant_area,
            'leaf_projection_area': result['leaf_projection_area'],
            'wood_projection_area': result['wood_projection_area'],
            'plant_projection_area': result['plant_projection_area'],
            'tree_height': metrics.tree_height,
            'crown_diameter': metrics.crown_diameter,
            'crown_base_height_abs': metrics.crown_base_height_absolute,
            'crown_base_height_rel': metrics.crown_base_height,
            'dbh': metrics.dbh,
            'pca_id': metrics.pca_id,
            'tree_id': metrics.tree_id,
            'vertical_calibration': self.use_vertical_calibration,
            'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
        }
        
        # Process LAD data only if there are LAD voxels
        if has_lad_voxels:
            for i in range(len(lad_grid.voxel_centers)):
                if lad_grid.density_values[i] > 0:
                    # Data for combined file
                    row = {
                        'x': lad_grid.voxel_centers[i, 0],
                        'y': lad_grid.voxel_centers[i, 1],
                        'z': lad_grid.voxel_centers[i, 2],
                        'density_type': 'LAD',
                        'density_value': lad_grid.density_values[i],
                        'voxel_points': lad_grid.voxel_point_counts[i],
                        'scaling_factor': self.scaling_factors['lad'],
                        **common_cols
                    }
                    combined_data.append(row)
                    
                    # Data for LAD-specific file
                    lad_row = row.copy()
                    del lad_row['density_type']
                    lad_row['lad'] = lad_row.pop('density_value')
                    lad_data.append(lad_row)
        
        # Process WAD data only if there are WAD voxels
        if has_wad_voxels:
            for i in range(len(wad_grid.voxel_centers)):
                if wad_grid.density_values[i] > 0:
                    # Data for combined file
                    row = {
                        'x': wad_grid.voxel_centers[i, 0],
                        'y': wad_grid.voxel_centers[i, 1],
                        'z': wad_grid.voxel_centers[i, 2],
                        'density_type': 'WAD',
                        'density_value': wad_grid.density_values[i],
                        'voxel_points': wad_grid.voxel_point_counts[i],
                        'scaling_factor': self.scaling_factors['wad'],
                        **common_cols
                    }
                    combined_data.append(row)
                    
                    # Data for WAD-specific file
                    wad_row = row.copy()
                    del wad_row['density_type']
                    wad_row['wad'] = wad_row.pop('density_value')
                    wad_data.append(wad_row)
        
        # Process PAD data only if there are PAD voxels
        if has_pad_voxels:
            for i in range(len(pad_grid.voxel_centers)):
                if pad_grid.density_values[i] > 0:
                    # Data for combined file
                    row = {
                        'x': pad_grid.voxel_centers[i, 0],
                        'y': pad_grid.voxel_centers[i, 1],
                        'z': pad_grid.voxel_centers[i, 2],
                        'density_type': 'PAD',
                        'density_value': pad_grid.density_values[i],
                        'voxel_points': pad_grid.voxel_point_counts[i],
                        'scaling_factor': self.scaling_factors['pad'],
                        **common_cols
                    }
                    combined_data.append(row)
                    
                    # Data for PAD-specific file
                    pad_row = row.copy()
                    del pad_row['density_type']
                    pad_row['pad'] = pad_row.pop('density_value')
                    pad_data.append(pad_row)
                    
        return combined_data, lad_data, wad_data, pad_data

    def _save_combined_tree_output(self, output_dir: Path) -> None:
        """Save all processed trees into a single combined voxel cloud CSV."""
        all_rows = []
        for tree_id in self.results:
            csv_data, _, _, _ = self._prepare_tree_results_data(tree_id)
            all_rows.extend(csv_data)

        if not all_rows:
            print("No tree data to save in combined output")
            return

        df = pd.DataFrame(all_rows)
        output_path = output_dir / "all_trees_combined_density.csv"
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} voxels across {len(self.results)} trees to {output_path}")

        # Also save per-density-type combined files
        for dtype in ['LAD', 'WAD', 'PAD']:
            dtype_df = df[df['density_type'] == dtype]
            if len(dtype_df) > 0:
                dtype_path = output_dir / f"all_trees_combined_{dtype.lower()}.csv"
                dtype_df.to_csv(dtype_path, index=False)
                print(f"Saved {len(dtype_df)} {dtype} voxels to {dtype_path}")

    # 3. UPDATE process_selected_trees METHOD
    def process_selected_trees(self, base_dir: Union[str, Path], 
                             selected_trees: List[str],
                             output_dir: Union[str, Path]) -> None:
        """
        Process selected trees in the base directory with enhanced vertical calibration support.

        Args:
            base_dir: Base directory containing tree point cloud files
            selected_trees: List of tree IDs to process
            output_dir: Output directory for results
        """
        # Convert paths to Path objects
        base_dir = Path(base_dir)
        output_dir = Path(output_dir)

        # Initialize log file
        log_file = output_dir / "processing_log.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing started at: {timestamp}\n")
            f.write(f"Mode: selected_trees\n")
            f.write(f"VoxPy Version: v7 with vertical profile calibration\n")
            f.write(f"Selected trees: {', '.join(str(t) for t in selected_trees)}\n")
            f.write(f"File format: {self.file_format}\n")
            f.write(f"Point class override: {self.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.point_class_override.get('value', 'none')}\n")
            f.write(f"Tree metrics mode: {self.tree_metrics_mode}\n")
            if self.tree_metrics_mode == 'selected_tree_metrics':
                f.write(f"Selected metrics: {', '.join(self.selected_metrics)}\n")
            f.write(f"Vertical calibration: {self.use_vertical_calibration}\n")
            if self.use_vertical_calibration:
                f.write(f"Calibration mode: {self.z_scale_factor_mode}\n")
                if self.calibrator:
                    f.write(f"Calibration models: {len(self.calibrator.calibration_models)}\n")
            f.write(f"{'='*50}\n")

        # Get files for selected trees (both ASC and LAS)
        tree_files = []
        found_trees = []
        missing_trees = []

        for tree_id in selected_trees:
            # Try different filename patterns for tree files
            patterns = [
                f"*Tree {tree_id}.asc", f"*Tree{tree_id}.asc", f"*tree_{tree_id}.asc",
                f"*Tree {tree_id}.las", f"*Tree{tree_id}.las", f"*tree_{tree_id}.las",
                f"*{tree_id}.asc", f"*{tree_id}.las"
            ]

            tree_found = False
            for pattern in patterns:
                matching_files = list(base_dir.glob(pattern))
                if matching_files:
                    tree_files.extend(matching_files)
                    found_trees.append(str(tree_id))
                    tree_found = True
                    break
                
            if not tree_found:
                missing_trees.append(str(tree_id))
                print(f"No file found for tree {tree_id}")
                with open(log_file, 'a') as f:
                    f.write(f"Tree {tree_id}: No file found\n")

        if not tree_files:
            print("No matching tree files found for any selected trees")
            with open(log_file, 'a') as f:
                f.write("No matching tree files found for any selected trees\n")
            return

        print(f"Found {len(tree_files)} tree files for {len(found_trees)} of {len(selected_trees)} selected trees")
        if missing_trees:
            print(f"Missing files for trees: {', '.join(missing_trees)}")

        # Determine scaling factors if not in manual mode or hemiphoto mode
        if not self.is_manual_mode and not self.is_hemiphoto_mode:
            print("\nReading sample data for scaling factor derivation...")
            sample_points = []
            sample_count = min(len(tree_files), 5)  # Use up to 5 trees for samples

            for i in range(sample_count):
                try:
                    points = self.file_handler.read_point_cloud_file(tree_files[i])
                    sample_points.append(points)
                except Exception as e:
                    print(f"Error reading file {tree_files[i]}: {str(e)}")

            if sample_points:
                combined_points = np.vstack(sample_points)
                derived_factors = self.derive_scaling_factors(combined_points)
                self.scaling_factors = derived_factors
            else:
                print("Warning: Could not derive scaling factors, using defaults")
        elif self.is_hemiphoto_mode:
            print("\nUsing scaling factors derived from hemispherical photos")
        else:
            print("\nUsing manually provided scaling factors")

        # CRITICAL FIX: Apply vertical calibration target adjustment regardless of manual mode
        if not self.is_manual_mode and not self.is_hemiphoto_mode and sample_points:
            combined_points = np.vstack(sample_points)
            self.apply_vertical_calibration_target_adjustment(combined_points)
        elif self.is_manual_mode or self.is_hemiphoto_mode:
            # For manual/hemiphoto modes, we need to read sample data specifically for target adjustment
            if self.use_vertical_calibration and self.z_scale_factor_mode in ['profile_calibration_with_target', 'profile_calibration_with_target_manual']:
                print("\nReading sample data for vertical calibration target adjustment...")
                sample_points_for_adjustment = []
                sample_count = min(3, len(tree_files))  # Use fewer samples for adjustment only

                for i in range(sample_count):
                    try:
                        points = self.file_handler.read_point_cloud_file(tree_files[i])
                        sample_points_for_adjustment.append(points)
                    except Exception as e:
                        print(f"Error reading file {tree_files[i]} for target adjustment: {str(e)}")

                if sample_points_for_adjustment:
                    combined_points_for_adjustment = np.vstack(sample_points_for_adjustment)
                    self.apply_vertical_calibration_target_adjustment(combined_points_for_adjustment)

        # Initialize tracking variables
        processed_count = 0
        skipped_count = 0
        failed_count = 0
        start_time = time.time()

        # Process selected trees
        for file_path in tree_files:
            try:
                # Extract tree ID from filename using multiple patterns
                tree_id = None
                stem = file_path.stem

                # Try different extraction patterns
                if ' - Tree ' in stem:
                    tree_id = stem.split(' - Tree ')[-1].split('_')[0]
                elif 'Tree ' in stem:
                    tree_id = stem.split('Tree ')[-1].split('_')[0]
                elif 'tree_' in stem:
                    tree_id = stem.split('tree_')[-1].split('_')[0]
                else:
                    # Try to extract numeric part from filename
                    import re
                    match = re.search(r'\d+', stem)
                    if match:
                        tree_id = match.group()

                if tree_id is None:
                    raise ValueError(f"Could not extract tree ID from filename: {file_path.name}")

                # Check if this tree is in our selected list
                if tree_id not in [str(t) for t in selected_trees]:
                    print(f"Skipping tree {tree_id} - not in selected list")
                    continue
                
                tree_output = output_dir / f"tree_{tree_id}_results.csv"

                # Check if tree has already been processed
                if tree_output.exists():
                    print(f"\nSkipping tree {tree_id} - already processed")
                    with open(log_file, 'a') as f:
                        f.write(f"Tree {tree_id}: Skipped - already processed\n")
                    skipped_count += 1
                    continue
                
                print(f"\nProcessing tree {tree_id} ({processed_count + 1}/{len(found_trees)})")
                print(f"File format: {file_path.suffix}")
                if self.use_vertical_calibration:
                    print(f"Vertical calibration: {self.z_scale_factor_mode}")
                tree_start_time = time.time()

                try:
                    points = self.file_handler.read_point_cloud_file(file_path)
                    if len(points) == 0:
                        raise ValueError("No valid points found")

                    # Process tree and save results
                    self._process_single_tree(points, tree_id, output_dir)

                    processed_count += 1
                    tree_time = time.time() - tree_start_time

                    log_message = f"Tree {tree_id}: Processed successfully in {tree_time:.1f} seconds\n"
                    print(log_message.strip())
                    with open(log_file, 'a') as f:
                        f.write(log_message)

                except Exception as e:
                    failed_count += 1
                    log_message = f"Tree {tree_id}: Failed - {str(e)}\n"
                    print(log_message.strip())
                    with open(log_file, 'a') as f:
                        f.write(log_message)

            except Exception as e:
                failed_count += 1
                log_message = f"Tree {file_path.name}: Error - {str(e)}\n"
                print(log_message.strip())
                with open(log_file, 'a') as f:
                    f.write(log_message)
                continue
            
        # Save vertical calibration data if enabled
        if self.use_vertical_calibration:
            self.file_handler.save_vertical_calibration_data(
                output_dir, "selected_trees", 
                self.vertical_scaling_factors,
                self.calibrator.calibration_models if self.calibrator else {}
            )

        # Generate combined results for all processed selected trees
        if processed_count > 0:
            self._generate_selected_trees_summary(output_dir, found_trees, processed_count, start_time, log_file)

        # Calculate processing statistics
        total_time = time.time() - start_time
        avg_time = total_time / processed_count if processed_count > 0 else 0

        # Generate final summary
        summary = f"""
    Processing Summary:
    Selected trees requested: {len(selected_trees)}
    Tree files found: {len(found_trees)}
    Successfully processed: {processed_count}
    Skipped (already processed): {skipped_count}
    Failed: {failed_count}
    Missing files: {len(missing_trees)}
    Total processing time: {total_time:.1f} seconds
    Average time per tree: {avg_time:.1f} seconds

    Results saved to: {output_dir}
    Vertical Calibration: {'Enabled' if self.use_vertical_calibration else 'Disabled'}
    """
        if self.use_vertical_calibration:
            summary += f"Calibration mode: {self.z_scale_factor_mode}\n"
            if self.calibrator:
                summary += f"Calibration models used: {len(self.calibrator.calibration_models)}\n"

        if missing_trees:
            summary += f"\nMissing files for trees: {', '.join(missing_trees)}\n"

        print(summary)

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(summary)
            f.write(f"{'='*50}\n")
    
    def _generate_selected_trees_summary(self, output_dir: Path, processed_trees: List[str], 
                                       processed_count: int, start_time: float, log_file: Path) -> None:
        """Generate combined summary files for all processed selected trees."""
        try:
            # Collect data from all processed trees
            all_trees_data = []
            all_trees_lad_data = []
            all_trees_wad_data = []
            all_trees_pad_data = []
            
            for tree_id in processed_trees:
                # Check if individual tree files exist
                tree_file = output_dir / f"tree_{tree_id}_results.csv"
                lad_file = output_dir / f"tree_{tree_id}_lad.csv"
                wad_file = output_dir / f"tree_{tree_id}_wad.csv"
                pad_file = output_dir / f"tree_{tree_id}_pad.csv"
                
                try:
                    if tree_file.exists():
                        tree_df = pd.read_csv(tree_file)
                        all_trees_data.append(tree_df)
                    
                    if lad_file.exists():
                        lad_df = pd.read_csv(lad_file)
                        all_trees_lad_data.append(lad_df)
                    
                    if wad_file.exists():
                        wad_df = pd.read_csv(wad_file)
                        all_trees_wad_data.append(wad_df)
                    
                    if pad_file.exists():
                        pad_df = pd.read_csv(pad_file)
                        all_trees_pad_data.append(pad_df)
                        
                except Exception as e:
                    print(f"Warning: Could not read data for tree {tree_id}: {str(e)}")
                    with open(log_file, 'a') as f:
                        f.write(f"Warning: Could not read data for tree {tree_id}: {str(e)}\n")
            
            # Generate combined files if we have data
            if all_trees_data:
                # Combine all tree data
                combined_df = pd.concat(all_trees_data, ignore_index=True)
                
                # Sort by tree_id numerically
                if 'tree_id' in combined_df.columns:
                    combined_df['tree_id'] = pd.to_numeric(combined_df['tree_id'], errors='coerce')
                    combined_df = combined_df.sort_values(['tree_id', 'density_type'])
                
                # Export combined detailed results
                selected_trees_output = output_dir / "selected_trees.csv"
                combined_df.to_csv(selected_trees_output, index=False)
                print(f"Saved combined results for {len(processed_trees)} trees to {selected_trees_output}")
                
                # Export separate density files
                if all_trees_lad_data:
                    combined_lad_df = pd.concat(all_trees_lad_data, ignore_index=True)
                    if 'tree_id' in combined_lad_df.columns:
                        combined_lad_df['tree_id'] = pd.to_numeric(combined_lad_df['tree_id'], errors='coerce')
                        combined_lad_df = combined_lad_df.sort_values('tree_id')
                    combined_lad_df.to_csv(output_dir / "selected_trees_lad.csv", index=False)
                
                if all_trees_wad_data:
                    combined_wad_df = pd.concat(all_trees_wad_data, ignore_index=True)
                    if 'tree_id' in combined_wad_df.columns:
                        combined_wad_df['tree_id'] = pd.to_numeric(combined_wad_df['tree_id'], errors='coerce')
                        combined_wad_df = combined_wad_df.sort_values('tree_id')
                    combined_wad_df.to_csv(output_dir / "selected_trees_wad.csv", index=False)
                
                if all_trees_pad_data:
                    combined_pad_df = pd.concat(all_trees_pad_data, ignore_index=True)
                    if 'tree_id' in combined_pad_df.columns:
                        combined_pad_df['tree_id'] = pd.to_numeric(combined_pad_df['tree_id'], errors='coerce')
                        combined_pad_df = combined_pad_df.sort_values('tree_id')
                    combined_pad_df.to_csv(output_dir / "selected_trees_pad.csv", index=False)
                
                # Calculate summary statistics
                if 'tree_id' in combined_df.columns:
                    summary_df = combined_df.groupby('tree_id').agg({
                        'lai': 'first',
                        'wai': 'first',
                        'pai': 'first',
                        'total_leaf_area': 'first',
                        'total_wood_area': 'first',
                        'total_plant_area': 'first',
                        'leaf_projection_area': 'first',
                        'wood_projection_area': 'first',
                        'plant_projection_area': 'first',
                        'tree_height': 'first',
                        'crown_diameter': 'first',
                        'crown_base_height_abs': 'first',
                        'crown_base_height_rel': 'first',
                        'dbh': 'first',
                        'pca_id': 'first'
                    }).reset_index()
                    
                    # Export summary results
                    summary_output = output_dir / "selected_trees_summary.csv"
                    summary_df.to_csv(summary_output, index=False)
                    print(f"Saved summary metrics to {summary_output}")
                    
                    # Calculate and display aggregate statistics
                    aggregate_stats = {
                        'total_trees': len(summary_df),
                        'mean_lai': summary_df['lai'].mean(),
                        'mean_wai': summary_df['wai'].mean(),
                        'mean_pai': summary_df['pai'].mean(),
                        'mean_tree_height': summary_df['tree_height'].mean(),
                        'mean_crown_diameter': summary_df['crown_diameter'].mean(),
                        'mean_dbh': summary_df['dbh'].mean(),
                        'total_leaf_area': summary_df['total_leaf_area'].sum(),
                        'total_wood_area': summary_df['total_wood_area'].sum(),
                        'total_plant_area': summary_df['total_plant_area'].sum()
                    }
                    
                    print(f"\nAggregate Statistics for Selected Trees:")
                    print(f"Mean LAI: {aggregate_stats['mean_lai']:.3f}")
                    print(f"Mean WAI: {aggregate_stats['mean_wai']:.3f}")
                    print(f"Mean PAI: {aggregate_stats['mean_pai']:.3f}")
                    print(f"Mean Tree Height: {aggregate_stats['mean_tree_height']:.2f} m")
                    print(f"Mean Crown Diameter: {aggregate_stats['mean_crown_diameter']:.2f} m")
                    print(f"Mean DBH: {aggregate_stats['mean_dbh']:.3f} m")
                    print(f"Total Leaf Area: {aggregate_stats['total_leaf_area']:.2f} m²")
                    print(f"Total Wood Area: {aggregate_stats['total_wood_area']:.2f} m²")
                    print(f"Total Plant Area: {aggregate_stats['total_plant_area']:.2f} m²")
                    
                    # Save aggregate statistics
                    agg_stats_df = pd.DataFrame([aggregate_stats])
                    agg_stats_output = output_dir / "selected_trees_aggregate_stats.csv"
                    agg_stats_df.to_csv(agg_stats_output, index=False)
                    print(f"Saved aggregate statistics to {agg_stats_output}")
                
                print(f"Generated combined results files:")
                print(f"  - selected_trees.csv (detailed results)")
                if all_trees_lad_data:
                    print(f"  - selected_trees_lad.csv (LAD data)")
                if all_trees_wad_data:
                    print(f"  - selected_trees_wad.csv (WAD data)")
                if all_trees_pad_data:
                    print(f"  - selected_trees_pad.csv (PAD data)")
                print(f"  - selected_trees_summary.csv (tree metrics)")
                print(f"  - selected_trees_aggregate_stats.csv (aggregate statistics)")
                
            else:
                print("Warning: No tree data available for generating combined summary files")
                with open(log_file, 'a') as f:
                    f.write("Warning: No tree data available for generating combined summary files\n")
                    
        except Exception as e:
            error_message = f"Error creating selected trees summary files: {str(e)}"
            print(error_message)
            with open(log_file, 'a') as f:
                f.write(f"{error_message}\n")

    def process_combined_scans(self, source_path: Union[str, Path], 
                               scan_positions: List[int], 
                               output_prefix: str,
                               output_dir: Optional[Union[str, Path]] = None) -> Optional[ScanMetrics]:
        """Process multiple scan positions as a single combined point cloud with vertical calibration."""
        source_path = Path(source_path)
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True, parents=True)
        else:
            output_dir = source_path

        # Initialize log file
        log_file = output_dir / "processing_log.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing started at: {timestamp}\n")
            f.write(f"Mode: scans\n")
            f.write(f"VoxPy Version: v7 with vertical profile calibration\n")
            f.write(f"Scan positions: {', '.join(map(str, scan_positions))}\n")
            f.write(f"File format: {self.file_format}\n")
            f.write(f"Point class override: {self.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.point_class_override.get('value', 'none')}\n")
            f.write(f"Vertical calibration: {self.use_vertical_calibration}\n")
            if self.use_vertical_calibration:
                f.write(f"Calibration mode: {self.z_scale_factor_mode}\n")
                if self.calibrator:
                    f.write(f"Calibration models: {len(self.calibrator.calibration_models)}\n")
            f.write(f"{'='*50}\n")

        start_time = time.time()

        # Step 1: Load all scan position data
        print(f"\nLoading data from {len(scan_positions)} scan positions...")
        combined_points = []

        for scan_pos in scan_positions:
            # Look for both ASC and LAS files
            pattern_asc = f"*scanpos_{scan_pos}_*.asc"
            pattern_las = f"*scanpos_{scan_pos}_*.las"

            matching_files = list(source_path.glob(pattern_asc)) + list(source_path.glob(pattern_las))

            if not matching_files:
                print(f"No files found for scan position {scan_pos}")
                continue

            for file_path in matching_files:
                try:
                    print(f"Reading {file_path.name}")
                    points = self.file_handler.read_point_cloud_file(file_path)
                    if len(points) > 0:
                        combined_points.append(points)
                except Exception as e:
                    print(f"Error reading scan position {scan_pos} from file {file_path.name}: {str(e)}")

        if not combined_points:
            print("No valid point data found in any scan position")
            with open(log_file, 'a') as f:
                f.write("No valid point data found in any scan position\n")
            return None

        # Combine all points into a single array
        all_points = np.vstack(combined_points)
        print(f"Combined point cloud contains {len(all_points)} points")

        # Determine scaling factors if not in manual mode or hemiphoto mode
        if not self.is_manual_mode and not self.is_hemiphoto_mode:
            print("\nDeriving scaling factors...")
            derived_factors = self.derive_scaling_factors(all_points)
            self.scaling_factors = derived_factors
        elif self.is_hemiphoto_mode:
            print("\nUsing scaling factors derived from hemispherical photos")
        else:
            print("\nUsing manually provided scaling factors")

        # CRITICAL FIX: Apply vertical calibration target adjustment regardless of manual mode
        self.apply_vertical_calibration_target_adjustment(all_points)

        # Pass target/implied area indices to the scaling comparison engine
        if self.scaling_comparison.enabled:
            target_ai = {}
            if self.target_values.get('lai') is not None:
                target_ai['lad'] = self.target_values['lai']
            if self.implied_targets.get('wai') is not None:
                target_ai['wad'] = self.implied_targets['wai']
            elif self.target_values.get('wai') is not None:
                target_ai['wad'] = self.target_values['wai']
            if self.implied_targets.get('pai') is not None:
                target_ai['pad'] = self.implied_targets['pai']
            elif self.target_values.get('pai') is not None:
                target_ai['pad'] = self.target_values['pai']
            self.scaling_comparison.set_target_area_indices(target_ai)

        # Separate points by type
        leaf_mask = all_points[:, 3] == 1
        wood_mask = all_points[:, 3] == 2

        leaf_points = all_points[leaf_mask]
        wood_points = all_points[wood_mask]

        # Determine if we have each type of point
        has_leaf_points = len(leaf_points) > 0
        has_wood_points = len(wood_points) > 0
        has_both_types = has_leaf_points and has_wood_points

        print(f"Found {len(leaf_points)} leaf points and {len(wood_points)} wood points")

        if not has_leaf_points and not has_wood_points:
            print("No leaf or wood points found in the data")
            with open(log_file, 'a') as f:
                f.write("No leaf or wood points found in the data\n")
            return None

        # Calculate density grids
        print("\nCalculating density grids...")

        # Initialize empty grids
        lad_grid = DensityGrid(
            voxel_centers=np.array([]),
            density_values=np.array([]),
            voxel_point_counts=np.array([]),
            grid_dims=np.array([0, 0, 0]),
            bounds=np.array([[0, 0], [0, 0], [0, 0]])
        )

        wad_grid = DensityGrid(
            voxel_centers=np.array([]),
            density_values=np.array([]),
            voxel_point_counts=np.array([]),
            grid_dims=np.array([0, 0, 0]),
            bounds=np.array([[0, 0], [0, 0], [0, 0]])
        )

        pad_grid = DensityGrid(
            voxel_centers=np.array([]),
            density_values=np.array([]),
            voxel_point_counts=np.array([]),
            grid_dims=np.array([0, 0, 0]),
            bounds=np.array([[0, 0], [0, 0], [0, 0]])
        )

        # Calculate grids only if corresponding points exist
        if has_leaf_points:
            lad_grid = self.calculate_voxel_grid_for_type(leaf_points[:, :3], 'lad')
            print(f"LAD grid contains {len(lad_grid.voxel_centers)} voxels")
        else:
            print("No leaf points found, LAD grid is empty")

        if has_wood_points:
            wad_grid = self.calculate_voxel_grid_for_type(wood_points[:, :3], 'wad')
            print(f"WAD grid contains {len(wad_grid.voxel_centers)} voxels")
        else:
            print("No wood points found, WAD grid is empty")

        if has_both_types:
            plant_points = np.vstack((leaf_points, wood_points))
            pad_grid = self.calculate_voxel_grid_for_type(plant_points[:, :3], 'pad')
            print(f"PAD grid contains {len(pad_grid.voxel_centers)} voxels")
        else:
            print("PAD grid not calculated - requires both leaf and wood points")

        # Run scaling comparison if enabled
        self._run_scaling_comparison(
            {'lad': lad_grid, 'wad': wad_grid, 'pad': pad_grid},
            output_dir, output_prefix)

        # Calculate metrics
        print("\nCalculating area metrics...")

        lai, wai, pai, total_leaf_area, total_wood_area, total_plant_area, leaf_proj_area, wood_proj_area, plant_proj_area = \
            self.calculate_area_metrics(all_points)

        processing_time = time.time() - start_time

        # Store results in the class
        self.results['scans'] = {
            'lad_grid': lad_grid,
            'wad_grid': wad_grid,
            'pad_grid': pad_grid,
            'lai': lai,
            'wai': wai,
            'pai': pai,
            'total_leaf_area': total_leaf_area,
            'total_wood_area': total_wood_area,
            'total_plant_area': total_plant_area,
            'leaf_projection_area': leaf_proj_area,
            'wood_projection_area': wood_proj_area,
            'plant_projection_area': plant_proj_area,
        }

        # Get effective scaling factors for reporting
        if self.is_hemiphoto_mode and self.hemiphoto_generator:
            scaling_mode = self.config['hemiphoto'].get('mode', 'global')
            if scaling_mode in ['granular', 'granular_selected']:
                first_key = next(iter(self.individual_scaling_factors.keys()))
                effective_scaling_factors = self.individual_scaling_factors.get(first_key, self.scaling_factors)
                reported_mode = f"hemiphoto_{scaling_mode}_multiple"
            else:
                effective_scaling_factors = self.scaling_factors
                reported_mode = f"hemiphoto_{scaling_mode}"
        else:
            effective_scaling_factors = self.scaling_factors
            reported_mode = self.scaling_mode

        # Create metrics object
        metrics = ScanMetrics(
            total_leaf_area=total_leaf_area,
            total_wood_area=total_wood_area,
            total_plant_area=total_plant_area,
            lai=lai,
            wai=wai,
            pai=pai,
            leaf_projection_area=leaf_proj_area,
            wood_projection_area=wood_proj_area,
            plant_projection_area=plant_proj_area,
            processing_time=processing_time,
            scan_positions=scan_positions,
            scaling_factor_lad=effective_scaling_factors['lad'],
            scaling_factor_wad=effective_scaling_factors['wad'],
            scaling_factor_pad=effective_scaling_factors['pad'],
            scaling_mode=reported_mode
        )

        # Save results
        if output_dir:
            print("\nSaving density grid data...")
            self._save_scan_results(lad_grid, wad_grid, pad_grid, metrics, output_dir, output_prefix)

        # Save vertical calibration data if enabled
        if self.use_vertical_calibration:
            self.file_handler.save_vertical_calibration_data(
                output_dir, "scans", 
                self.vertical_scaling_factors,
                self.calibrator.calibration_models if self.calibrator else {}
            )

        print(f"\nProcessing completed in {processing_time:.2f} seconds")
        print(f"LAI: {lai:.4f}, WAI: {wai:.4f}, PAI: {pai:.4f}")
        print(f"Scaling mode: {reported_mode}")

        # Add results to log file
        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"LAI: {lai:.4f}, WAI: {wai:.4f}, PAI: {pai:.4f}\n")
            f.write(f"Scaling mode: {reported_mode}\n")
            f.write(f"Processing time: {processing_time:.2f} seconds\n")
            f.write(f"Vertical calibration: {self.use_vertical_calibration}\n")
            if self.use_vertical_calibration:
                f.write(f"Calibration mode: {self.z_scale_factor_mode}\n")
            f.write(f"{'='*50}\n")

        return metrics

    def _save_scan_results(self, lad_grid: DensityGrid, wad_grid: DensityGrid, 
                          pad_grid: DensityGrid, metrics: ScanMetrics, 
                          output_dir: Path, output_prefix: str) -> None:
        """Save scan processing results to CSV files."""
        # Check if grids have voxels
        has_lad_voxels = len(lad_grid.voxel_centers) > 0
        has_wad_voxels = len(wad_grid.voxel_centers) > 0
        has_pad_voxels = len(pad_grid.voxel_centers) > 0
        
        # Save LAD file only if there are LAD voxels
        if has_lad_voxels:
            lad_df = pd.DataFrame({
                'x': lad_grid.voxel_centers[:, 0],
                'y': lad_grid.voxel_centers[:, 1],
                'z': lad_grid.voxel_centers[:, 2],
                'lad': lad_grid.density_values,
                'voxel_points': lad_grid.voxel_point_counts,
                'scaling_factor': metrics.scaling_factor_lad,
                'vertical_calibration': self.use_vertical_calibration,
                'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
            })
            lad_df = lad_df[lad_df['lad'] > 0]
            lad_df.to_csv(output_dir / f"{output_prefix}_lad.csv", index=False)
            print(f"Saved {len(lad_df)} LAD points")
        else:
            print("No LAD data to save")
        
        # Save WAD file only if there are WAD voxels
        if has_wad_voxels:
            wad_df = pd.DataFrame({
                'x': wad_grid.voxel_centers[:, 0],
                'y': wad_grid.voxel_centers[:, 1],
                'z': wad_grid.voxel_centers[:, 2],
                'wad': wad_grid.density_values,
                'voxel_points': wad_grid.voxel_point_counts,
                'scaling_factor': metrics.scaling_factor_wad,
                'vertical_calibration': self.use_vertical_calibration,
                'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
            })
            wad_df = wad_df[wad_df['wad'] > 0]
            wad_df.to_csv(output_dir / f"{output_prefix}_wad.csv", index=False)
            print(f"Saved {len(wad_df)} WAD points")
        else:
            print("No WAD data to save")
        
        # Save PAD file only if there are PAD voxels
        if has_pad_voxels:
            pad_df = pd.DataFrame({
                'x': pad_grid.voxel_centers[:, 0],
                'y': pad_grid.voxel_centers[:, 1],
                'z': pad_grid.voxel_centers[:, 2],
                'pad': pad_grid.density_values,
                'voxel_points': pad_grid.voxel_point_counts,
                'scaling_factor': metrics.scaling_factor_pad,
                'vertical_calibration': self.use_vertical_calibration,
                'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
            })
            pad_df = pad_df[pad_df['pad'] > 0]
            pad_df.to_csv(output_dir / f"{output_prefix}_pad.csv", index=False)
            print(f"Saved {len(pad_df)} PAD points")
        else:
            print("No PAD data to save")
        
        # Save combined density with 'density_type' column
        combined_data = []
        
        # Add LAD data to combined only if LAD voxels exist
        if has_lad_voxels:
            for i in range(len(lad_grid.voxel_centers)):
                if lad_grid.density_values[i] > 0:
                    combined_data.append({
                        'x': lad_grid.voxel_centers[i, 0],
                        'y': lad_grid.voxel_centers[i, 1],
                        'z': lad_grid.voxel_centers[i, 2],
                        'density_type': 'LAD',
                        'density_value': lad_grid.density_values[i],
                        'voxel_points': lad_grid.voxel_point_counts[i],
                        'scaling_factor': metrics.scaling_factor_lad,
                        'vertical_calibration': self.use_vertical_calibration,
                        'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
                    })
        
        # Add WAD data to combined only if WAD voxels exist
        if has_wad_voxels:
            for i in range(len(wad_grid.voxel_centers)):
                if wad_grid.density_values[i] > 0:
                    combined_data.append({
                        'x': wad_grid.voxel_centers[i, 0],
                        'y': wad_grid.voxel_centers[i, 1],
                        'z': wad_grid.voxel_centers[i, 2],
                        'density_type': 'WAD',
                        'density_value': wad_grid.density_values[i],
                        'voxel_points': wad_grid.voxel_point_counts[i],
                        'scaling_factor': metrics.scaling_factor_wad,
                        'vertical_calibration': self.use_vertical_calibration,
                        'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
                    })
        
        # Add PAD data to combined only if PAD voxels exist
        if has_pad_voxels:
            for i in range(len(pad_grid.voxel_centers)):
                if pad_grid.density_values[i] > 0:
                    combined_data.append({
                        'x': pad_grid.voxel_centers[i, 0],
                        'y': pad_grid.voxel_centers[i, 1],
                        'z': pad_grid.voxel_centers[i, 2],
                        'density_type': 'PAD',
                        'density_value': pad_grid.density_values[i],
                        'voxel_points': pad_grid.voxel_point_counts[i],
                        'scaling_factor': metrics.scaling_factor_pad,
                        'vertical_calibration': self.use_vertical_calibration,
                        'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
                    })
        
        if combined_data:
            df = pd.DataFrame(combined_data)
            combined_output_path = output_dir / f"{output_prefix}_combined_density.csv"
            df.to_csv(combined_output_path, index=False)
            print(f"Saved {len(df)} combined density voxels to {combined_output_path}")
        else:
            print("No density data to save")
        
        # Save summary metrics
        summary_data = {
            'lai': metrics.lai,
            'wai': metrics.wai,
            'pai': metrics.pai,
            'total_leaf_area': metrics.total_leaf_area,
            'total_wood_area': metrics.total_wood_area,
            'total_plant_area': metrics.total_plant_area,
            'leaf_projection_area': metrics.leaf_projection_area,
            'wood_projection_area': metrics.wood_projection_area,
            'plant_projection_area': metrics.plant_projection_area,
            'scaling_factor_lad': metrics.scaling_factor_lad,
            'scaling_factor_wad': metrics.scaling_factor_wad,
            'scaling_factor_pad': metrics.scaling_factor_pad,
            'scaling_mode': metrics.scaling_mode,
            'processing_time': metrics.processing_time,
            'scan_positions': ','.join(map(str, metrics.scan_positions)),
            'vertical_calibration': self.use_vertical_calibration,
            'calibration_mode': self.z_scale_factor_mode if self.use_vertical_calibration else 'none'
        }
        
        summary_df = pd.DataFrame([summary_data])
        summary_path = output_dir / f"{output_prefix}_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved summary metrics to {summary_path}")

    # 4. UPDATE process_all_trees_from_scans METHOD
    def process_all_trees_from_scans(self, source_path: Union[str, Path],
                                   scan_positions: List[int],
                                   output_dir: Union[str, Path]) -> None:
        """
        Process all trees from scan position files and save results.

        Args:
            source_path: Base directory containing scan files
            scan_positions: List of scan positions to process
            output_dir: Output directory for results
        """
        source_path = Path(source_path)
        output_dir = Path(output_dir)

        # Initialize log file
        log_file = output_dir / "processing_log.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing started at: {timestamp}\n")
            f.write(f"Mode: all_trees_scans\n")
            f.write(f"VoxPy Version: v7 with vertical profile calibration\n")
            f.write(f"Scan positions: {', '.join(map(str, scan_positions))}\n")
            f.write(f"File format: {self.file_format}\n")
            f.write(f"Point class override: {self.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.point_class_override.get('value', 'none')}\n")
            f.write(f"Tree metrics mode: {self.tree_metrics_mode}\n")
            if self.tree_metrics_mode == 'selected_tree_metrics':
                f.write(f"Selected metrics: {', '.join(self.selected_metrics)}\n")
            f.write(f"Vertical calibration: {self.use_vertical_calibration}\n")
            if self.use_vertical_calibration:
                f.write(f"Calibration mode: {self.z_scale_factor_mode}\n")
                if self.calibrator:
                    f.write(f"Calibration models: {len(self.calibrator.calibration_models)}\n")
            f.write(f"{'='*50}\n")

        # Get scan files
        all_points = []
        for scan_pos in scan_positions:
            pattern_asc = f"*scanpos_{scan_pos}_*.asc"
            pattern_las = f"*scanpos_{scan_pos}_*.las"

            matching_files = list(source_path.glob(pattern_asc)) + list(source_path.glob(pattern_las))

            if not matching_files:
                print(f"No files found for scan position {scan_pos}")
                continue

            for file_path in matching_files:
                try:
                    print(f"Reading {file_path.name}")
                    points = self.file_handler.read_point_cloud_file(file_path)
                    if len(points) > 0:
                        all_points.append(points)
                except Exception as e:
                    print(f"Error reading scan position {scan_pos} from file {file_path.name}: {str(e)}")

        if not all_points:
            print("No valid scan data found")
            with open(log_file, 'a') as f:
                f.write("No valid scan data found\n")
            return

        # Combine all scan points
        combined_points = np.vstack(all_points)

        # Extract all tree IDs
        all_tree_ids = np.unique(combined_points[:, 5])  # Tree_ID is column 5

        print(f"Found {len(all_tree_ids)} tree IDs in scan data")
        print(f"Tree IDs: {', '.join(map(str, all_tree_ids))}")

        # Filter out tree IDs <= 0 if any
        valid_tree_ids = all_tree_ids[all_tree_ids > 0]
        if len(valid_tree_ids) < len(all_tree_ids):
            print(f"Filtered out {len(all_tree_ids) - len(valid_tree_ids)} invalid tree IDs <= 0")
            all_tree_ids = valid_tree_ids

        # Determine scaling factors if not in manual mode or hemiphoto mode
        if not self.is_manual_mode and not self.is_hemiphoto_mode:
            print("\nDeriving scaling factors from all scan data...")
            derived_factors = self.derive_scaling_factors(combined_points)
            self.scaling_factors = derived_factors
        elif self.is_hemiphoto_mode:
            print("\nUsing scaling factors derived from hemispherical photos")
        else:
            print("\nUsing manually provided scaling factors")

        # CRITICAL FIX: Apply vertical calibration target adjustment regardless of manual mode
        self.apply_vertical_calibration_target_adjustment(combined_points)

        # Compute shared grid bounds from ALL points so every tree snaps to the same grid
        self._shared_grid_bounds = self._compute_shared_grid_bounds(combined_points[:, :3])
        print(f"Shared grid bounds: X[{self._shared_grid_bounds[0,0]:.3f}, {self._shared_grid_bounds[0,1]:.3f}], "
              f"Y[{self._shared_grid_bounds[1,0]:.3f}, {self._shared_grid_bounds[1,1]:.3f}], "
              f"Z[{self._shared_grid_bounds[2,0]:.3f}, {self._shared_grid_bounds[2,1]:.3f}]")

        # Initialize tracking variables
        processed_count = 0
        failed_count = 0
        start_time = time.time()

        # Process all trees
        for tree_id in all_tree_ids:
            try:
                tree_id = int(tree_id)
                tree_output = output_dir / f"tree_{tree_id}_results.csv"

                # Check if tree has already been processed
                if tree_output.exists():
                    print(f"\nSkipping tree {tree_id} - already processed")
                    with open(log_file, 'a') as f:
                        f.write(f"Tree {tree_id}: Skipped - already processed\n")
                    continue
                
                print(f"\nProcessing tree {tree_id} ({processed_count + 1}/{len(all_tree_ids)})")
                tree_start_time = time.time()

                # Filter points for this tree
                tree_mask = combined_points[:, 5] == tree_id
                tree_points = combined_points[tree_mask]

                if len(tree_points) < 10:
                    raise ValueError(f"Insufficient points ({len(tree_points)}) for tree {tree_id}")

                print(f"Tree {tree_id} has {len(tree_points)} points")

                # Process this tree using the single tree processing method
                self._process_single_tree(tree_points, str(tree_id), output_dir)

                processed_count += 1
                tree_time = time.time() - tree_start_time

                log_message = f"Tree {tree_id}: Processed successfully in {tree_time:.1f} seconds\n"
                print(log_message.strip())
                with open(log_file, 'a') as f:
                    f.write(log_message)

            except Exception as e:
                failed_count += 1
                log_message = f"Tree {tree_id}: Failed - {str(e)}\n"
                print(log_message.strip())
                with open(log_file, 'a') as f:
                    f.write(log_message)

        # Save combined voxel cloud if requested
        if self.tree_output_mode in ('combined', 'both'):
            self._save_combined_tree_output(output_dir)

        # Clear shared grid bounds
        self._shared_grid_bounds = None

        # Save vertical calibration data if enabled
        if self.use_vertical_calibration:
            self.file_handler.save_vertical_calibration_data(
                output_dir, "all_trees_scans",
                self.vertical_scaling_factors,
                self.calibrator.calibration_models if self.calibrator else {}
            )

        # Calculate processing statistics
        total_time = time.time() - start_time
        avg_time = total_time / processed_count if processed_count > 0 else 0

        # Generate final summary
        summary = f"""
    Processing Summary:
    Total trees found: {len(all_tree_ids)}
    Successfully processed: {processed_count}
    Failed: {failed_count}
    Total processing time: {total_time:.1f} seconds
    Average time per tree: {avg_time:.1f} seconds

    Results saved to: {output_dir}
    Vertical Calibration: {'Enabled' if self.use_vertical_calibration else 'Disabled'}
    """
        if self.use_vertical_calibration:
            summary += f"Calibration mode: {self.z_scale_factor_mode}\n"
            if self.calibrator:
                summary += f"Calibration models used: {len(self.calibrator.calibration_models)}\n"

        print(summary)

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(summary)
            f.write(f"{'='*50}\n")

    # 5. UPDATE process_selected_trees_from_scans METHOD
    def process_selected_trees_from_scans(self, source_path: Union[str, Path],
                                        scan_positions: List[int],
                                        selected_trees: List[str],
                                        output_dir: Union[str, Path]) -> None:
        """
        Process selected trees from scan position files and save results.

        Args:
            source_path: Base directory containing scan files
            scan_positions: List of scan positions to process
            selected_trees: List of tree IDs to process
            output_dir: Output directory for results
        """
        source_path = Path(source_path)
        output_dir = Path(output_dir)

        # Convert selected_trees to integers for comparison
        selected_trees = [int(t) for t in selected_trees]

        # Initialize log file
        log_file = output_dir / "processing_log.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing started at: {timestamp}\n")
            f.write(f"Mode: selected_trees_scans\n")
            f.write(f"VoxPy Version: v7 with vertical profile calibration\n")
            f.write(f"Scan positions: {', '.join(map(str, scan_positions))}\n")
            f.write(f"Selected trees: {', '.join(map(str, selected_trees))}\n")
            f.write(f"File format: {self.file_format}\n")
            f.write(f"Point class override: {self.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.point_class_override.get('value', 'none')}\n")
            f.write(f"Tree metrics mode: {self.tree_metrics_mode}\n")
            if self.tree_metrics_mode == 'selected_tree_metrics':
                f.write(f"Selected metrics: {', '.join(self.selected_metrics)}\n")
            f.write(f"Vertical calibration: {self.use_vertical_calibration}\n")
            if self.use_vertical_calibration:
                f.write(f"Calibration mode: {self.z_scale_factor_mode}\n")
                if self.calibrator:
                    f.write(f"Calibration models: {len(self.calibrator.calibration_models)}\n")
            f.write(f"{'='*50}\n")

        # Get scan files
        all_points = []
        for scan_pos in scan_positions:
            pattern_asc = f"*scanpos_{scan_pos}_*.asc"
            pattern_las = f"*scanpos_{scan_pos}_*.las"

            matching_files = list(source_path.glob(pattern_asc)) + list(source_path.glob(pattern_las))

            if not matching_files:
                print(f"No files found for scan position {scan_pos}")
                continue

            for file_path in matching_files:
                try:
                    print(f"Reading {file_path.name}")
                    points = self.file_handler.read_point_cloud_file(file_path)
                    if len(points) > 0:
                        all_points.append(points)
                except Exception as e:
                    print(f"Error reading scan position {scan_pos} from file {file_path.name}: {str(e)}")

        if not all_points:
            print("No valid scan data found")
            with open(log_file, 'a') as f:
                f.write("No valid scan data found\n")
            return

        # Combine all scan points
        combined_points = np.vstack(all_points)

        # Extract all tree IDs
        all_tree_ids = np.unique(combined_points[:, 5])  # Tree_ID is column 5

        print(f"Found {len(all_tree_ids)} tree IDs in scan data")
        print(f"Tree IDs: {', '.join(map(str, all_tree_ids))}")

        # Check which selected trees are present in the data
        selected_trees_present = [t for t in selected_trees if t in all_tree_ids]

        if len(selected_trees_present) == 0:
            print("None of the selected trees were found in the scan data")
            with open(log_file, 'a') as f:
                f.write("None of the selected trees were found in the scan data\n")
            return

        print(f"Found {len(selected_trees_present)} of {len(selected_trees)} selected trees in the scan data")
        print(f"Processing trees: {', '.join(map(str, selected_trees_present))}")

        # Filter combined_points to ONLY the selected trees before any heavy computation.
        # This avoids running derive_scaling_factors and voxelization on the full transect
        # (e.g. 86 trees / 14M points) when only 3 trees are requested.
        total_points_before = len(combined_points)
        selected_mask = np.isin(combined_points[:, 5], selected_trees_present)
        combined_points = combined_points[selected_mask]
        print(f"Filtered to {len(combined_points)} points from selected trees "
              f"(was {total_points_before} from full scan)")

        # Determine scaling factors if not in manual mode or hemiphoto mode
        if not self.is_manual_mode and not self.is_hemiphoto_mode:
            print("\nDeriving scaling factors from selected trees...")
            derived_factors = self.derive_scaling_factors(combined_points)
            self.scaling_factors = derived_factors
        elif self.is_hemiphoto_mode:
            print("\nUsing scaling factors derived from hemispherical photos")
        else:
            print("\nUsing manually provided scaling factors")

        # CRITICAL FIX: Apply vertical calibration target adjustment regardless of manual mode
        self.apply_vertical_calibration_target_adjustment(combined_points)

        # Compute shared grid bounds from the selected trees' combined extent
        self._shared_grid_bounds = self._compute_shared_grid_bounds(combined_points[:, :3])
        print(f"Shared grid bounds ({len(selected_trees_present)} trees, "
              f"{len(combined_points)} points):")
        print(f"  X[{self._shared_grid_bounds[0,0]:.3f}, {self._shared_grid_bounds[0,1]:.3f}], "
              f"Y[{self._shared_grid_bounds[1,0]:.3f}, {self._shared_grid_bounds[1,1]:.3f}], "
              f"Z[{self._shared_grid_bounds[2,0]:.3f}, {self._shared_grid_bounds[2,1]:.3f}]")

        # Initialize tracking variables
        processed_count = 0
        failed_count = 0
        start_time = time.time()

        # Process selected trees
        for tree_id in selected_trees_present:
            try:
                tree_output = output_dir / f"tree_{tree_id}_results.csv"

                # Check if tree has already been processed
                if tree_output.exists():
                    print(f"\nSkipping tree {tree_id} - already processed")
                    with open(log_file, 'a') as f:
                        f.write(f"Tree {tree_id}: Skipped - already processed\n")
                    continue
                
                print(f"\nProcessing tree {tree_id} ({processed_count + 1}/{len(selected_trees_present)})")
                tree_start_time = time.time()

                # Filter points for this tree
                tree_mask = combined_points[:, 5] == tree_id
                tree_points = combined_points[tree_mask]

                if len(tree_points) < 10:
                    raise ValueError(f"Insufficient points ({len(tree_points)}) for tree {tree_id}")

                print(f"Tree {tree_id} has {len(tree_points)} points")

                # Process this tree using the single tree processing method
                self._process_single_tree(tree_points, str(tree_id), output_dir)

                processed_count += 1
                tree_time = time.time() - tree_start_time

                log_message = f"Tree {tree_id}: Processed successfully in {tree_time:.1f} seconds\n"
                print(log_message.strip())
                with open(log_file, 'a') as f:
                    f.write(log_message)

            except Exception as e:
                failed_count += 1
                log_message = f"Tree {tree_id}: Failed - {str(e)}\n"
                print(log_message.strip())
                with open(log_file, 'a') as f:
                    f.write(log_message)

        # Save combined voxel cloud if requested
        if self.tree_output_mode in ('combined', 'both'):
            self._save_combined_tree_output(output_dir)

        # Clear shared grid bounds
        self._shared_grid_bounds = None

        # Save vertical calibration data if enabled
        if self.use_vertical_calibration:
            self.file_handler.save_vertical_calibration_data(
                output_dir, "selected_trees_scans",
                self.vertical_scaling_factors,
                self.calibrator.calibration_models if self.calibrator else {}
            )

        # Calculate processing statistics
        total_time = time.time() - start_time
        avg_time = total_time / processed_count if processed_count > 0 else 0

        # Generate final summary
        summary = f"""
    Processing Summary:
    Selected trees: {len(selected_trees)}
    Trees found in scan data: {len(selected_trees_present)}
    Successfully processed: {processed_count}
    Failed: {failed_count}
    Total processing time: {total_time:.1f} seconds
    Average time per tree: {avg_time:.1f} seconds

    Results saved to: {output_dir}
    Vertical Calibration: {'Enabled' if self.use_vertical_calibration else 'Disabled'}
    """
        if self.use_vertical_calibration:
            summary += f"Calibration mode: {self.z_scale_factor_mode}\n"
            if self.calibrator:
                summary += f"Calibration models used: {len(self.calibrator.calibration_models)}\n"

        print(summary)

        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(summary)
            f.write(f"{'='*50}\n")