"""
Configuration loader and validator for VoxPy v7.

This module handles loading and validating YAML configuration files,
ensuring all required parameters are present and properly formatted.
"""

import yaml
import warnings
from pathlib import Path
from typing import Union, Dict


class VoxPyConfig:
    """Configuration loader and validator for VoxPy v7."""
    
    def __init__(self, config_file: Union[str, Path]):
        """
        Initialize configuration from a YAML file.
        
        Args:
            config_file: Path to configuration YAML file
        """
        self.config_file = Path(config_file)
        if not self.config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_file}")
        
        # Load configuration
        with open(self.config_file, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Validate configuration
        self._validate_config()
    
    def _validate_config(self):
        """Validate the configuration and set defaults if needed."""
        # Check for required top-level sections
        required_sections = ['general', 'io', 'density']
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Missing required configuration section: {section}")

        # Check mode and ensure appropriate sections exist
        mode = self.config['general'].get('mode', 'all_trees')
        valid_modes = ['all_trees', 'selected_trees', 'scans', 'all_trees_scans', 'selected_trees_scans']
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode: {mode}. Must be one of: {', '.join(valid_modes)}")

        # Validate grid_origin_mode if provided
        grid_origin_mode = self.config['general'].get('grid_origin_mode', 'data')
        valid_grid_modes = ['data', 'floor', 'aligned']
        if grid_origin_mode not in valid_grid_modes:
            raise ValueError(f"Invalid grid_origin_mode: {grid_origin_mode}. "
                           f"Must be one of: {', '.join(valid_grid_modes)}")

        # Validate tree_output_mode if provided
        tree_output_mode = self.config['io'].get('tree_output_mode', 'individual')
        valid_tree_output_modes = ['individual', 'combined', 'both']
        if tree_output_mode not in valid_tree_output_modes:
            raise ValueError(f"Invalid tree_output_mode: {tree_output_mode}. "
                           f"Must be one of: {', '.join(valid_tree_output_modes)}")

        # For tree modes, ensure trees section exists
        if mode in ['all_trees', 'selected_trees', 'all_trees_scans', 'selected_trees_scans'] and 'trees' not in self.config:
            raise ValueError(f"Mode '{mode}' requires 'trees' configuration section")

        # For scan-based modes, ensure scans section exists
        if mode in ['scans', 'all_trees_scans', 'selected_trees_scans'] and 'scans' not in self.config:
            raise ValueError(f"Mode '{mode}' requires 'scans' configuration section")

        # Check for required source path
        if 'source_path' not in self.config['io']:
            raise ValueError("Missing required configuration: io.source_path")

        # Validate file_format setting if provided
        file_format = self.config['io'].get('file_format', 'auto')
        if file_format not in ['auto', 'asc', 'las']:
            raise ValueError(f"Invalid file_format: {file_format}. Must be one of: auto, asc, las")

        # Validate point_class_override if provided
        if 'point_class_override' in self.config['io']:
            override_config = self.config['io']['point_class_override']
            if 'value' in override_config and override_config['value'] not in ['all_leaf', 'all_wood']:
                raise ValueError(f"Invalid point_class_override value: {override_config['value']}. "
                               f"Must be one of: all_leaf, all_wood")

        # Validate flexi_columns configuration if provided
        if 'flexi_columns' in self.config:
            flexi_config = self.config['flexi_columns']
            if 'enabled' in flexi_config and flexi_config['enabled']:
                if 'column_structure' not in flexi_config:
                    raise ValueError("When flexi_columns is enabled, 'column_structure' must be specified")

                if 'delimiter' in flexi_config and not isinstance(flexi_config['delimiter'], str):
                    raise ValueError("flexi_columns delimiter must be a string")

                if 'header_rows' in flexi_config and not isinstance(flexi_config['header_rows'], int):
                    raise ValueError("flexi_columns header_rows must be an integer")

                # Verify that required columns are in the column structure
                column_structure = flexi_config.get('column_structure', '').lower()
                missing_columns = []

                if 'x' not in column_structure:
                    missing_columns.append('X')
                if 'y' not in column_structure:
                    missing_columns.append('Y')
                if 'z' not in column_structure:
                    missing_columns.append('Z')
                if 'classification' not in column_structure:
                    missing_columns.append('Classification')
                if 'tree_id' not in column_structure:
                    missing_columns.append('Tree_ID')

                if missing_columns:
                    raise ValueError(f"Missing required columns in flexi_columns structure: {', '.join(missing_columns)}")

        # Validate tree_metrics_mode
        if 'trees' in self.config:
            tree_metrics_mode = self.config['trees'].get('tree_metrics_mode', 'all_tree_metrics')
            if tree_metrics_mode not in ['all_tree_metrics', 'selected_tree_metrics', 'no_tree_metrics']:
                raise ValueError(f"Invalid tree_metrics_mode: {tree_metrics_mode}. "
                               f"Must be one of: all_tree_metrics, selected_tree_metrics, no_tree_metrics")

            # Check if selected metrics are provided when using selected_tree_metrics mode
            if tree_metrics_mode == 'selected_tree_metrics' and 'selected_metrics' not in self.config['trees']:
                warnings.warn("tree_metrics_mode is set to 'selected_tree_metrics' but no metrics specified. "
                            "Using defaults.")

        # Validate hemiphoto configuration if enabled
        if 'hemiphoto' in self.config and self.config['hemiphoto'].get('enabled', False):
            if self.config['density']['scaling_mode'] == 'hemiphoto':
                if 'campos_file' not in self.config['hemiphoto']:
                    raise ValueError("Hemiphoto mode requires 'campos_file' in configuration")

                if 'target_point_cloud' not in self.config['hemiphoto']:
                    raise ValueError("Hemiphoto mode requires 'target_point_cloud' in configuration")

        # Validate vertical profile calibration configuration
        if 'vertical_calibration' in self.config:
            cal_config = self.config['vertical_calibration']

            # Validate z_scale_factor mode
            z_scale_factor = cal_config.get('z_scale_factor', 'original')
            valid_z_modes = ['original', 'profile_calibration_with_target', 'profile_calibration_only',
                           'profile_calibration_with_target_manual', 'profile_calibration_only_manual']
            if z_scale_factor not in valid_z_modes:
                raise ValueError(f"Invalid z_scale_factor mode: {z_scale_factor}. "
                               f"Must be one of: {', '.join(valid_z_modes)}")

            # Validate calibration_mode (multiplicative, additive, or hybrid)
            calibration_mode = cal_config.get('calibration_mode', 'multiplicative')
            valid_calibration_modes = ['multiplicative', 'additive', 'hybrid']
            if calibration_mode not in valid_calibration_modes:
                raise ValueError(f"Invalid calibration_mode: {calibration_mode}. "
                               f"Must be one of: {', '.join(valid_calibration_modes)}")
            
            # Check calibration models if not using original or manual modes
            if z_scale_factor not in ['original', 'profile_calibration_with_target_manual', 'profile_calibration_only_manual']:
                if 'calibration_models' not in cal_config:
                    raise ValueError(f"z_scale_factor mode '{z_scale_factor}' requires 'calibration_models' configuration")
                
                models = cal_config.get('calibration_models', {})
                if not models:
                    raise ValueError("At least one calibration model must be specified for vertical profile calibration")
                
                # Validate each calibration model
                for model_name, model_config in models.items():
                    if 'model_type' not in model_config:
                        raise ValueError(f"Calibration model '{model_name}' missing 'model_type'")
                    
                    model_type = model_config['model_type']
                    valid_model_types = ['amapvox', 'voxlad', 'voxpy']
                    if model_type not in valid_model_types:
                        raise ValueError(f"Invalid model_type '{model_type}' for calibration model '{model_name}'. "
                                       f"Must be one of: {', '.join(valid_model_types)}")
                    
                    # Check for either file_path (old format) or file_paths (new format)
                    if 'file_path' not in model_config and 'file_paths' not in model_config:
                        raise ValueError(f"Calibration model '{model_name}' missing either 'file_path' or 'file_paths'")
                    
                    # If using new file_paths format, validate structure
                    if 'file_paths' in model_config:
                        file_paths = model_config['file_paths']
                        if not isinstance(file_paths, dict):
                            raise ValueError(f"Calibration model '{model_name}' file_paths must be a dictionary")
                        
                        # Check that at least one density type is specified
                        valid_density_types = ['lad', 'wad', 'pad']
                        provided_types = [dt for dt in valid_density_types if dt in file_paths]
                        if not provided_types:
                            raise ValueError(f"Calibration model '{model_name}' file_paths must contain at least one of: {', '.join(valid_density_types)}")
                        
                        # Validate that paths are strings
                        for density_type, file_path in file_paths.items():
                            if density_type not in valid_density_types:
                                raise ValueError(f"Invalid density type '{density_type}' in calibration model '{model_name}'. "
                                               f"Must be one of: {', '.join(valid_density_types)}")
                            if not isinstance(file_path, str):
                                raise ValueError(f"File path for density type '{density_type}' in model '{model_name}' must be a string")
            
            # Validate scaling_comparison sub-config if present
            if 'scaling_comparison' in cal_config:
                sc = cal_config['scaling_comparison']
                sc_mode = sc.get('mode', 'runtime')
                if sc_mode not in ['runtime', 'postprocess']:
                    raise ValueError(f"Invalid scaling_comparison mode: {sc_mode}. Must be one of: runtime, postprocess")
                sc_layout = sc.get('plot_layout', 'grouped')
                if sc_layout not in ['grouped', 'individual']:
                    raise ValueError(f"Invalid scaling_comparison plot_layout: {sc_layout}. Must be one of: grouped, individual")
                sc_dtypes = sc.get('density_types', ['lad', 'wad', 'pad'])
                valid_sc_dtypes = ['lad', 'wad', 'pad']
                for dt in sc_dtypes:
                    if dt not in valid_sc_dtypes:
                        raise ValueError(f"Invalid density_type '{dt}' in scaling_comparison. Must be one of: {', '.join(valid_sc_dtypes)}")
                if sc_mode == 'postprocess' and sc.get('postprocess_source_dir'):
                    pp_dir = Path(sc['postprocess_source_dir'])
                    if not pp_dir.exists():
                        raise ValueError(f"scaling_comparison postprocess_source_dir does not exist: {pp_dir}")

            # Check manual z_scale_factors configuration for manual modes
            if z_scale_factor in ['profile_calibration_with_target_manual', 'profile_calibration_only_manual']:
                if 'manual_z_scale_factors' not in cal_config:
                    raise ValueError(f"z_scale_factor mode '{z_scale_factor}' requires 'manual_z_scale_factors' configuration")
                
                manual_config = cal_config['manual_z_scale_factors']
                if 'file_paths' not in manual_config:
                    raise ValueError("manual_z_scale_factors requires 'file_paths' configuration")
                
                file_paths = manual_config['file_paths']
                if not isinstance(file_paths, dict):
                    raise ValueError("manual_z_scale_factors file_paths must be a dictionary")
                
                # Check that at least one density type is specified
                valid_density_types = ['lad', 'wad', 'pad']
                provided_types = [dt for dt in valid_density_types if dt in file_paths]
                if not provided_types:
                    raise ValueError(f"manual_z_scale_factors file_paths must contain at least one of: {', '.join(valid_density_types)}")
                
                # Validate interpolation method if provided
                interpolation_method = manual_config.get('interpolation_method', 'slope_extrapolation')
                valid_interp_methods = [
                    'last_value',           # Step function, no interpolation
                    'boundary_clamp',       # Linear interp + boundary value clamping
                    'boundary_mean',        # Linear interp + windowed mean at boundary
                    'height_normalized',    # Full-height normalized stretch (per-tree)
                    'slope_extrapolation',  # Linear interp + slope-based extrapolation
                    'boundary_taper',       # Linear interp + cosine taper to 1.0 at tree top (recommended)
                    'stretch',              # Legacy alias for slope_extrapolation
                ]
                if interpolation_method not in valid_interp_methods:
                    raise ValueError(
                        f"Invalid interpolation_method: '{interpolation_method}'. "
                        f"Must be one of: {', '.join(valid_interp_methods)}"
                    )

        # Set defaults for missing values
        self._set_defaults()

    def _set_defaults(self):
        """Set default values for missing configuration items."""
        # General defaults
        self.config['general'].setdefault('voxel_size', 0.25)
        self.config['general'].setdefault('layer_thickness', 0.25)
        self.config['general'].setdefault('enable_plotting', False)
        # Grid origin mode: controls how the voxel grid is anchored to point cloud data.
        #   "data"    — (default) grid origin at min(points) - small buffer (current behaviour)
        #   "floor"   — grid origin at floor(min(points)) per axis (matches VoxLAD v3)
        #   "aligned" — grid origin snapped to nearest voxel_size boundary below data min
        self.config['general'].setdefault('grid_origin_mode', 'data')

        # IO defaults
        self.config['io'].setdefault('output_dir', 'voxpy_results')
        self.config['io'].setdefault('output_prefix', 'voxpy_v7')
        self.config['io'].setdefault('file_format', 'auto')
        self.config['io'].setdefault('tree_output_mode', 'individual')

        # Set defaults for point_class_override
        if 'point_class_override' not in self.config['io']:
            self.config['io']['point_class_override'] = {}
        self.config['io']['point_class_override'].setdefault('enabled', False)
        self.config['io']['point_class_override'].setdefault('value', 'all_leaf')

        # Flexible columns defaults
        if 'flexi_columns' not in self.config:
            self.config['flexi_columns'] = {}
        self.config['flexi_columns'].setdefault('enabled', False)
        self.config['flexi_columns'].setdefault('column_structure', 'X Y Z Classification PCA_ID Tree_ID')
        self.config['flexi_columns'].setdefault('delimiter', ' ')
        self.config['flexi_columns'].setdefault('header_rows', 0)

        # Density defaults
        self.config['density'].setdefault('scaling_mode', 'full_global_default')

        if 'scaling_factors' not in self.config['density']:
            self.config['density']['scaling_factors'] = {}
        self.config['density']['scaling_factors'].setdefault('lad', 0.0005819)
        self.config['density']['scaling_factors'].setdefault('wad', 0.0005819)
        self.config['density']['scaling_factors'].setdefault('pad', 0.0005819)

        # In config.py _set_defaults method, where density defaults are set:
        if 'target_values' not in self.config['density']:
            self.config['density']['target_values'] = {}
        self.config['density']['target_values'].setdefault('lai', None)
        self.config['density']['target_values'].setdefault('wai', None)
        self.config['density']['target_values'].setdefault('pai', 2.0)

        # Note: In global scaling mode, if only one target is provided (e.g., LAI),
        # the system will calculate implied targets for the others to maintain consistency

        self.config['density'].setdefault('max_lad', 100.0)
        self.config['density'].setdefault('max_wad', 100.0)
        self.config['density'].setdefault('max_pad', 200.0)

        # Minimum number of points required in a voxel for it to be included in density
        # calculations. Voxels with fewer points are set to zero density.
        # This prevents sparse voxels (e.g., near canopy edges) from producing unreliable
        # density estimates that can lead to extreme vertical scaling factors.
        # Default is 3 (original behavior). Recommended: 10-30 for noisy point clouds.
        self.config['density'].setdefault('min_voxel_points', 3)
        
        # Vertical calibration defaults - MUST create section first before setting nested defaults
        if 'vertical_calibration' not in self.config:
            self.config['vertical_calibration'] = {}
        self.config['vertical_calibration'].setdefault('z_scale_factor', 'original')
        self.config['vertical_calibration'].setdefault('calibration_models', {})
        # Calibration mode: multiplicative (default), additive, or hybrid
        # - multiplicative: calibrated = raw * scale_factor (original behavior)
        # - additive: calibrated = raw + offset
        # - hybrid: calibrated = raw * scale_factor + offset
        self.config['vertical_calibration'].setdefault('calibration_mode', 'multiplicative')

        # Set scaling_factor_bounds defaults (after vertical_calibration section exists)
        # These bounds limit the vertical scaling factors to prevent extreme values:
        # - lower (0.1): Prevents near-zero scaling that could cause division issues
        # - upper (20.0): Prevents unreasonably high scaling factors in upper canopy
        # Users can override these in their config files for specific use cases
        self.config['vertical_calibration'].setdefault('scaling_factor_bounds', {})
        self.config['vertical_calibration']['scaling_factor_bounds'].setdefault('lower', 0.1)
        self.config['vertical_calibration']['scaling_factor_bounds'].setdefault('upper', 20.0)

        # FIX(fn-1.1b): Minimum occupied voxels per height layer for computing
        # the VoxPy vertical profile used in calibration. Layers with fewer occupied
        # voxels are set to 0 density (skipped during scaling factor calculation).
        # This prevents unreliable density estimates from sparse layers at the top
        # of the canopy from producing extreme scaling factors.
        # Default: 3. Set higher (e.g., 5-10) for very noisy point clouds.
        self.config['vertical_calibration'].setdefault('min_occupied_voxels_per_layer', 3)

        # Diagnostic options for outputting raw (uncalibrated) profiles
        # Used to diagnose whether shape mismatch originates in voxelization or calibration
        self.config['vertical_calibration'].setdefault('output_raw_profile', False)
        
        # Scaling comparison defaults
        if 'scaling_comparison' not in self.config['vertical_calibration']:
            self.config['vertical_calibration']['scaling_comparison'] = {}
        sc_defaults = self.config['vertical_calibration']['scaling_comparison']
        sc_defaults.setdefault('enabled', False)
        sc_defaults.setdefault('mode', 'runtime')
        sc_defaults.setdefault('plot_layout', 'grouped')
        sc_defaults.setdefault('include_reference_model', True)
        sc_defaults.setdefault('density_types', ['lad', 'wad', 'pad'])
        sc_defaults.setdefault('postprocess_source_dir', None)

        # Manual z_scale_factors defaults
        if 'manual_z_scale_factors' not in self.config['vertical_calibration']:
            self.config['vertical_calibration']['manual_z_scale_factors'] = {}
        manual_config = self.config['vertical_calibration']['manual_z_scale_factors']
        manual_config.setdefault('file_paths', {})
        manual_config.setdefault('interpolation_method', 'boundary_taper')
        manual_config.setdefault('extrapolation_window', 5)

        # Trees defaults (if needed)
        mode = self.config['general']['mode']
        if mode in ['all_trees', 'selected_trees', 'all_trees_scans', 'selected_trees_scans']:
            if 'trees' not in self.config:
                self.config['trees'] = {}

            if mode in ['selected_trees', 'selected_trees_scans'] and 'selected_trees' not in self.config['trees']:
                self.config['trees']['selected_trees'] = []
                warnings.warn("No trees specified for 'selected_trees' mode")

            # Set tree metrics mode defaults
            self.config['trees'].setdefault('tree_metrics_mode', 'all_tree_metrics')

            # Set selected metrics defaults if in selected mode
            if self.config['trees']['tree_metrics_mode'] == 'selected_tree_metrics':
                if 'selected_metrics' not in self.config['trees']:
                    self.config['trees']['selected_metrics'] = [
                        'tree_height', 'crown_diameter', 'crown_base_height', 
                        'dbh', 'lai', 'wai', 'pai'
                    ]

            # Set other tree defaults
            self.config['trees'].setdefault('ground_vegetation_height', 0.5)
            self.config['trees'].setdefault('min_points_threshold', 1000)
            self.config['trees'].setdefault('vertical_window', 0.3)

            if 'dbh' not in self.config['trees']:
                self.config['trees']['dbh'] = {}
            self.config['trees']['dbh'].setdefault('height', 1.3)
            self.config['trees']['dbh'].setdefault('window_size', 0.1)
            self.config['trees']['dbh'].setdefault('min_points', 10)
            self.config['trees']['dbh'].setdefault('min_diameter', 0.03)
            self.config['trees']['dbh'].setdefault('max_diameter', 0.3)
            self.config['trees']['dbh'].setdefault('ransac_iterations', 100)

        # Scans defaults (if needed)
        if mode in ['scans', 'all_trees_scans', 'selected_trees_scans']:
            if 'scans' not in self.config:
                self.config['scans'] = {}

            if 'scan_positions' not in self.config['scans']:
                self.config['scans']['scan_positions'] = []
                warnings.warn("No scan positions specified for scan-based mode")

        # Hemiphoto defaults
        if 'hemiphoto' in self.config:
            self.config['hemiphoto'].setdefault('enabled', False)
            self.config['hemiphoto'].setdefault('fov_angle', 120.0)
            self.config['hemiphoto'].setdefault('cone_height', 25.0)
            self.config['hemiphoto'].setdefault('mode', 'global')
            self.config['hemiphoto'].setdefault('selected_campos', [])
            self.config['hemiphoto'].setdefault('enable_plotting', False)
            self.config['hemiphoto'].setdefault('plot_campos', [])
            self.config['hemiphoto'].setdefault('color_by', 'rgb')
            self.config['hemiphoto'].setdefault('output_dir', 'hemiphoto_output')
            self.config['hemiphoto'].setdefault('use_derived_scaling', True)
            # New parameters
            self.config['hemiphoto'].setdefault('view_direction', 'bottom-up')
            self.config['hemiphoto'].setdefault('point_size', 2)
            self.config['hemiphoto'].setdefault('leaf_color', 'green')
            self.config['hemiphoto'].setdefault('wood_color', 'brown')
            self.config['hemiphoto'].setdefault('plot_rings', 6)
            self.config['hemiphoto'].setdefault('plot_segments', 8)
            self.config['hemiphoto'].setdefault('ring_color', 'yellow')
            self.config['hemiphoto'].setdefault('segment_color', 'gray')
    
    def get_config(self) -> Dict:
        """Get the full validated configuration dictionary."""
        return self.config