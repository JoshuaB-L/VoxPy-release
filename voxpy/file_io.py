"""
File I/O utilities for VoxPy v7.

This module handles reading and writing various file formats,
including point cloud files (ASC, LAS) and output data files (CSV).
Enhanced with density-specific vertical calibration support.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, List, Dict, Any, Tuple, Optional
import warnings

# Add import for laspy library with conditional import
try:
    import laspy
except ImportError:
    laspy = None

from .data_models import DensityGrid, TreeMetrics, ScanMetrics


class FileIOHandler:
    """Handler for file input/output operations."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize file I/O handler.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.file_format = config['io'].get('file_format', 'auto')
        self.point_class_override = config['io'].get('point_class_override', {})
        self.flexi_columns = config.get('flexi_columns', {})
        self.mode = config['general']['mode']
    
    def read_asc_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """Read ASC file with flexible column structure support."""
        try:
            file_path = Path(file_path)
            flexi_enabled = self.flexi_columns.get('enabled', False)

            if flexi_enabled:
                return self._read_asc_flexible(file_path)
            else:
                return self._read_asc_standard(file_path)

        except Exception as e:
            raise ValueError(f"Error reading ASC file {file_path}: {str(e)}")
    
    def _read_asc_flexible(self, file_path: Path) -> np.ndarray:
        """Read ASC file using flexible column structure."""
        column_structure = self.flexi_columns['column_structure']
        delimiter = self.flexi_columns['delimiter']
        header_rows = self.flexi_columns.get('header_rows', 0)

        # Parse the column structure (lowercase for case insensitivity)
        column_names = [col.strip().lower() for col in column_structure.split(delimiter)]

        # Check for required columns
        required_cols = ['x', 'y', 'z', 'classification', 'tree_id']
        missing_cols = [col for col in required_cols if not any(name in col for name in column_names)]

        if missing_cols:
            raise ValueError(f"Missing required columns in column_structure: {', '.join(missing_cols)}")

        # Identify column indices for required fields
        x_idx = next((i for i, col in enumerate(column_names) if 'x' == col.lower()), None)
        y_idx = next((i for i, col in enumerate(column_names) if 'y' == col.lower()), None)
        z_idx = next((i for i, col in enumerate(column_names) if 'z' == col.lower()), None)
        class_idx = next((i for i, col in enumerate(column_names) if 'classification' in col.lower()), None)
        tree_id_idx = next((i for i, col in enumerate(column_names) if 'tree_id' in col.lower()), None)
        pca_id_idx = next((i for i, col in enumerate(column_names) if 'pca_id' in col.lower()), None)

        # Read the file with all columns as string initially
        df = pd.read_csv(file_path, 
                       delimiter=delimiter, 
                       header=None if header_rows == 0 else list(range(header_rows)),
                       skiprows=header_rows, 
                       low_memory=False)

        # Check if we have enough columns
        if len(df.columns) < max(x_idx, y_idx, z_idx, class_idx, tree_id_idx) + 1:
            raise ValueError(f"Input file has fewer columns ({len(df.columns)}) than specified in column_structure")

        # Create a new DataFrame with standard column order
        standard_df = pd.DataFrame()
        standard_df['X'] = df.iloc[:, x_idx].astype('float64')
        standard_df['Y'] = df.iloc[:, y_idx].astype('float64')
        standard_df['Z'] = df.iloc[:, z_idx].astype('float64')

        # Handle Classification column
        standard_df['Classification'] = df.iloc[:, class_idx]
        standard_df['Classification'] = pd.to_numeric(standard_df['Classification'], errors='coerce').fillna(0).astype('int32')

        # Handle Tree_ID column
        standard_df['Tree_ID'] = df.iloc[:, tree_id_idx]
        standard_df['Tree_ID'] = pd.to_numeric(standard_df['Tree_ID'], errors='coerce').fillna(0).astype('int32')

        # Handle PCA_ID column - use Tree_ID if not available
        if pca_id_idx is not None:
            standard_df['PCA_ID'] = df.iloc[:, pca_id_idx]
            standard_df['PCA_ID'] = pd.to_numeric(standard_df['PCA_ID'], errors='coerce').fillna(0).astype('int32')
        else:
            standard_df['PCA_ID'] = standard_df['Tree_ID']

        # Apply point classification override if enabled
        self._apply_classification_override(standard_df)

        # Count missing values
        missing_counts = {col: standard_df[col].isna().sum() for col in standard_df.columns}
        for col, count in missing_counts.items():
            if count > 0:
                print(f"Found {count} NA values in {col} column")

        # Report column mapping
        print("Column mapping from input file to standard format:")
        print(f"X: column {x_idx+1}")
        print(f"Y: column {y_idx+1}")
        print(f"Z: column {z_idx+1}")
        print(f"Classification: column {class_idx+1}")
        print(f"Tree_ID: column {tree_id_idx+1}")
        if pca_id_idx is not None:
            print(f"PCA_ID: column {pca_id_idx+1}")
        else:
            print("PCA_ID: derived from Tree_ID")

        # If we're in *_trees_scans mode, print unique Tree_ID values
        if self.mode in ['all_trees_scans', 'selected_trees_scans']:
            unique_tree_ids = sorted(standard_df['Tree_ID'].unique())
            total_trees = len(unique_tree_ids)
            print(f"Found {total_trees} unique Tree_ID values in file: {file_path.name}")
            print(f"Tree_IDs: {', '.join(map(str, unique_tree_ids))}")

        return standard_df.values
    
    def _read_asc_standard(self, file_path: Path) -> np.ndarray:
        """Read ASC file using standard format."""
        # First check if file has a header
        with open(file_path, 'r') as f:
            first_line = f.readline().strip()
            has_header = not all(item.replace('.', '').replace('-', '').isdigit() 
                               for item in first_line.split())

        # Read the file with appropriate parameters, using float64 for all columns initially
        # to properly handle NA values
        dtypes = {
            'X': 'float64',
            'Y': 'float64',
            'Z': 'float64',
            'Classification': 'float64',  # Using float64 to handle NA values
            'PCA_ID': 'float64',          # Using float64 to handle NA values
            'Tree_ID': 'float64'          # Using float64 to handle NA values
        }

        # First try reading with all 6 columns (X Y Z Classification PCA_ID Tree_ID)
        try:
            columns = ['X', 'Y', 'Z', 'Classification', 'PCA_ID', 'Tree_ID']
            df = pd.read_csv(file_path, 
                           delimiter=' ', 
                           names=columns,
                           dtype=dtypes,
                           skiprows=1 if has_header else 0,
                           low_memory=False)
            has_all_columns = True
        except Exception as e:
            # If that fails, try with 5 columns (X Y Z Classification Tree_ID)
            try:
                columns = ['X', 'Y', 'Z', 'Classification', 'Tree_ID']
                df = pd.read_csv(file_path, 
                               delimiter=' ', 
                               names=columns,
                               dtype=dtypes,
                               skiprows=1 if has_header else 0,
                               low_memory=False)
                has_all_columns = False
            except Exception as e2:
                raise ValueError(f"Failed to read ASC file: {str(e2)}")

        # Verify we have data
        if len(df) == 0:
            raise ValueError("File contains no data")

        # Report NA values in each column
        missing_counts = {}
        for col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                missing_counts[col] = missing_count
                print(f"Found {missing_count} NA values in {col} column")

        # Fill NA values with defaults
        df['Classification'].fillna(0, inplace=True)  # Default unknown classification to 0

        if has_all_columns:
            df['PCA_ID'].fillna(0, inplace=True)      # Default unknown PCA_ID to 0

            # If Tree_ID is missing but PCA_ID is present, use PCA_ID as Tree_ID
            tree_id_missing = df['Tree_ID'].isna()
            if tree_id_missing.any():
                df.loc[tree_id_missing, 'Tree_ID'] = df.loc[tree_id_missing, 'PCA_ID']
                print(f"Filled {tree_id_missing.sum()} missing Tree_ID values with PCA_ID values")

        df['Tree_ID'].fillna(0, inplace=True)        # Default unknown Tree_ID to 0

        # Convert float columns to integers
        df['Classification'] = df['Classification'].astype('int32')
        if has_all_columns:
            df['PCA_ID'] = df['PCA_ID'].astype('int32')
        df['Tree_ID'] = df['Tree_ID'].astype('int32')

        # Apply point classification override if enabled
        self._apply_classification_override(df)

        # If we're in *_trees_scans mode, print unique Tree_ID values
        if self.mode in ['all_trees_scans', 'selected_trees_scans']:
            unique_tree_ids = sorted(df['Tree_ID'].unique())
            total_trees = len(unique_tree_ids)
            print(f"Found {total_trees} unique Tree_ID values in file: {file_path.name}")
            print(f"Tree_IDs: {', '.join(map(str, unique_tree_ids))}")

        # If we don't have all columns, add a PCA_ID column that's identical to Tree_ID for compatibility
        if not has_all_columns:
            df['PCA_ID'] = df['Tree_ID']
            # Reorder columns to match expected format
            df = df[['X', 'Y', 'Z', 'Classification', 'PCA_ID', 'Tree_ID']]

        return df.values
    
    def read_las_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """Read LAS file with point cloud data with flexible column structure support."""
        if laspy is None:
            raise ImportError("laspy library is required to read LAS files. Install it with 'pip install laspy'")
    
        try:
            file_path = Path(file_path)
            
            # Read LAS file
            with laspy.open(file_path) as f:
                las = f.read()
                
                # Extract x, y, z coordinates
                x = las.x
                y = las.y
                z = las.z
                
                # Initialize arrays for required attributes
                classification = None
                tree_id = None
                pca_id = None
                
                # Get flexi_columns configuration
                flexi_enabled = self.flexi_columns.get('enabled', False)
                
                if flexi_enabled:
                    # Use the flexible column structure to map fields
                    column_structure = self.flexi_columns['column_structure'].lower()
                    
                    # Identify attribute fields in LAS file for classification and IDs
                    if hasattr(las, 'classification') and 'classification' in column_structure:
                        classification = las.classification
                    
                    # Check if tree_id is stored in a special field
                    if hasattr(las, 'user_data') and 'tree_id' in column_structure:
                        tree_id = las.user_data
                    
                    # Check if pca_id is stored in a special field
                    if hasattr(las, 'point_source_id') and 'pca_id' in column_structure:
                        pca_id = las.point_source_id
                        
                    # Handle special fields - point_source_id can be tree_id if specified
                    if tree_id is None and hasattr(las, 'point_source_id') and 'tree_id' in column_structure:
                        tree_id = las.point_source_id
                        
                    # Print column mapping information
                    print("LAS file attribute mapping:")
                    print(f"X, Y, Z: Used standard coordinates")
                    print(f"Classification: {'Used classification field' if classification is not None else 'Not found, using default'}")
                    print(f"Tree_ID: {'Used mapped field' if tree_id is not None else 'Not found, using default'}")
                    print(f"PCA_ID: {'Used mapped field' if pca_id is not None else 'Derived from Tree_ID'}")
                else:
                    # Use standard attribute mapping
                    if hasattr(las, 'classification'):
                        classification = las.classification
                    
                    if hasattr(las, 'user_data'):
                        tree_id = las.user_data
                        
                    if hasattr(las, 'point_source_id'):
                        pca_id = las.point_source_id
                
                # Set defaults if fields not found
                if classification is None:
                    # Default to leaf (1) if classification is not available
                    classification = np.ones(len(x), dtype=np.int32)
                    
                if tree_id is None and pca_id is not None:
                    # Use point_source_id for tree_id if available
                    tree_id = pca_id
                elif tree_id is None:
                    # Default to zero if no ID found
                    tree_id = np.zeros(len(x), dtype=np.int32)
                    
                if pca_id is None:
                    # Use tree_id for pca_id if not found
                    pca_id = tree_id.copy()
                
                # Apply point classification override if enabled
                if self.point_class_override.get('enabled', False):
                    override_value = self.point_class_override.get('value', 'all_leaf')
                    if override_value == 'all_leaf':
                        classification = np.ones(len(x), dtype=np.int32)
                        print(f"Applied point classification override: all points classified as leaf (1)")
                    elif override_value == 'all_wood':
                        classification = np.ones(len(x), dtype=np.int32) * 2
                        print(f"Applied point classification override: all points classified as wood (2)")
                
                # Combine into a single array with the standard structure
                points_array = np.column_stack((
                    x, y, z, 
                    classification,
                    pca_id, 
                    tree_id
                ))
                
                # If we're in *_trees_scans mode, print unique Tree_ID values
                if self.mode in ['all_trees_scans', 'selected_trees_scans']:
                    unique_tree_ids = sorted(np.unique(tree_id))
                    total_trees = len(unique_tree_ids)
                    print(f"Found {total_trees} unique Tree_ID values in file: {file_path.name}")
                    print(f"Tree_IDs: {', '.join(map(str, unique_tree_ids))}")
                
                print(f"Successfully read {len(points_array)} points from {file_path}")
                return points_array
                
        except Exception as e:
            raise ValueError(f"Error reading LAS file {file_path}: {str(e)}")
    
    def _apply_classification_override(self, df: pd.DataFrame) -> None:
        """Apply point classification override if enabled."""
        if self.point_class_override.get('enabled', False):
            override_value = self.point_class_override.get('value', 'all_leaf')
            if override_value == 'all_leaf':
                df['Classification'] = 1
                print(f"Applied point classification override: all points classified as leaf (1)")
            elif override_value == 'all_wood':
                df['Classification'] = 2
                print(f"Applied point classification override: all points classified as wood (2)")
    
    def read_point_cloud_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """Read point cloud file, automatically detecting format based on extension."""
        file_path = Path(file_path)
        
        # Get file format from config, default to 'auto'
        file_format = self.file_format
        
        if file_format == 'auto':
            # Auto-detect based on file extension
            extension = file_path.suffix.lower()
            if extension == '.las':
                return self.read_las_file(file_path)
            elif extension == '.asc':
                return self.read_asc_file(file_path)
            else:
                raise ValueError(f"Unsupported file extension: {extension}. Supported formats are .asc and .las")
        elif file_format == 'las':
            return self.read_las_file(file_path)
        elif file_format == 'asc':
            return self.read_asc_file(file_path)
        else:
            raise ValueError(f"Invalid file_format in configuration: {file_format}")
    
    def save_density_grid(self, grid: DensityGrid, density_type: str, output_dir: Path, filename: str) -> None:
        """Save density grid to CSV file."""
        if len(grid.voxel_centers) == 0:
            print(f"No {density_type} data to save")
            return
            
        # Create DataFrame
        df = pd.DataFrame({
            'x': grid.voxel_centers[:, 0],
            'y': grid.voxel_centers[:, 1],
            'z': grid.voxel_centers[:, 2],
            density_type.lower(): grid.density_values,
            'voxel_points': grid.voxel_point_counts
        })
        
        # Filter non-zero values
        df = df[df[density_type.lower()] > 0]
        
        # Save to CSV
        output_path = output_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} {density_type} voxels to {output_path}")
    
    def save_combined_density(self, lad_grid: DensityGrid, wad_grid: DensityGrid, 
                          pad_grid: DensityGrid, output_dir: Path, filename: str) -> None:
        """Save all density types to a single CSV file."""
        combined_data = []
        
        # Check if grids have voxels
        has_lad_voxels = len(lad_grid.voxel_centers) > 0
        has_wad_voxels = len(wad_grid.voxel_centers) > 0
        has_pad_voxels = len(pad_grid.voxel_centers) > 0
        
        # Add LAD data
        if has_lad_voxels:
            for i in range(len(lad_grid.voxel_centers)):
                if lad_grid.density_values[i] > 0:
                    combined_data.append({
                        'x': lad_grid.voxel_centers[i, 0],
                        'y': lad_grid.voxel_centers[i, 1],
                        'z': lad_grid.voxel_centers[i, 2],
                        'density_type': 'LAD',
                        'density_value': lad_grid.density_values[i],
                        'voxel_points': lad_grid.voxel_point_counts[i]
                    })
        
        # Add WAD data
        if has_wad_voxels:
            for i in range(len(wad_grid.voxel_centers)):
                if wad_grid.density_values[i] > 0:
                    combined_data.append({
                        'x': wad_grid.voxel_centers[i, 0],
                        'y': wad_grid.voxel_centers[i, 1],
                        'z': wad_grid.voxel_centers[i, 2],
                        'density_type': 'WAD',
                        'density_value': wad_grid.density_values[i],
                        'voxel_points': wad_grid.voxel_point_counts[i]
                    })
        
        # Add PAD data
        if has_pad_voxels:
            for i in range(len(pad_grid.voxel_centers)):
                if pad_grid.density_values[i] > 0:
                    combined_data.append({
                        'x': pad_grid.voxel_centers[i, 0],
                        'y': pad_grid.voxel_centers[i, 1],
                        'z': pad_grid.voxel_centers[i, 2],
                        'density_type': 'PAD',
                        'density_value': pad_grid.density_values[i],
                        'voxel_points': pad_grid.voxel_point_counts[i]
                    })
        
        if not combined_data:
            print("No density data to save")
            return
            
        # Create and save DataFrame
        df = pd.DataFrame(combined_data)
        output_path = output_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} density voxels to {output_path}")
    
    def save_summary_metrics(self, metrics: Union[ScanMetrics, Dict], output_dir: Path, filename: str) -> None:
        """Save summary metrics to CSV file."""
        if isinstance(metrics, ScanMetrics):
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
                'scaling_mode': metrics.scaling_mode
            }
        else:
            # Assume metrics is a dictionary
            summary_data = metrics
        
        df = pd.DataFrame([summary_data])
        output_path = output_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Saved summary metrics to {output_path}")
    
    def save_vertical_calibration_data(self, output_dir: Path, prefix: str, 
                                     vertical_scaling_factors: Dict, 
                                     calibration_models: Dict) -> None:
        """Save enhanced vertical calibration data with density-specific model support."""
        print(f"\nSaving enhanced vertical calibration data...")
        
        # Create calibration subdirectory
        cal_dir = output_dir / "vertical_calibration"
        cal_dir.mkdir(exist_ok=True)
        
        # Save vertical scaling factors for each density type
        if vertical_scaling_factors:
            for density_type, height_factors in vertical_scaling_factors.items():
                if height_factors:
                    # Create DataFrame with height and scaling factor
                    heights = list(height_factors.keys())
                    factors = list(height_factors.values())
                    
                    df = pd.DataFrame({
                        'height_m': heights,
                        'scaling_factor': factors
                    })
                    
                    # Sort by height
                    df = df.sort_values('height_m')
                    
                    # Add statistical summary
                    df_stats = pd.DataFrame({
                        'statistic': ['min', 'max', 'mean', 'median', 'std'],
                        'value': [
                            df['scaling_factor'].min(),
                            df['scaling_factor'].max(),
                            df['scaling_factor'].mean(),
                            df['scaling_factor'].median(),
                            df['scaling_factor'].std()
                        ]
                    })
                    
                    # Save scaling factors
                    factor_file = cal_dir / f"{prefix}_{density_type}_vertical_scaling_factors.csv"
                    df.to_csv(factor_file, index=False)
                    print(f"Saved {density_type.upper()} vertical scaling factors: {factor_file}")
                    
                    # Save statistics
                    stats_file = cal_dir / f"{prefix}_{density_type}_scaling_statistics.csv"
                    df_stats.to_csv(stats_file, index=False)
                    print(f"Saved {density_type.upper()} scaling statistics: {stats_file}")
        
        # Save enhanced calibration model information with density-specific details
        if calibration_models:
            cal_info_data = []
            density_model_mapping = {'lad': [], 'wad': [], 'pad': []}
            
            for model_name, model in calibration_models.items():
                # Determine which density type this model is for
                density_type = 'unknown'
                if '_lad' in model_name:
                    density_type = 'lad'
                    density_model_mapping['lad'].append(model_name)
                elif '_wad' in model_name:
                    density_type = 'wad'
                    density_model_mapping['wad'].append(model_name)
                elif '_pad' in model_name:
                    density_type = 'pad'
                    density_model_mapping['pad'].append(model_name)
                else:
                    # Legacy model that applies to all density types
                    for dt in ['lad', 'wad', 'pad']:
                        density_model_mapping[dt].append(model_name)
                
                cal_info_data.append({
                    'model_name': model_name,
                    'density_type': density_type,
                    'file_path': model.file_path,
                    'voxel_count': len(model.data),
                    'height_min': model.vertical_profile.heights.min() if len(model.vertical_profile.heights) > 0 else 0,
                    'height_max': model.vertical_profile.heights.max() if len(model.vertical_profile.heights) > 0 else 0,
                    'density_min': model.vertical_profile.density_values.min() if len(model.vertical_profile.density_values) > 0 else 0,
                    'density_max': model.vertical_profile.density_values.max() if len(model.vertical_profile.density_values) > 0 else 0,
                    'density_mean': model.vertical_profile.density_values.mean() if len(model.vertical_profile.density_values) > 0 else 0
                })
            
            if cal_info_data:
                cal_info_df = pd.DataFrame(cal_info_data)
                cal_info_file = cal_dir / f"{prefix}_calibration_models_info.csv"
                cal_info_df.to_csv(cal_info_file, index=False)
                print(f"Saved calibration models info: {cal_info_file}")
                
                # Save density type model mapping summary
                mapping_data = []
                for density_type, model_list in density_model_mapping.items():
                    mapping_data.append({
                        'density_type': density_type.upper(),
                        'model_count': len(model_list),
                        'models': '; '.join(model_list) if model_list else 'None'
                    })
                
                mapping_df = pd.DataFrame(mapping_data)
                mapping_file = cal_dir / f"{prefix}_density_model_mapping.csv"
                mapping_df.to_csv(mapping_file, index=False)
                print(f"Saved density-model mapping: {mapping_file}")
        
        # Create enhanced vertical profile comparison plots
        if calibration_models and vertical_scaling_factors:
            self.create_enhanced_vertical_profile_plots(
                cal_dir, prefix, calibration_models, vertical_scaling_factors
            )
    
    def create_enhanced_vertical_profile_plots(self, output_dir: Path, prefix: str,
                                             calibration_models: Dict,
                                             vertical_scaling_factors: Dict) -> None:
        """Create enhanced vertical profile comparison plots with density-specific model support."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors
            
            if not calibration_models:
                return
            
            # Define colors for different model types
            model_colors = {
                'amapvox': 'blue',
                'voxlad': 'green', 
                'voxpy': 'red',
                'unknown': 'gray'
            }
            
            # Create plots for each density type that has calibration data
            for density_type in ['lad', 'wad', 'pad']:
                # Get models for this density type
                density_models = {k: v for k, v in calibration_models.items() 
                                if f'_{density_type}' in k or not any(f'_{dt}' in k for dt in ['lad', 'wad', 'pad'])}
                
                if not density_models and density_type not in vertical_scaling_factors:
                    continue
                
                fig, axes = plt.subplots(1, 3, figsize=(18, 8))
                
                # Plot 1: Individual calibration model profiles
                ax1 = axes[0]
                for model_name, model in density_models.items():
                    profile = model.vertical_profile
                    if len(profile.heights) > 0:
                        layer_centers = profile.heights + profile.layer_thickness / 2
                        
                        # Determine model type from name or file path
                        model_type = 'unknown'
                        if 'amapvox' in model_name.lower():
                            model_type = 'amapvox'
                        elif 'voxlad' in model_name.lower():
                            model_type = 'voxlad'
                        elif 'voxpy' in model_name.lower():
                            model_type = 'voxpy'
                        
                        color = model_colors.get(model_type, 'gray')
                        ax1.plot(profile.density_values, layer_centers, 
                                color=color, alpha=0.7, linewidth=2, 
                                label=f"{model_name} ({model_type})")
                
                ax1.set_xlabel(f'{density_type.upper()} (m²/m³)')
                ax1.set_ylabel('Height (m)')
                ax1.set_title(f'Calibration Model Profiles - {density_type.upper()}')
                ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax1.grid(True, alpha=0.3)
                
                # Plot 2: Vertical scaling factors
                ax2 = axes[1]
                if density_type in vertical_scaling_factors:
                    height_factors = vertical_scaling_factors[density_type]
                    if height_factors:
                        heights = list(height_factors.keys())
                        factors = list(height_factors.values())
                        
                        # Create color map based on scaling factor values
                        colors = plt.cm.RdYlBu_r(np.array(factors) / max(factors))
                        
                        scatter = ax2.scatter(factors, heights, c=factors, cmap='RdYlBu_r', 
                                            s=50, alpha=0.8, edgecolors='black', linewidth=0.5)
                        ax2.plot(factors, heights, 'k-', alpha=0.3, linewidth=1)
                        
                        # Add reference line at scaling factor = 1
                        ax2.axvline(x=1.0, color='black', linestyle='--', alpha=0.7, 
                                  linewidth=2, label='No scaling')
                        
                        ax2.set_xlabel('Scaling Factor')
                        ax2.set_ylabel('Height (m)')
                        ax2.set_title(f'Vertical Scaling Factors - {density_type.upper()}')
                        ax2.legend()
                        ax2.grid(True, alpha=0.3)
                        
                        # Add colorbar
                        cbar = plt.colorbar(scatter, ax=ax2)
                        cbar.set_label('Scaling Factor')
                        
                        # Add statistics text
                        stats_text = f"Range: {min(factors):.2f} - {max(factors):.2f}\n"
                        stats_text += f"Mean: {np.mean(factors):.2f}\n"
                        stats_text += f"Median: {np.median(factors):.2f}"
                        ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, 
                               verticalalignment='top', bbox=dict(boxstyle='round', 
                               facecolor='white', alpha=0.8))
                else:
                    ax2.text(0.5, 0.5, f'No vertical calibration\ndata for {density_type.upper()}', 
                           ha='center', va='center', transform=ax2.transAxes, fontsize=12)
                    ax2.set_title(f'Vertical Scaling Factors - {density_type.upper()}')
                
                # Plot 3: Model comparison statistics
                ax3 = axes[2]
                if density_models:
                    model_names = []
                    max_densities = []
                    height_ranges = []
                    
                    for model_name, model in density_models.items():
                        profile = model.vertical_profile
                        if len(profile.heights) > 0 and len(profile.density_values) > 0:
                            model_names.append(model_name.replace('_', '\n'))
                            max_densities.append(profile.density_values.max())
                            height_ranges.append(profile.heights.max() - profile.heights.min())
                    
                    if model_names:
                        x_pos = np.arange(len(model_names))
                        
                        # Create dual y-axis plot
                        ax3_twin = ax3.twinx()
                        
                        bars1 = ax3.bar(x_pos - 0.2, max_densities, 0.4, 
                                       label='Max Density', alpha=0.7, color='skyblue')
                        bars2 = ax3_twin.bar(x_pos + 0.2, height_ranges, 0.4, 
                                           label='Height Range', alpha=0.7, color='lightcoral')
                        
                        ax3.set_xlabel('Calibration Models')
                        ax3.set_ylabel(f'Max {density_type.upper()} Density', color='skyblue')
                        ax3_twin.set_ylabel('Height Range (m)', color='lightcoral')
                        ax3.set_title(f'Model Statistics - {density_type.upper()}')
                        
                        ax3.set_xticks(x_pos)
                        ax3.set_xticklabels(model_names, rotation=45, ha='right')
                        
                        # Add value labels on bars
                        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
                            ax3.text(bar1.get_x() + bar1.get_width()/2., bar1.get_height(),
                                   f'{max_densities[i]:.2f}', ha='center', va='bottom', fontsize=8)
                            ax3_twin.text(bar2.get_x() + bar2.get_width()/2., bar2.get_height(),
                                        f'{height_ranges[i]:.1f}m', ha='center', va='bottom', fontsize=8)
                        
                        # Combine legends
                        lines1, labels1 = ax3.get_legend_handles_labels()
                        lines2, labels2 = ax3_twin.get_legend_handles_labels()
                        ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
                else:
                    ax3.text(0.5, 0.5, f'No calibration models\navailable for {density_type.upper()}', 
                           ha='center', va='center', transform=ax3.transAxes, fontsize=12)
                    ax3.set_title(f'Model Statistics - {density_type.upper()}')
                
                plt.tight_layout()
                
                # Save plot
                plot_file = output_dir / f"{prefix}_{density_type}_enhanced_vertical_calibration.png"
                plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"Saved enhanced {density_type.upper()} vertical calibration plot: {plot_file}")
            
            # Create summary comparison plot across all density types
            self._create_summary_calibration_plot(output_dir, prefix, calibration_models, vertical_scaling_factors)
        
        except ImportError:
            print("Warning: matplotlib not available for creating enhanced calibration plots")
        except Exception as e:
            print(f"Error creating enhanced vertical calibration plots: {str(e)}")
    
    def _create_summary_calibration_plot(self, output_dir: Path, prefix: str,
                                       calibration_models: Dict,
                                       vertical_scaling_factors: Dict) -> None:
        """Create summary comparison plot across all density types."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # Plot 1: Scaling factor comparison across density types
            ax1 = axes[0, 0]
            density_types = ['lad', 'wad', 'pad']
            colors = ['green', 'brown', 'blue']
            
            for i, (density_type, color) in enumerate(zip(density_types, colors)):
                if density_type in vertical_scaling_factors:
                    height_factors = vertical_scaling_factors[density_type]
                    if height_factors:
                        heights = list(height_factors.keys())
                        factors = list(height_factors.values())
                        ax1.plot(factors, heights, color=color, alpha=0.7, 
                               linewidth=2, label=f'{density_type.upper()}')
            
            ax1.axvline(x=1.0, color='black', linestyle='--', alpha=0.5, label='No scaling')
            ax1.set_xlabel('Scaling Factor')
            ax1.set_ylabel('Height (m)')
            ax1.set_title('Vertical Scaling Factors Comparison')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Model availability matrix
            ax2 = axes[0, 1]
            model_types = ['AmapVox', 'VoxLAD', 'VoxPy']
            availability_matrix = np.zeros((len(density_types), len(model_types)))
            
            for i, density_type in enumerate(density_types):
                for j, model_type in enumerate(model_types):
                    # Check if any models of this type exist for this density
                    has_model = any(model_type.lower() in model_name.lower() and 
                                  (f'_{density_type}' in model_name or 
                                   not any(f'_{dt}' in model_name for dt in density_types))
                                  for model_name in calibration_models.keys())
                    availability_matrix[i, j] = 1 if has_model else 0
            
            im = ax2.imshow(availability_matrix, cmap='RdYlGn', aspect='auto')
            ax2.set_xticks(range(len(model_types)))
            ax2.set_yticks(range(len(density_types)))
            ax2.set_xticklabels(model_types)
            ax2.set_yticklabels([dt.upper() for dt in density_types])
            ax2.set_title('Calibration Model Availability')
            
            # Add text annotations
            for i in range(len(density_types)):
                for j in range(len(model_types)):
                    text = '✓' if availability_matrix[i, j] == 1 else '✗'
                    ax2.text(j, i, text, ha='center', va='center', 
                           color='white' if availability_matrix[i, j] == 1 else 'black',
                           fontsize=16, fontweight='bold')
            
            # Plot 3: Scaling factor statistics
            ax3 = axes[1, 0]
            stats_data = {'density_type': [], 'mean': [], 'std': [], 'range': []}
            
            for density_type in density_types:
                if density_type in vertical_scaling_factors:
                    factors = list(vertical_scaling_factors[density_type].values())
                    if factors:
                        stats_data['density_type'].append(density_type.upper())
                        stats_data['mean'].append(np.mean(factors))
                        stats_data['std'].append(np.std(factors))
                        stats_data['range'].append(max(factors) - min(factors))
            
            if stats_data['density_type']:
                x_pos = np.arange(len(stats_data['density_type']))
                width = 0.25
                
                bars1 = ax3.bar(x_pos - width, stats_data['mean'], width, 
                              label='Mean', alpha=0.8, color='skyblue')
                bars2 = ax3.bar(x_pos, stats_data['std'], width, 
                              label='Std Dev', alpha=0.8, color='lightgreen')
                bars3 = ax3.bar(x_pos + width, stats_data['range'], width, 
                              label='Range', alpha=0.8, color='lightcoral')
                
                ax3.set_xlabel('Density Type')
                ax3.set_ylabel('Scaling Factor Value')
                ax3.set_title('Scaling Factor Statistics by Density Type')
                ax3.set_xticks(x_pos)
                ax3.set_xticklabels(stats_data['density_type'])
                ax3.legend()
                ax3.grid(True, alpha=0.3)
                
                # Add value labels
                for bars in [bars1, bars2, bars3]:
                    for bar in bars:
                        height = bar.get_height()
                        ax3.text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.2f}', ha='center', va='bottom', fontsize=8)
            else:
                ax3.text(0.5, 0.5, 'No scaling factor data available', 
                       ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title('Scaling Factor Statistics by Density Type')
            
            # Plot 4: Processing summary text
            ax4 = axes[1, 1]
            ax4.axis('off')
            
            summary_text = "Vertical Calibration Summary\n"
            summary_text += "=" * 30 + "\n\n"
            
            # Count models by type
            model_counts = {'amapvox': 0, 'voxlad': 0, 'voxpy': 0, 'other': 0}
            for model_name in calibration_models.keys():
                if 'amapvox' in model_name.lower():
                    model_counts['amapvox'] += 1
                elif 'voxlad' in model_name.lower():
                    model_counts['voxlad'] += 1
                elif 'voxpy' in model_name.lower():
                    model_counts['voxpy'] += 1
                else:
                    model_counts['other'] += 1
            
            summary_text += f"Total calibration models: {len(calibration_models)}\n"
            for model_type, count in model_counts.items():
                if count > 0:
                    summary_text += f"  {model_type.capitalize()}: {count}\n"
            
            summary_text += f"\nDensity types with calibration:\n"
            for density_type in density_types:
                has_calibration = density_type in vertical_scaling_factors
                summary_text += f"  {density_type.upper()}: {'Yes' if has_calibration else 'No'}\n"
            
            if vertical_scaling_factors:
                total_factors = sum(len(factors) for factors in vertical_scaling_factors.values())
                summary_text += f"\nTotal scaling factors: {total_factors}\n"
            
            ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, 
                   verticalalignment='top', fontfamily='monospace', fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            
            plt.tight_layout()
            
            # Save summary plot
            summary_plot_file = output_dir / f"{prefix}_vertical_calibration_summary.png"
            plt.savefig(summary_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Saved vertical calibration summary plot: {summary_plot_file}")
            
        except Exception as e:
            print(f"Error creating summary calibration plot: {str(e)}")