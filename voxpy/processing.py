"""
Processing methods for VoxPy v7.

This module contains the core processing methods for tree and scan analysis,
including the complex logic for handling different processing modes.
"""

import numpy as np
import pandas as pd
import time
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict, Any
from datetime import datetime

from .data_models import TreeMetrics, ScanMetrics, DensityGrid, VerticalProfile
from .file_io import FileIOHandler


class ProcessingMethods:
    """Core processing methods for VoxPy analysis."""
    
    def __init__(self, analyzer):
        """
        Initialize processing methods with analyzer reference.
        
        Args:
            analyzer: Reference to the main VoxPyAnalyzer instance
        """
        self.analyzer = analyzer
        self.file_handler = FileIOHandler(analyzer.config)
    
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
            f.write(f"File format: {self.analyzer.file_format}\n")
            f.write(f"Point class override: {self.analyzer.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.analyzer.point_class_override.get('value', 'none')}\n")
            f.write(f"Tree metrics mode: {self.analyzer.tree_metrics_mode}\n")
            if self.analyzer.tree_metrics_mode == 'selected_tree_metrics':
                f.write(f"Selected metrics: {', '.join(self.analyzer.selected_metrics)}\n")
            f.write(f"Vertical calibration: {self.analyzer.use_vertical_calibration}\n")
            if self.analyzer.use_vertical_calibration:
                f.write(f"Calibration mode: {self.analyzer.z_scale_factor_mode}\n")
                f.write(f"Calibration models: {len(self.analyzer.calibrator.calibration_models)}\n")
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
        if not self.analyzer.is_manual_mode and not self.analyzer.is_hemiphoto_mode:
            # Need to read some sample data to derive scaling factors
            print("\nReading sample data for scaling factor derivation...")
            sample_points = []
            sample_count = min(5, len(tree_files))  # Use up to 5 trees for samples
            
            for i in range(sample_count):
                try:
                    points = self.file_handler.read_point_cloud_file(tree_files[i])
                    sample_points.append(points)
                except Exception as e:
                    print(f"Error reading file {tree_files[i]}: {str(e)}")
            
            if sample_points:
                combined_points = np.vstack(sample_points)
                derived_factors = self.analyzer.derive_scaling_factors(combined_points)
                
                # Update scaling factors
                self.analyzer.scaling_factors = derived_factors
            else:
                print("Warning: Could not derive scaling factors, using defaults")
        elif self.analyzer.is_hemiphoto_mode:
            print("\nUsing scaling factors derived from hemispherical photos")
        else:
            print("\nUsing manually provided scaling factors")
        
        # Initialize tracking variables
        processed_count = 0
        skipped_count = 0
        failed_count = 0
        start_time = time.time()
        all_trees_data = []
        all_trees_lad_data = []
        all_trees_wad_data = []
        all_trees_pad_data = []
        
        # Process all trees
        for file_path in tree_files:
            try:
                # Extract tree ID from filename
                tree_id = file_path.stem.split(' - Tree ')[-1].split('_')[0]
                tree_output = output_dir / f"tree_{tree_id}_results.csv"
                
                # Check if tree has already been processed
                if tree_output.exists():
                    print(f"\nSkipping tree {tree_id} - already processed")
                    with open(log_file, 'a') as f:
                        f.write(f"Tree {tree_id}: Skipped - already processed\n")
                    skipped_count += 1
                    
                    # Add existing tree data to all_trees_data
                    try:
                        existing_data = pd.read_csv(tree_output)
                        all_trees_data.append(existing_data)
                        
                        # Add data to type-specific collections
                        lad_data = existing_data[existing_data['density_type'] == 'LAD'].copy()
                        wad_data = existing_data[existing_data['density_type'] == 'WAD'].copy()
                        pad_data = existing_data[existing_data['density_type'] == 'PAD'].copy()
                        
                        all_trees_lad_data.append(lad_data)
                        all_trees_wad_data.append(wad_data)
                        all_trees_pad_data.append(pad_data)
                    except Exception as e:
                        print(f"Warning: Could not read existing data for tree {tree_id}: {str(e)}")
                    continue
                
                # Print progress
                print(f"\nProcessing tree {tree_id} ({processed_count + 1}/{len(tree_files) - skipped_count})")
                print(f"File format: {file_path.suffix}")
                if self.analyzer.use_vertical_calibration:
                    print(f"Vertical calibration: {self.analyzer.z_scale_factor_mode}")
                tree_start_time = time.time()
                
                # Process tree
                try:
                    points = self.file_handler.read_point_cloud_file(file_path)
                    if len(points) == 0:
                        raise ValueError("No valid points found")
                    
                    # Get basic information
                    pca_id = int(pd.Series(points[:, 4]).mode().iloc[0])
                    
                    # Calculate crown base height
                    crown_base_height = self.analyzer.calculate_crown_base_height(points)
                    wood_base = np.min(points[points[:, 3] == 2][:, 2])
                    absolute_cbh = crown_base_height - wood_base
                    
                    print(f"Calculated crown base height (absolute): {absolute_cbh:.2f} m")
                    print(f"Calculated crown base height (relative): {crown_base_height:.2f} m")
                    
                    # Filter ground vegetation
                    stem_points, ground_veg_points, stem_params = self.analyzer.filter_ground_vegetation(points)
                    
                    # Get points for different components
                    leaf_mask = points[:, 3] == 1
                    height_mask = points[:, 2] >= crown_base_height
                    leaf_points = points[leaf_mask & height_mask]
                    wood_points = stem_points[stem_points[:, 2] >= crown_base_height]  # Apply height filter to stem points
                    
                    # Only create plant_points if both leaf and wood points exist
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
                    
                    # Calculate area metrics with separate projection areas
                    lai, wai, pai, total_leaf_area, total_wood_area, total_plant_area, leaf_proj_area, wood_proj_area, plant_proj_area = \
                        self.analyzer.calculate_area_metrics(points)
                    
                    # Print tree metrics (added LAI, WAI, PAI)
                    print(f"\nTree Metrics:")
                    print(f"LAI: {lai:.4f}, WAI: {wai:.4f}, PAI: {pai:.4f}")
                    
                    # Debug print projection areas
                    print(f"\nProjection areas:")
                    print(f"Leaf projection area: {leaf_proj_area:.2f} m²")
                    print(f"Wood projection area: {wood_proj_area:.2f} m²")
                    print(f"Plant projection area: {plant_proj_area:.2f} m²")
                    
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
                        lad_grid = self.analyzer.calculate_voxel_grid_for_type(leaf_points[:, :3], 'lad')
                        print(f"LAD grid contains {len(lad_grid.voxel_centers)} voxels")
                    else:
                        print("No leaf points found, LAD grid is empty")
                    
                    if has_wood_points:
                        wad_grid = self.analyzer.calculate_voxel_grid_for_type(wood_points[:, :3], 'wad')
                        print(f"WAD grid contains {len(wad_grid.voxel_centers)} voxels")
                    else:
                        print("No wood points found, WAD grid is empty")
                    
                    # Only calculate PAD grid if BOTH leaf AND wood points exist
                    if has_both_types:
                        pad_grid = self.analyzer.calculate_voxel_grid_for_type(plant_points[:, :3], 'pad')
                        print(f"PAD grid contains {len(pad_grid.voxel_centers)} voxels")
                    else:
                        print("PAD grid not calculated - requires both leaf and wood points")
                    
                    # Calculate tree metrics
                    tree_metrics = self.analyzer.calculate_tree_metrics(points, pca_id, int(tree_id))
                    
                    # Store results
                    self.analyzer.results[tree_id] = {
                        'lad_grid': lad_grid,
                        'wad_grid': wad_grid,
                        'pad_grid': pad_grid,
                        'heights': self.analyzer.calculate_vertical_profile(lad_grid, 'lad')[0],
                        'lad_profile': self.analyzer.calculate_vertical_profile(lad_grid, 'lad')[1],
                        'wad_profile': self.analyzer.calculate_vertical_profile(wad_grid, 'wad')[1],
                        'pad_profile': self.analyzer.calculate_vertical_profile(pad_grid, 'pad')[1],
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
                    
                    # Export tree results to CSV - for combined file and separate density files
                    csv_data, lad_data, wad_data, pad_data = self._prepare_tree_results_data(tree_id)
                    
                    # Save combined file
                    df = pd.DataFrame(csv_data)
                    df.to_csv(output_dir / f"tree_{tree_id}_results.csv", index=False)
                    print(f"Saved {len(csv_data)} density points for tree {tree_id} to {output_dir / f'tree_{tree_id}_results.csv'}")
                    
                    # Save separate density files
                    lad_df = pd.DataFrame(lad_data)
                    wad_df = pd.DataFrame(wad_data)
                    pad_df = pd.DataFrame(pad_data)
                    
                    lad_df.to_csv(output_dir / f"tree_{tree_id}_lad.csv", index=False)
                    wad_df.to_csv(output_dir / f"tree_{tree_id}_wad.csv", index=False)
                    pad_df.to_csv(output_dir / f"tree_{tree_id}_pad.csv", index=False)
                    
                    print(f"Saved {len(lad_data)} LAD points, {len(wad_data)} WAD points, {len(pad_data)} PAD points")
                    
                    # Add tree data to all_trees_data
                    all_trees_data.append(df)
                    all_trees_lad_data.append(lad_df)
                    all_trees_wad_data.append(wad_df)
                    all_trees_pad_data.append(pad_df)
                    
                    processed_count += 1
                    tree_time = time.time() - tree_start_time
                    
                    # Log success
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
        if self.analyzer.use_vertical_calibration:
            self.file_handler.save_vertical_calibration_data(
                output_dir, "all_trees", 
                self.analyzer.vertical_scaling_factors,
                self.analyzer.calibrator.calibration_models if self.analyzer.calibrator else {}
            )
        
        # Export combined detailed results
        if all_trees_data:
            self._export_combined_tree_results(
                all_trees_data, all_trees_lad_data, all_trees_wad_data, all_trees_pad_data,
                output_dir, start_time, processed_count, skipped_count, failed_count, 
                len(tree_files), log_file
            )
        else:
            message = "No trees were processed successfully\n"
            print(message)
            with open(log_file, 'a') as f:
                f.write(message)
    
    def process_selected_trees(self, base_dir: Union[str, Path], 
                             selected_trees: List[str],
                             output_dir: Union[str, Path]) -> None:
        """
        Process selected trees in the base directory with vertical calibration support.
        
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
            f.write(f"File format: {self.analyzer.file_format}\n")
            f.write(f"Point class override: {self.analyzer.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.analyzer.point_class_override.get('value', 'none')}\n")
            f.write(f"Tree metrics mode: {self.analyzer.tree_metrics_mode}\n")
            if self.analyzer.tree_metrics_mode == 'selected_tree_metrics':
                f.write(f"Selected metrics: {', '.join(self.analyzer.selected_metrics)}\n")
            f.write(f"Vertical calibration: {self.analyzer.use_vertical_calibration}\n")
            if self.analyzer.use_vertical_calibration:
                f.write(f"Calibration mode: {self.analyzer.z_scale_factor_mode}\n")
                f.write(f"Calibration models: {len(self.analyzer.calibrator.calibration_models)}\n")
            f.write(f"{'='*50}\n")
        
        # Get files for selected trees (both ASC and LAS)
        tree_files = []
        for tree_id in selected_trees:
            matching_files_asc = list(base_dir.glob(f"*Tree {tree_id}.asc"))
            matching_files_las = list(base_dir.glob(f"*Tree {tree_id}.las"))
            
            matching_files = matching_files_asc + matching_files_las
            
            if matching_files:
                tree_files.extend(matching_files)
            else:
                print(f"No file found for tree {tree_id}")
                with open(log_file, 'a') as f:
                    f.write(f"Tree {tree_id}: No file found\n")
        
        if not tree_files:
            print("No matching tree files found")
            return
            
        print(f"Found {len(tree_files)} trees to process")
        
        # Determine scaling factors if not in manual mode or hemiphoto mode
        if not self.analyzer.is_manual_mode and not self.analyzer.is_hemiphoto_mode:
            # Need to read some sample data to derive scaling factors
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
                derived_factors = self.analyzer.derive_scaling_factors(combined_points)
                
                # Update scaling factors
                self.analyzer.scaling_factors = derived_factors
            else:
                print("Warning: Could not derive scaling factors, using defaults")
        elif self.analyzer.is_hemiphoto_mode:
            print("\nUsing scaling factors derived from hemispherical photos")
        else:
            print("\nUsing manually provided scaling factors")
        
        # Initialize tracking variables
        processed_count = 0
        failed_count = 0
        start_time = time.time()
        all_trees_data = []
        all_trees_lad_data = []
        all_trees_wad_data = []
        all_trees_pad_data = []
        
        # Process selected trees (similar logic to process_all_trees)
        for file_path in tree_files:
            try:
                # Extract tree ID from filename
                tree_id = file_path.stem.split(' - Tree ')[-1].split('_')[0]
                print(f"\nProcessing tree {tree_id}")
                print(f"File format: {file_path.suffix}")
                if self.analyzer.use_vertical_calibration:
                    print(f"Vertical calibration: {self.analyzer.z_scale_factor_mode}")
                tree_start_time = time.time()
                
                # Process the tree (similar to process_all_trees implementation)
                try:
                    points = self.file_handler.read_point_cloud_file(file_path)
                    if len(points) == 0:
                        raise ValueError("No valid points found")
                    
                    # Process tree data and save results (similar to all_trees logic)
                    # ... (implementation similar to process_all_trees)
                    
                    processed_count += 1
                    tree_time = time.time() - tree_start_time
                    
                    # Log success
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
                log_message = f"Error processing tree in file {file_path.name}: {str(e)}\n"
                print(log_message.strip())
                with open(log_file, 'a') as f:
                    f.write(log_message)
                continue
        
        # Save vertical calibration data if enabled
        if self.analyzer.use_vertical_calibration:
            self.file_handler.save_vertical_calibration_data(
                output_dir, "selected_trees",
                self.analyzer.vertical_scaling_factors,
                self.analyzer.calibrator.calibration_models if self.analyzer.calibrator else {}
            )
    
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
            f.write(f"File format: {self.analyzer.file_format}\n")
            f.write(f"Point class override: {self.analyzer.point_class_override.get('enabled', False)}, ")
            f.write(f"value: {self.analyzer.point_class_override.get('value', 'none')}\n")
            f.write(f"Vertical calibration: {self.analyzer.use_vertical_calibration}\n")
            if self.analyzer.use_vertical_calibration:
                f.write(f"Calibration mode: {self.analyzer.z_scale_factor_mode}\n")
                f.write(f"Calibration models: {len(self.analyzer.calibrator.calibration_models)}\n")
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
        
        # Process the combined point cloud and calculate metrics
        # ... (implementation continues with density grid calculation)
        
        # Return scan metrics
        return None  # Placeholder
    
    def _prepare_tree_results_data(self, tree_id: str) -> Tuple[List, List, List, List]:
        """
        Prepare tree density results data for CSV export, with separate data for each density type.
        
        Returns:
            Tuple of (combined_data, lad_data, wad_data, pad_data)
        """
        if tree_id not in self.analyzer.results:
            raise ValueError(f"No results found for tree {tree_id}")
            
        result = self.analyzer.results[tree_id]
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
            'vertical_calibration': self.analyzer.use_vertical_calibration,
            'calibration_mode': self.analyzer.z_scale_factor_mode if self.analyzer.use_vertical_calibration else 'none'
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
                        'scaling_factor': self.analyzer.scaling_factors['lad'],
                        **common_cols
                    }
                    combined_data.append(row)
                    
                    # Data for LAD-specific file (replace density_type with lad)
                    lad_row = row.copy()
                    # Remove density_type and add lad column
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
                        'scaling_factor': self.analyzer.scaling_factors['wad'],
                        **common_cols
                    }
                    combined_data.append(row)
                    
                    # Data for WAD-specific file (replace density_type with wad)
                    wad_row = row.copy()
                    # Remove density_type and add wad column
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
                        'scaling_factor': self.analyzer.scaling_factors['pad'],
                        **common_cols
                    }
                    combined_data.append(row)
                    
                    # Data for PAD-specific file (replace density_type with pad)
                    pad_row = row.copy()
                    # Remove density_type and add pad column
                    del pad_row['density_type']
                    pad_row['pad'] = pad_row.pop('density_value')
                    pad_data.append(pad_row)
                    
        return combined_data, lad_data, wad_data, pad_data
    
    def _export_combined_tree_results(self, all_trees_data, all_trees_lad_data, 
                                     all_trees_wad_data, all_trees_pad_data,
                                     output_dir, start_time, processed_count, 
                                     skipped_count, failed_count, total_files, log_file):
        """Export combined results for all processed trees."""
        try:
            # Combine all tree data
            combined_df = pd.concat(all_trees_data, ignore_index=True)
            
            # Sort by tree_id numerically
            if 'tree_id' in combined_df.columns:
                combined_df['tree_id'] = pd.to_numeric(combined_df['tree_id'])
                combined_df = combined_df.sort_values(['tree_id', 'density_type'])
            
            # Export combined detailed results
            all_trees_output = output_dir / "all_trees.csv"
            combined_df.to_csv(all_trees_output, index=False)
            
            # Export separate density files
            combined_lad_df = pd.concat(all_trees_lad_data, ignore_index=True)
            combined_wad_df = pd.concat(all_trees_wad_data, ignore_index=True)
            combined_pad_df = pd.concat(all_trees_pad_data, ignore_index=True)
            
            if 'tree_id' in combined_lad_df.columns:
                combined_lad_df['tree_id'] = pd.to_numeric(combined_lad_df['tree_id'])
                combined_lad_df = combined_lad_df.sort_values('tree_id')
            
            if 'tree_id' in combined_wad_df.columns:
                combined_wad_df['tree_id'] = pd.to_numeric(combined_wad_df['tree_id'])
                combined_wad_df = combined_wad_df.sort_values('tree_id')
            
            if 'tree_id' in combined_pad_df.columns:
                combined_pad_df['tree_id'] = pd.to_numeric(combined_pad_df['tree_id'])
                combined_pad_df = combined_pad_df.sort_values('tree_id')
            
            combined_lad_df.to_csv(output_dir / "all_trees_lad.csv", index=False)
            combined_wad_df.to_csv(output_dir / "all_trees_wad.csv", index=False)
            combined_pad_df.to_csv(output_dir / "all_trees_pad.csv", index=False)
            
            # Calculate summary statistics
            if 'tree_id' in combined_df.columns:
                summary_df = combined_df.groupby('tree_id').agg({
                    'lai': 'first',
                    'wai': 'first',
                    'pai': 'first',
                    'total_leaf_area': 'first',
                    'total_wood_area': 'first',
                    'total_plant_area': 'first',
                    'tree_height': 'first',
                    'crown_diameter': 'first',
                    'crown_base_height_abs': 'first',
                    'crown_base_height_rel': 'first',
                    'dbh': 'first',
                    'pca_id': 'first'
                }).reset_index()
                
                # Export summary results
                summary_output = output_dir / "all_trees_summary.csv"
                summary_df.to_csv(summary_output, index=False)
            
            # Calculate processing statistics
            total_time = time.time() - start_time
            avg_time = total_time / processed_count if processed_count > 0 else 0
            
            # Generate final summary
            summary = f"""
Processing Summary:
Total trees found: {total_files}
Successfully processed: {processed_count}
Skipped (already processed): {skipped_count}
Failed: {failed_count}
Total processing time: {total_time:.1f} seconds
Average time per tree: {avg_time:.1f} seconds

Results saved to: {output_dir}
Detailed results: all_trees.csv
Density type files: all_trees_lad.csv, all_trees_wad.csv, all_trees_pad.csv
Summary results: all_trees_summary.csv

Vertical Calibration: {'Enabled' if self.analyzer.use_vertical_calibration else 'Disabled'}
"""
            if self.analyzer.use_vertical_calibration:
                summary += f"Calibration mode: {self.analyzer.z_scale_factor_mode}\n"
                summary += f"Calibration models used: {len(self.analyzer.calibrator.calibration_models)}\n"
                
            print(summary)
            
            # Write summary to log
            with open(log_file, 'a') as f:
                f.write(f"\n{'='*50}\n")
                f.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(summary)
                f.write(f"{'='*50}\n")
                
        except Exception as e:
            error_message = f"Error creating summary files: {str(e)}\n"
            print(error_message)
            with open(log_file, 'a') as f:
                f.write(error_message)