#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hemispherical Photo Generator Module for VoxPy

This module extends VoxPy to create hemispherical photographs from point cloud data.
It extracts points within defined conical fields of view based on camera positions
and calculates scaling factors for density calculations.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict, Any
import warnings
import time
from datetime import datetime
import os
import laspy
import math
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors

# Set up warning format
warnings.formatwarning = lambda msg, *args, **kwargs: f"Warning: {msg}\n"

class HemiphotoGenerator:
    """Hemispherical photo generator and scaling factor calculator."""
    
    def __init__(self, 
                 config: Dict[str, Any],
                 voxel_size: float = 0.25,
                 default_scaling_factor: float = 0.0005819,
                 missing_type_default: float = 0.000099):
        """
        Initialize the hemispherical photo generator.

        Args:
            config: Configuration dictionary containing hemiphoto settings
            voxel_size: Voxel size in meters for density calculations
            default_scaling_factor: Default scaling factor value
            missing_type_default: Default scaling factor for missing point types
        """
        self.config = config
        self.hemiphoto_config = config.get('hemiphoto', {})
        self.voxel_size = voxel_size
        self.default_scaling_factor = default_scaling_factor
        self.missing_type_default = missing_type_default

        # Extract hemiphoto-specific settings
        self.campos_file = self.hemiphoto_config.get('campos_file', None)
        self.fov_angle = self.hemiphoto_config.get('fov_angle', 120.0)
        self.cone_height = self.hemiphoto_config.get('cone_height', 25.0)
        self.mode = self.hemiphoto_config.get('mode', 'global')
        self.selected_campos = self.hemiphoto_config.get('selected_campos', [])
        self.enable_plotting = self.hemiphoto_config.get('enable_plotting', False)
        self.plot_campos = self.hemiphoto_config.get('plot_campos', [])
        self.color_by = self.hemiphoto_config.get('color_by', 'rgb')
        self.output_dir = self.hemiphoto_config.get('output_dir', 'hemiphoto_output')
        self.use_derived_scaling = self.hemiphoto_config.get('use_derived_scaling', True)
        self.target_point_cloud = self.hemiphoto_config.get('target_point_cloud', None)
        self.view_direction = self.hemiphoto_config.get('view_direction', 'bottom-up')
        self.point_size = self.hemiphoto_config.get('point_size', 2)
        self.leaf_color = self.hemiphoto_config.get('leaf_color', 'green')
        self.wood_color = self.hemiphoto_config.get('wood_color', 'brown')

        # Initialize results storage
        self.camera_positions = None
        self.point_clouds = {}
        self.scaling_factors = {
            'lad': default_scaling_factor,
            'wad': default_scaling_factor,
            'pad': default_scaling_factor
        }
        self.individual_scaling_factors = {}
    
    def read_camera_positions(self, file_path: Union[str, Path] = None) -> pd.DataFrame:
        """
        Read camera positions from CSV file.
        
        Args:
            file_path: Path to CSV file containing camera positions
            
        Returns:
            DataFrame with camera positions
        """
        if file_path is None:
            file_path = self.campos_file
            
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Camera positions file not found: {file_path}")
            
        try:
            df = pd.read_csv(file_path)
            required_columns = ['campos_id', 'x', 'y', 'z']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                raise ValueError(f"Missing required columns in camera positions file: {missing_columns}")
                
            print(f"Read {len(df)} camera positions from {file_path}")
            self.camera_positions = df
            return df
            
        except Exception as e:
            raise ValueError(f"Error reading camera positions file: {str(e)}")
    
    def load_point_cloud(self, file_path: Union[str, Path]) -> np.ndarray:
        """
        Load point cloud from LAS or ASC file.
        
        Args:
            file_path: Path to point cloud file
            
        Returns:
            Numpy array with point coordinates and classification
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Point cloud file not found: {file_path}")
            
        file_ext = file_path.suffix.lower()
        
        try:
            if file_ext == '.las' or file_ext == '.laz':
                return self._load_las_file(file_path)
            elif file_ext == '.asc' or file_ext == '.txt':
                return self._load_asc_file(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_ext}")
                
        except Exception as e:
            raise ValueError(f"Error loading point cloud file: {str(e)}")
    
    def _load_las_file(self, file_path: Path) -> np.ndarray:
        """
        Load point cloud from LAS/LAZ file.

        Args:
            file_path: Path to LAS/LAZ file

        Returns:
            Numpy array with point coordinates and classification
        """
        try:
            print(f"Loading LAS file: {file_path}")
            # Open LAS file with maximum buffer size
            las = laspy.read(file_path, laz_backend=None)

            # Print file info for debugging
            print(f"Point count in LAS file: {len(las.points)}")
            print(f"Point format: {las.header.point_format}")
            print(f"Spatial bounds: X({las.header.x_min:.2f} to {las.header.x_max:.2f}), " 
                  f"Y({las.header.y_min:.2f} to {las.header.y_max:.2f}), "
                  f"Z({las.header.z_min:.2f} to {las.header.z_max:.2f})")

            # Extract coordinates
            x = las.x
            y = las.y
            z = las.z

            # Extract classification, ensure it's 1-based
            classification = las.classification
            if np.min(classification) == 0:
                classification = classification + 1

            # Create structured points array
            has_rgb = hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue')

            if has_rgb:
                # Normalize RGB values to 0-1 range
                max_val = 65535.0  # Maximum value for 16-bit colors
                red = np.clip(las.red / max_val, 0, 1)
                green = np.clip(las.green / max_val, 0, 1)
                blue = np.clip(las.blue / max_val, 0, 1)

                # Create points array with RGB
                points = np.column_stack((x, y, z, classification, red, green, blue))
                print(f"Loaded {len(points)} points with RGB from {file_path}")
            else:
                # Create points array without RGB
                points = np.column_stack((x, y, z, classification))
                print(f"Loaded {len(points)} points without RGB from {file_path}")

            return points

        except Exception as e:
            raise ValueError(f"Error loading LAS file {file_path}: {str(e)}")
    
    def _load_asc_file(self, file_path: Path) -> np.ndarray:
        """
        Load point cloud from ASC/TXT file.
        
        Args:
            file_path: Path to ASC/TXT file
            
        Returns:
            Numpy array with point coordinates and classification
        """
        try:
            # First check if file has a header by reading the first line
            with open(file_path, 'r') as f:
                first_line = f.readline().strip()
                has_header = not all(item.replace('.', '').replace('-', '').isdigit() 
                                  for item in first_line.split())
            
            # Determine number of columns
            with open(file_path, 'r') as f:
                if has_header:
                    f.readline()  # Skip header
                sample_line = f.readline().strip()
                num_columns = len(sample_line.split())
            
            # Define columns based on detected number
            if num_columns >= 7:
                # Assume X, Y, Z, Classification, R, G, B
                columns = ['X', 'Y', 'Z', 'Classification', 'R', 'G', 'B']
                usecols = list(range(7))
                has_rgb = True
            elif num_columns >= 4:
                # Assume X, Y, Z, Classification
                columns = ['X', 'Y', 'Z', 'Classification']
                usecols = list(range(4))
                has_rgb = False
            else:
                # Assume X, Y, Z only
                columns = ['X', 'Y', 'Z']
                usecols = list(range(3))
                has_rgb = False
            
            # Read the file with appropriate parameters
            df = pd.read_csv(file_path, 
                           delimiter=' ', 
                           names=columns[:num_columns],
                           usecols=usecols,
                           skiprows=1 if has_header else 0,
                           low_memory=False)
            
            # Verify we have data
            if len(df) == 0:
                raise ValueError("File contains no data")
                
            # Add default classification if missing
            if 'Classification' not in df.columns:
                df['Classification'] = 1  # Default to leaf points
                
            # Convert to numpy array
            if has_rgb and 'R' in df.columns and 'G' in df.columns and 'B' in df.columns:
                # Normalize RGB values to 0-1 range
                max_val = max(df['R'].max(), df['G'].max(), df['B'].max())
                scale_factor = 1.0 / max_val if max_val > 0 else 1.0
                
                df['R'] = df['R'] * scale_factor
                df['G'] = df['G'] * scale_factor
                df['B'] = df['B'] * scale_factor
                
                points = df[['X', 'Y', 'Z', 'Classification', 'R', 'G', 'B']].values
                print(f"Loaded {len(points)} points with RGB from {file_path}")
            else:
                points = df[['X', 'Y', 'Z', 'Classification']].values
                print(f"Loaded {len(points)} points without RGB from {file_path}")
                
            return points
            
        except Exception as e:
            raise ValueError(f"Error loading ASC file {file_path}: {str(e)}")
    
    def create_cone_filter(self, 
                        camera_pos: np.ndarray, 
                        fov_angle: float = None, 
                        height: float = None) -> callable:
        """
        Create a filter function for points inside a conical FOV.
        
        Args:
            camera_pos: Camera position (x, y, z)
            fov_angle: Field of view angle in degrees
            height: Cone height in meters
            
        Returns:
            Function that filters points inside the cone
        """
        if fov_angle is None:
            fov_angle = self.fov_angle
            
        if height is None:
            height = self.cone_height
            
        # Convert FOV angle to radians
        half_fov_rad = math.radians(fov_angle / 2)
        cos_half_fov = math.cos(half_fov_rad)
        
        # Camera position vector
        cam_pos = np.array(camera_pos)
        
        # Up vector (assuming +Z is up)
        up_vector = np.array([0, 0, 1])
        
        def point_in_cone(points: np.ndarray) -> np.ndarray:
            """
            Filter points inside the conical FOV.
            
            Args:
                points: Nx3 array of point coordinates
                
            Returns:
                Boolean mask for points inside the cone
            """
            # Vector from camera to each point
            directions = points[:, :3] - cam_pos
            
            # Distance from camera to each point
            distances = np.sqrt(np.sum(directions**2, axis=1))
            
            # Normalize direction vectors
            with np.errstate(divide='ignore', invalid='ignore'):
                norm_directions = directions / distances[:, np.newaxis]
                norm_directions[np.isnan(norm_directions)] = 0
            
            # Dot product with up vector (cos of angle with up vector)
            cosines = np.sum(norm_directions * up_vector, axis=1)
            
            # Points above camera (positive Z direction)
            above_camera = cosines > 0
            
            # Points within FOV angle
            within_angle = cosines >= cos_half_fov
            
            # Points within height limit
            within_height = distances <= height
            
            # Combine conditions: above camera, within angle, and within height
            return above_camera & within_angle & within_height
        
        return point_in_cone
    
    def extract_hemiphoto_points(self, 
                               points: np.ndarray, 
                               camera_pos: np.ndarray,
                               fov_angle: float = None,
                               height: float = None) -> np.ndarray:
        """
        Extract points within the hemispherical FOV.

        Args:
            points: Point cloud array
            camera_pos: Camera position (x, y, z)
            fov_angle: Field of view angle in degrees
            height: Cone height in meters

        Returns:
            Points within the hemispherical FOV
        """
        if fov_angle is None:
            fov_angle = self.fov_angle

        if height is None:
            height = self.cone_height

        # Convert camera position to numpy array if it's not already
        cam_pos = np.array(camera_pos)

        # Calculate vector from camera to each point
        vectors = points[:, :3] - cam_pos

        # Calculate distances
        distances = np.sqrt(np.sum(vectors**2, axis=1))

        # Normalize vectors
        with np.errstate(divide='ignore', invalid='ignore'):
            normalized = vectors / distances[:, np.newaxis]
            normalized[np.isnan(normalized)] = 0

        # Up vector (positive Z direction)
        up_vector = np.array([0, 0, 1])

        # Calculate dot product with up vector
        # This gives the cosine of the angle with the up vector
        cosines = np.sum(normalized * up_vector, axis=1)

        # Points above camera (positive Z direction)
        above_camera = cosines > 0

        # Calculate half FOV angle in radians
        half_fov_rad = np.radians(fov_angle / 2)

        # Points within cone angle
        # Cosine decreases as angle increases, so we want angles LESS than half_fov
        # meaning cosine values GREATER than cos(half_fov)
        within_angle = cosines >= np.cos(half_fov_rad)

        # Points within distance
        within_distance = distances <= height

        # Combine all conditions
        in_cone = above_camera & within_angle & within_distance

        # Return points in cone
        hemiphoto_points = points[in_cone]

        print(f"Extracted {len(hemiphoto_points)} points within FOV of camera at {camera_pos}")
        print(f"From a total of {len(points)} points in the full point cloud")

        return hemiphoto_points
    
    def process_hemiphotos(self, point_cloud_path: Union[str, Path]) -> Dict[str, float]:
        """
        Process hemispherical photos for all camera positions and calculate scaling factors.
        
        Args:
            point_cloud_path: Path to input point cloud file
            
        Returns:
            Dictionary of derived scaling factors
        """
        # Create output directory
        output_dir = Path(self.output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Read camera positions if not already loaded
        if self.camera_positions is None:
            self.read_camera_positions()
            
        # Load point cloud
        full_point_cloud = self.load_point_cloud(point_cloud_path)
        
        # Filter camera positions based on mode
        if self.mode in ['selected', 'granular_selected']:
            # Filter camera positions to only those selected
            selected_ids = self.selected_campos
            camera_df = self.camera_positions[self.camera_positions['campos_id'].isin(selected_ids)]
            
            if len(camera_df) == 0:
                raise ValueError(f"No camera positions found with IDs: {selected_ids}")
                
            print(f"Processing {len(camera_df)} selected camera positions: {selected_ids}")
        else:
            # Use all camera positions
            camera_df = self.camera_positions
            print(f"Processing all {len(camera_df)} camera positions")
            
        # Process each camera position
        all_leaf_points = []
        all_wood_points = []
        
        for _, row in camera_df.iterrows():
            campos_id = row['campos_id']
            camera_pos = np.array([row['x'], row['y'], row['z']])
            
            # Extract points for this camera position
            hemiphoto_points = self.extract_hemiphoto_points(full_point_cloud, camera_pos)
            
            # Save to point_clouds dictionary
            self.point_clouds[campos_id] = hemiphoto_points
            
            # Save to LAS file
            self._save_points_to_las(hemiphoto_points, output_dir / f"campos_{campos_id}.las")
            
            # Extract leaf and wood points
            leaf_mask = hemiphoto_points[:, 3] == 1
            wood_mask = hemiphoto_points[:, 3] == 2
            
            leaf_points = hemiphoto_points[leaf_mask]
            wood_points = hemiphoto_points[wood_mask]
            
            # Add to collective points
            if len(leaf_points) > 0:
                all_leaf_points.append(leaf_points)
            
            if len(wood_points) > 0:
                all_wood_points.append(wood_points)
            
            # Calculate individual scaling factors in granular modes
            if self.mode in ['granular', 'granular_selected']:
                # Calculate individual scaling factor for this camera position
                individual_factors = self._calculate_scaling_factors(leaf_points, wood_points)
                self.individual_scaling_factors[campos_id] = individual_factors
                
                print(f"Camera {campos_id} individual scaling factors: LAD={individual_factors['lad']:.8f}, "
                      f"WAD={individual_factors['wad']:.8f}, PAD={individual_factors['pad']:.8f}")
        
        # Calculate global scaling factors
        if self.mode in ['global', 'selected']:
            # Combine all leaf and wood points
            combined_leaf = np.vstack(all_leaf_points) if all_leaf_points else np.array([])
            combined_wood = np.vstack(all_wood_points) if all_wood_points else np.array([])
            
            # Calculate global scaling factors
            global_factors = self._calculate_scaling_factors(combined_leaf, combined_wood)
            self.scaling_factors = global_factors
            
            print(f"Global scaling factors: LAD={global_factors['lad']:.8f}, "
                  f"WAD={global_factors['wad']:.8f}, PAD={global_factors['pad']:.8f}")
        
        # Plot hemiphotos if enabled
        if self.enable_plotting:
            self.plot_hemiphotos()
        
        # Return scaling factors based on mode
        if self.mode in ['granular', 'granular_selected']:
            return self.individual_scaling_factors
        else:
            return self.scaling_factors
    
    def _calculate_scaling_factors(self, leaf_points: np.ndarray, wood_points: np.ndarray) -> Dict[str, float]:
        """
        Calculate scaling factors from leaf and wood points.
        
        Args:
            leaf_points: Array of leaf points
            wood_points: Array of wood points
            
        Returns:
            Dictionary of scaling factors for lad, wad, and pad
        """
        # Initialize with default values
        factors = {
            'lad': self.missing_type_default,
            'wad': self.missing_type_default,
            'pad': self.missing_type_default
        }
        
        # Get target values from config
        density_config = self.config.get('density', {})
        target_values = density_config.get('target_values', {})
        
        # Determine if we have each type of point
        has_leaf_points = len(leaf_points) > 0
        has_wood_points = len(wood_points) > 0
        has_both_types = has_leaf_points and has_wood_points
        
        # Create plant_points if both leaf and wood points exist
        if has_both_types:
            plant_points = np.vstack((leaf_points, wood_points))
        elif has_leaf_points:
            plant_points = leaf_points
        elif has_wood_points:
            plant_points = wood_points
        else:
            # No points - return default factors
            return factors
        
        # Calculate projection areas
        leaf_projection_area = self._calculate_projection_area(leaf_points) if has_leaf_points else 0.0
        wood_projection_area = self._calculate_projection_area(wood_points) if has_wood_points else 0.0
        plant_projection_area = self._calculate_projection_area(plant_points)
        
        # Check which target was provided (prioritize in order: PAI, LAI, WAI)
        if target_values.get('pai') is not None and has_both_types:
            # Derive global factor from PAI target
            target_pai = target_values['pai']
            global_factor = self._derive_factor_from_points(plant_points, plant_projection_area, target_pai)
            
            # Apply the same factor to all density types
            factors['lad'] = global_factor
            factors['wad'] = global_factor
            factors['pad'] = global_factor
            
        elif target_values.get('lai') is not None and has_leaf_points:
            # Derive global factor from LAI target
            target_lai = target_values['lai']
            global_factor = self._derive_factor_from_points(leaf_points, leaf_projection_area, target_lai)
            
            # Apply the same factor to all density types
            factors['lad'] = global_factor
            factors['wad'] = global_factor
            factors['pad'] = global_factor
            
        elif target_values.get('wai') is not None and has_wood_points:
            # Derive global factor from WAI target
            target_wai = target_values['wai']
            global_factor = self._derive_factor_from_points(wood_points, wood_projection_area, target_wai)
            
            # Apply the same factor to all density types
            factors['lad'] = global_factor
            factors['wad'] = global_factor
            factors['pad'] = global_factor
            
        else:
            # No valid target values - use default
            return factors
        
        return factors
    
    def _derive_factor_from_points(self, points: np.ndarray, 
                                projection_area: float, 
                                target_value: float) -> float:
        """
        Derive scaling factor from points and target value.
        
        Args:
            points: Array of points
            projection_area: Ground projection area
            target_value: Target area index value
            
        Returns:
            Derived scaling factor
        """
        if len(points) == 0 or projection_area <= 0:
            return self.default_scaling_factor
        
        # Calculate total point density
        voxel_volume = self.voxel_size ** 3
        point_count = len(points)
        point_density = point_count / voxel_volume
        
        # Calculate unscaled area using voxel size
        unscaled_area = point_density * voxel_volume * self.voxel_size
        
        # Calculate unscaled index value
        unscaled_value = unscaled_area / projection_area
        
        if unscaled_value <= 0:
            return self.default_scaling_factor
            
        # Calculate scaling factor to achieve target value
        derived_factor = target_value / unscaled_value
        
        return derived_factor
    
    def _calculate_projection_area(self, points: np.ndarray) -> float:
        """
        Calculate ground projection area using all points.
        
        Args:
            points: Array of points
            
        Returns:
            Ground projection area in square meters
        """
        if len(points) == 0:
            return 0.0
            
        # Project all points to 2D grid
        x_grid = np.round(points[:, 0] / self.voxel_size) * self.voxel_size
        y_grid = np.round(points[:, 1] / self.voxel_size) * self.voxel_size
        unique_positions = set(zip(x_grid, y_grid))
        
        return len(unique_positions) * (self.voxel_size ** 2)
    
    def _save_points_to_las(self, points: np.ndarray, file_path: Union[str, Path]) -> None:
        """
        Save points to LAS file.
        
        Args:
            points: Array of points
            file_path: Output file path
        """
        if len(points) == 0:
            print(f"No points to save to {file_path}")
            return
            
        try:
            # Create new LAS file
            header = laspy.LasHeader(point_format=3, version="1.4")
            las = laspy.LasData(header)
            
            # Set coordinates
            las.x = points[:, 0]
            las.y = points[:, 1]
            las.z = points[:, 2]
            
            # Set classification
            las.classification = points[:, 3].astype(np.uint8)
            
            # Set RGB if available
            if points.shape[1] >= 7:
                # Scale RGB values to full range (0-65535)
                las.red = (points[:, 4] * 65535).astype(np.uint16)
                las.green = (points[:, 5] * 65535).astype(np.uint16)
                las.blue = (points[:, 6] * 65535).astype(np.uint16)
            
            # Write to file
            las.write(file_path)
            print(f"Saved {len(points)} points to {file_path}")
            
        except Exception as e:
            print(f"Error saving points to LAS file: {str(e)}")
    
    def plot_hemiphotos(self, 
                       rings=None, 
                       segments=None, 
                       ring_color=None, 
                       segment_color=None,
                       view_direction=None,
                       point_size=None,
                       leaf_color=None,
                       wood_color=None) -> None:
        """
        Plot 2D hemispherical photos for selected camera positions with customizable rings and segments.

        Args:
            rings: Number of concentric rings to display (0-90 degrees)
            segments: Number of radial segments to display
            ring_color: Color for zenith angle rings
            segment_color: Color for azimuth segments
            view_direction: Direction of view ('bottom-up' or 'top-down')
            point_size: Size of points in the visualization (in pixels)
            leaf_color: Custom color for leaf points
            wood_color: Custom color for wood points
        """
        if not self.point_clouds:
            print("No hemiphoto point clouds available for plotting")
            return

        # Use configuration values if not specified in function call
        if rings is None:
            rings = self.hemiphoto_config.get('plot_rings', 6)
        if segments is None:
            segments = self.hemiphoto_config.get('plot_segments', 8)
        if ring_color is None:
            ring_color = self.hemiphoto_config.get('ring_color', 'yellow')
        if segment_color is None:
            segment_color = self.hemiphoto_config.get('segment_color', 'gray')
        if view_direction is None:
            view_direction = self.hemiphoto_config.get('view_direction', 'bottom-up')
        if point_size is None:
            point_size = self.hemiphoto_config.get('point_size', 2)
        if leaf_color is None:
            leaf_color = self.hemiphoto_config.get('leaf_color', 'green')
        if wood_color is None:
            wood_color = self.hemiphoto_config.get('wood_color', 'brown')

        # Create output directory for plots
        plot_dir = Path(self.output_dir) / "plots"
        plot_dir.mkdir(exist_ok=True, parents=True)

        # Determine which camera positions to plot
        if self.plot_campos:
            plot_ids = self.plot_campos
            print(f"Plotting hemiphotos for selected camera positions: {plot_ids}")
        else:
            # Plot all camera positions
            plot_ids = self.point_clouds.keys()
            print(f"Plotting hemiphotos for all camera positions")

        # Process each selected camera position
        for campos_id in plot_ids:
            if campos_id not in self.point_clouds:
                print(f"Warning: No data available for camera position {campos_id}")
                continue

            # Get points for this camera position
            points = self.point_clouds[campos_id]

            if len(points) == 0:
                print(f"Warning: No points in hemiphoto for camera position {campos_id}")
                continue

            # Create figure
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111)

            # Project 3D points to 2D hemispheric projection
            projected_points = self._project_to_hemiphoto(points, campos_id, view_direction)

            # Color the points based on user preference
            if self.color_by == 'rgb' and points.shape[1] >= 7:
                # Color by RGB values
                colors = points[:, 4:7]  # RGB columns
            else:
                # Color by classification using custom colors
                classification = points[:, 3]
                colors = np.zeros((len(classification), 4))  # RGBA

                # Convert leaf_color and wood_color strings to RGBA
                leaf_rgba = mcolors.to_rgba(leaf_color)
                wood_rgba = mcolors.to_rgba(wood_color)

                # Assign colors based on classification
                leaf_mask = classification == 1
                wood_mask = classification == 2
                colors[leaf_mask] = leaf_rgba
                colors[wood_mask] = wood_rgba

            # Plot projected points
            ax.scatter(projected_points[:, 0], projected_points[:, 1], c=colors, s=point_size, alpha=0.7)

            # Add concentric rings for zenith angles
            theta = np.linspace(0, 2*np.pi, 100)
            for i in range(1, rings + 1):
                radius = i / rings  # Normalize to 0-1 for drawing
                zenith_angle = 90 * radius  # Convert to degrees
                x = radius * np.cos(theta)
                y = radius * np.sin(theta)
                ax.plot(x, y, color=ring_color, linestyle='-', linewidth=0.8, alpha=0.7)

                # Add zenith angle label
                if i < rings:  # Don't label the outermost ring to avoid clutter
                    ax.text(radius + 0.02, 0, f"{int(zenith_angle)}°", 
                            color=ring_color, fontsize=8, ha='left', va='center', alpha=0.8)

            # Add radial segments
            for i in range(segments):
                angle = i * (2*np.pi/segments)
                x = [0, np.cos(angle)]
                y = [0, np.sin(angle)]
                ax.plot(x, y, color=segment_color, linestyle='-', linewidth=0.8, alpha=0.7)

                # Add azimuth label
                azimuth = i * (360/segments)
                if azimuth % 45 == 0:  # Only label cardinal and intermediate directions
                    label = f"{int(azimuth)}°"
                    ax.text(1.05*np.cos(angle), 1.05*np.sin(angle), label,
                            color=segment_color, fontsize=8, ha='center', va='center', alpha=0.8)

            # Add circle boundary for fisheye effect
            circle = plt.Circle((0, 0), 1, fill=False, edgecolor='black', linewidth=2)
            ax.add_patch(circle)

            # Set equal aspect ratio
            ax.set_aspect('equal')

            # Set axis limits
            ax.set_xlim(-1.1, 1.1)
            ax.set_ylim(-1.1, 1.1)

            # Add title and labels
            view_text = "Bottom-Up" if view_direction == 'bottom-up' else "Top-Down"
            ax.set_title(f"Hemispherical Photo - Camera Position {campos_id} ({view_text} View)")

            # Add legend
            if self.color_by != 'rgb':
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor=leaf_color, edgecolor='black', label='Leaf'),
                    Patch(facecolor=wood_color, edgecolor='black', label='Wood')
                ]
                ax.legend(handles=legend_elements, loc='upper right')

            # Remove ticks
            ax.set_xticks([])
            ax.set_yticks([])

            # Save figure
            output_path = plot_dir / f"hemiphoto_campos_{campos_id}.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close(fig)

            print(f"Saved hemiphoto plot to {output_path}")
    
    def _project_to_hemiphoto(self, points: np.ndarray, campos_id: int, view_direction: str = 'bottom-up') -> np.ndarray:
        """
        Project 3D points to 2D hemispherical projection.

        Args:
            points: Array of points
            campos_id: Camera position ID
            view_direction: Direction of view ('bottom-up' or 'top-down')

        Returns:
            2D projected points
        """
        # Get camera position
        camera_row = self.camera_positions[self.camera_positions['campos_id'] == campos_id]
        if len(camera_row) == 0:
            raise ValueError(f"Camera position {campos_id} not found")

        camera_pos = np.array([camera_row['x'].iloc[0], camera_row['y'].iloc[0], camera_row['z'].iloc[0]])

        # Vector from camera to each point
        directions = points[:, :3] - camera_pos

        # Calculate spherical coordinates
        r = np.sqrt(np.sum(directions**2, axis=1))

        # Prevent division by zero
        r_xy = np.sqrt(directions[:, 0]**2 + directions[:, 1]**2)
        r_xy = np.where(r_xy < 1e-10, 1e-10, r_xy)

        # Calculate polar and azimuth angles
        theta = np.arccos(directions[:, 2] / r)  # Polar angle (from Z-axis)
        phi = np.arctan2(directions[:, 1], directions[:, 0])  # Azimuth angle

        # Normalize theta to range [0, 1] for fisheye projection
        # 0 is straight up, 1 is 90 degrees from vertical
        theta_norm = theta / (np.pi / 2)

        # Convert to 2D fisheye coordinates
        x = theta_norm * np.cos(phi)
        y = theta_norm * np.sin(phi)

        # For bottom-up view, we flip the projection to simulate looking up
        if view_direction == 'bottom-up':
            # For bottom-up, we need to invert both x and y to get the mirror image
            x = -x
            y = -y

        # Combine into 2D points
        projected_points = np.column_stack((x, y))

        return projected_points
    
    def get_scaling_factors(self) -> Dict[str, float]:
        """
        Get the calculated scaling factors.
        
        Returns:
            Dictionary of scaling factors
        """
        if self.mode in ['granular', 'granular_selected']:
            return self.individual_scaling_factors
        else:
            return self.scaling_factors