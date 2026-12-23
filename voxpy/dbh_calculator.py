"""
DBH (Diameter at Breast Height) calculation module for VoxPy v7.

This module provides robust circle fitting algorithms for calculating tree diameter
at breast height from point cloud data using RANSAC and least squares optimization.
"""

import numpy as np
import warnings
from typing import Tuple, Optional
from scipy.optimize import minimize
import numpy.typing as npt

from .data_models import DBHResult


class DBHCalculator:
    """Helper class for DBH calculations and circle fitting."""
    
    def __init__(self, 
                 height: float = 1.3,
                 window_size: float = 0.1,
                 min_points: int = 10,
                 min_diameter: float = 0.03,
                 max_diameter: float = 0.3,
                 ransac_iterations: int = 100):
        """
        Initialize DBH calculator.
        
        Args:
            height: Height above ground for DBH measurement (default 1.3m)
            window_size: Vertical window size for point selection (default 0.1m)
            min_points: Minimum number of points required for calculation
            min_diameter: Minimum allowed tree diameter in meters (default 0.03m)
            max_diameter: Maximum allowed tree diameter in meters (default 0.3m)
            ransac_iterations: Number of RANSAC iterations for robust fitting
        """
        self.height = height
        self.window_size = window_size
        self.min_points = min_points
        self.min_diameter = min_diameter
        self.max_diameter = max_diameter
        self.ransac_iterations = ransac_iterations
        
        # Calculate radius limits from diameter limits
        self.min_radius = min_diameter / 2
        self.max_radius = max_diameter / 2
    
    def fit_circle_least_squares(self, points: npt.NDArray) -> Tuple[np.ndarray, float, float]:
        """
        Fit circle to points using least squares optimization.
        
        Args:
            points: Nx2 array of point coordinates
            
        Returns:
            Tuple of (center coordinates, radius, fit quality score)
        """
        def objective(params):
            xc, yc, r = params
            distances = np.sqrt((points[:, 0] - xc)**2 + (points[:, 1] - yc)**2)
            return np.sum((distances - r)**2)
        
        # Initial guess using mean point and mean distance
        x_m = np.mean(points[:, 0])
        y_m = np.mean(points[:, 1])
        initial_radius = np.mean(np.sqrt((points[:, 0] - x_m)**2 + 
                                       (points[:, 1] - y_m)**2))
        
        # Optimize
        result = minimize(objective, [x_m, y_m, initial_radius], 
                        method='Nelder-Mead')
        
        if not result.success:
            warnings.warn("Circle fitting optimization did not converge")
            
        xc, yc, r = result.x
        
        # Clip radius to valid range
        r = np.clip(r, self.min_radius, self.max_radius)
        
        quality_score = 1.0 / (1.0 + np.sqrt(result.fun / len(points)))
        
        return np.array([xc, yc]), r, quality_score
    
    def ransac_circle_fit(self, points: npt.NDArray) -> Tuple[np.ndarray, float, float]:
        """
        Fit circle using RANSAC for robust estimation.
        
        Args:
            points: Nx2 array of point coordinates
            
        Returns:
            Tuple of (center coordinates, radius, inlier ratio)
        """
        best_score = 0
        best_center = None
        best_radius = None
        best_inliers = None
        
        if len(points) < 3:
            raise ValueError("Need at least 3 points for circle fitting")
            
        for _ in range(self.ransac_iterations):
            # Randomly sample 3 points
            idx = np.random.choice(len(points), 3, replace=False)
            sample_points = points[idx]
            
            # Fit circle to sample
            try:
                # Calculate circle parameters
                A = np.vstack([2*sample_points[:,0], 2*sample_points[:,1], np.ones(3)]).T
                b = sample_points[:,0]**2 + sample_points[:,1]**2
                x = np.linalg.solve(A, b)
                center = x[:2]
                radius = np.sqrt(x[2] + center[0]**2 + center[1]**2)
                
                # Check if radius is within valid range
                if self.min_radius <= radius <= self.max_radius:
                    # Count inliers
                    distances = np.sqrt(np.sum((points - center)**2, axis=1))
                    inliers = np.abs(distances - radius) < 0.02  # 2cm threshold
                    inlier_ratio = np.sum(inliers) / len(points)
                    
                    if inlier_ratio > best_score:
                        best_score = inlier_ratio
                        best_center = center
                        best_radius = radius
                        best_inliers = inliers
                    
            except Exception:
                continue
                
        if best_center is None:
            raise ValueError("RANSAC fitting failed - no valid circles found within diameter limits")
            
        # Final fit using all inliers
        center, radius, quality = self.fit_circle_least_squares(points[best_inliers])
        
        # Final check of radius limits
        if not (self.min_radius <= radius <= self.max_radius):
            raise ValueError(f"Final radius {radius:.3f}m outside valid range " 
                           f"({self.min_radius:.3f}m - {self.max_radius:.3f}m)")
            
        return center, radius, quality
    
    def calculate_dbh(self, points: npt.NDArray) -> Optional[DBHResult]:
        """
        Calculate DBH from point cloud data.
        
        Args:
            points: Nx4 array with columns [x, y, z, classification]
            
        Returns:
            DBHResult object or None if calculation fails
        """
        try:
            # Get wood points
            wood_mask = points[:, 3] == 2
            if not np.any(wood_mask):
                raise ValueError("No wood points found")
                
            wood_points = points[wood_mask]
            
            # Get reference height
            z_min = np.min(wood_points[:, 2])
            dbh_height = z_min + self.height
            
            # Get points at breast height
            dbh_mask = (wood_points[:, 2] >= dbh_height - self.window_size/2) & \
                      (wood_points[:, 2] <= dbh_height + self.window_size/2)
            dbh_points = wood_points[dbh_mask]
            
            if len(dbh_points) < self.min_points:
                raise ValueError(
                    f"Insufficient points at DBH height: {len(dbh_points)}")
            
            # Project to 2D
            points_2d = dbh_points[:, :2]
            
            # Fit circle with RANSAC
            center, radius, quality = self.ransac_circle_fit(points_2d)
            diameter = 2 * radius
            
            # Final diameter check
            if not (self.min_diameter <= diameter <= self.max_diameter):
                raise ValueError(f"Calculated diameter {diameter:.3f}m outside valid range "
                               f"({self.min_diameter:.3f}m - {self.max_diameter:.3f}m)")
            
            return DBHResult(
                diameter=diameter,
                center=tuple(center),
                points_used=dbh_points,
                quality_score=quality,
                height=dbh_height,
                window_size=self.window_size
            )
            
        except Exception as e:
            warnings.warn(f"Error calculating DBH: {str(e)}")
            return None