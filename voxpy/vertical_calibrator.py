"""
Vertical profile calibration module for VoxPy v7.

This module handles vertical profile calibration against comparison models,
allowing VoxPy results to be calibrated against reference datasets from
AmapVox, VoxLAD, and VoxPy models.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import Optional, Dict, List
from scipy.interpolate import interp1d

from .data_models import VerticalProfile, CalibrationModel


class DatumMismatchError(ValueError):
    """A reference field is not in the vertical frame of the VoxPy density field."""


class VerticalProfileCalibrator:
    """Handler for vertical profile calibration against comparison models."""

    def __init__(self, voxel_size: float = 0.25, layer_thickness: float = 0.25,
                 scaling_bounds: Dict[str, float] = None):
        """
        Initialize the calibrator.

        Args:
            voxel_size: Voxel size in meters
            layer_thickness: Layer thickness for vertical profiles in meters
            scaling_bounds: Dictionary with 'lower' and 'upper' bounds for scaling factors
        """
        self.voxel_size = voxel_size
        self.layer_thickness = layer_thickness
        self.scaling_bounds = scaling_bounds or {'lower': 0.1, 'upper': 10.0} # Added default bounds
        self.calibration_models = {}
        self.density_type_models = {'lad': [], 'wad': [], 'pad': []}
        self.manual_scaling_factors = {}
        self.reference_datum_offsets = {}
        self.cross_field_offsets = {}

    @staticmethod
    def _voxlad_header_rows(file_path: Path) -> int:
        """1 when a VoxLAD file starts with a header line, 0 when its first line is a voxel row."""
        with open(file_path, 'r') as handle:
            first_line = handle.readline().split()
        try:
            [float(value) for value in first_line]
        except ValueError:
            return 1
        return 0

    @staticmethod
    def _read_native_xyz(file_path: Path, model_type: str) -> pd.DataFrame:
        """Voxel coordinates of a reference file exactly as written, one row per file row."""
        if model_type.lower() == 'voxlad':
            native = pd.read_csv(file_path, sep=r'\s+', header=None, usecols=[0, 1, 2],
                                 skiprows=VerticalProfileCalibrator._voxlad_header_rows(file_path))
            native.columns = ['x', 'y', 'z']
            return native
        return pd.read_csv(file_path, usecols=['x', 'y', 'z'])

    def reference_datum_offset(self, file_path: Path, model_type: str, data: pd.DataFrame) -> float:
        """
        Vertical offset (m) of loaded reference voxels from the file's native frame.

        The VoxPy density field uses the raw point-cloud z values, and a
        reference file is written in that same frame. The only shift a loader
        may apply is a voxel-convention one (VoxLAD lower corner to voxel
        centre, half a voxel). Returns the signed offset of largest magnitude.
        """
        native_z = self._read_native_xyz(file_path, model_type)['z']
        offsets = (data['z'] - native_z.loc[data.index]).to_numpy()
        return float(offsets[np.argmax(np.abs(offsets))])

    def _check_reference_datum(self, model_id: str, file_path: Path, model_type: str,
                               data: pd.DataFrame) -> None:
        """Fail the run when a reference field is loaded more than one voxel off its native frame."""
        offset = self.reference_datum_offset(file_path, model_type, data)
        if abs(offset) > self.voxel_size:
            raise DatumMismatchError(
                f"Reference field '{model_id}' ({file_path}) is loaded {offset:+.3f} m from its "
                f"native vertical frame, which is the frame of the VoxPy density field; "
                f"the limit is one voxel ({self.voxel_size} m)."
            )
        self.reference_datum_offsets[model_id] = offset

    def _check_cross_field_datum(self, model_name: str) -> None:
        """Fail the run when the density fields of one model are not on one vertical datum."""
        model_ids = {density_type: f"{model_name}_{density_type}" for density_type in ['lad', 'wad', 'pad']
                     if f"{model_name}_{density_type}" in self.calibration_models}
        offsets = cross_field_offsets(
            {density_type: self.calibration_models[model_id].data for density_type, model_id in model_ids.items()},
            self.voxel_size)
        raise_on_cross_field_offset(offsets, self.voxel_size, f"calibration model '{model_name}'")
        for density_type, offset in offsets.items():
            self.cross_field_offsets[model_ids[density_type]] = offset

    @staticmethod
    def _trim_profile_to_nonzero_range(profile: 'VerticalProfile') -> 'VerticalProfile':
        """
        Trim a vertical profile to the contiguous height range that has nonzero density.

        FIX(fn-1.1c): Outlier points above the true canopy extend the VoxPy
        profile into height layers with zero density.  When the overlap region
        between VoxPy and the calibration target is computed using the full
        height range of both profiles, ``interp1d`` linearly interpolates
        between the last nonzero VoxPy layer and the zero-density layers above
        it, producing tiny intermediate values.  Because the target profile
        still has meaningful density at those heights, the ratio
        ``target / tiny_value`` yields extreme scaling factors (e.g. 33x+).

        This method restricts the profile to the height range
        ``[first_nonzero_layer, last_nonzero_layer]``, so that the overlap
        computation never sees the zero-density "tail" introduced by outliers.

        Args:
            profile: The vertical profile to trim.

        Returns:
            A new VerticalProfile spanning only the nonzero density range.
            If the profile is empty or entirely zero, returns it unchanged.
        """
        if len(profile.heights) == 0 or len(profile.density_values) == 0:
            return profile

        nonzero_mask = profile.density_values > 0
        if not np.any(nonzero_mask):
            return profile

        nonzero_indices = np.where(nonzero_mask)[0]
        first_idx = nonzero_indices[0]
        last_idx = nonzero_indices[-1]

        return VerticalProfile(
            heights=profile.heights[first_idx:last_idx + 1],
            density_values=profile.density_values[first_idx:last_idx + 1],
            layer_thickness=profile.layer_thickness
        )
    
    def load_calibration_model(self, model_name: str, model_config: Dict, model_type: str) -> bool:
        """
        Load a calibration model from file(s), supporting both old and new configuration formats.
        
        Args:
            model_name: Name identifier for the model
            model_config: Model configuration dictionary
            model_type: Type of model ('amapvox', 'voxlad', 'voxpy')
            
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            loaded_any = False
            
            # Check if using new file_paths format (density-specific) or old file_path format
            if 'file_paths' in model_config:
                # New format with density-specific file paths
                file_paths = model_config['file_paths']
                
                for density_type in ['lad', 'wad', 'pad']:
                    if density_type in file_paths:
                        file_path = Path(file_paths[density_type])
                        
                        if not file_path.exists():
                            print(f"Warning: Calibration model file not found for {model_name} {density_type.upper()}: {file_path}")
                            continue
                        
                        print(f"Loading calibration model '{model_name}' for {density_type.upper()} from {file_path.name}")
                        
                        # Load data based on model type
                        data = self._load_model_data(file_path, model_type)
                        
                        if data is None or len(data) == 0:
                            print(f"Warning: No valid data loaded from calibration model '{model_name}' for {density_type.upper()}")
                            continue
                        
                        model_id = f"{model_name}_{density_type}"
                        self._check_reference_datum(model_id, file_path, model_type, data)

                        # Calculate vertical profile
                        vertical_profile = self._calculate_vertical_profile(data)
                        
                        # Store calibration model with density-specific identifier
                        self.calibration_models[model_id] = CalibrationModel(
                            name=model_id,
                            file_path=str(file_path),
                            data=data,
                            vertical_profile=vertical_profile
                        )
                        
                        # Track which models are available for each density type
                        self.density_type_models[density_type].append(model_id)
                        
                        print(f"Successfully loaded calibration model '{model_name}' for {density_type.upper()} with {len(data)} voxels")
                        print(f"Vertical profile range: {vertical_profile.heights.min():.2f}m to {vertical_profile.heights.max():.2f}m")
                        
                        loaded_any = True

                if loaded_any:
                    self._check_cross_field_datum(model_name)

            elif 'file_path' in model_config:
                # Old format with single file path (backward compatibility)
                file_path = Path(model_config['file_path'])
                
                if not file_path.exists():
                    print(f"Warning: Calibration model file not found: {file_path}")
                    return False
                
                print(f"Loading calibration model '{model_name}' from {file_path.name}")
                
                # Load data based on model type
                data = self._load_model_data(file_path, model_type)
                
                if data is None or len(data) == 0:
                    print(f"Warning: No valid data loaded from calibration model '{model_name}'")
                    return False
                
                self._check_reference_datum(model_name, file_path, model_type, data)

                # Calculate vertical profile
                vertical_profile = self._calculate_vertical_profile(data)
                
                # Store calibration model
                self.calibration_models[model_name] = CalibrationModel(
                    name=model_name,
                    file_path=str(file_path),
                    data=data,
                    vertical_profile=vertical_profile
                )
                
                # For old format, assume it applies to all density types
                for density_type in ['lad', 'wad', 'pad']:
                    self.density_type_models[density_type].append(model_name)
                
                print(f"Successfully loaded calibration model '{model_name}' with {len(data)} voxels")
                print(f"Vertical profile range: {vertical_profile.heights.min():.2f}m to {vertical_profile.heights.max():.2f}m")
                
                loaded_any = True
            
            else:
                print(f"Warning: Calibration model '{model_name}' missing both 'file_path' and 'file_paths'")
                return False
            
            return loaded_any

        except DatumMismatchError:
            raise
        except Exception as e:
            print(f"Error loading calibration model '{model_name}': {str(e)}")
            return False
    
    def _load_model_data(self, file_path: Path, model_type: str) -> Optional[pd.DataFrame]:
        """Load model data based on type."""
        if model_type.lower() == 'amapvox':
            return self._load_amapvox_data(file_path)
        elif model_type.lower() == 'voxlad':
            return self._load_voxlad_data(file_path)
        elif model_type.lower() == 'voxpy':
            return self._load_voxpy_data(file_path)
        else:
            print(f"Warning: Unknown model type '{model_type}'")
            return None
    
    def load_manual_scaling_factors(self, manual_config: Dict) -> bool:
        """
        Load manual scaling factors from CSV files.
        
        Args:
            manual_config: Manual scaling factors configuration dictionary
            
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            file_paths = manual_config.get('file_paths', {})
            interpolation_method = manual_config.get('interpolation_method', 'stretch')
            extrapolation_window = manual_config.get('extrapolation_window', 5)

            loaded_any = False

            for density_type in ['lad', 'wad', 'pad']:
                if density_type in file_paths:
                    file_path = Path(file_paths[density_type])

                    if not file_path.exists():
                        print(f"Warning: Manual scaling factors file not found for {density_type.upper()}: {file_path}")
                        continue

                    print(f"Loading manual scaling factors for {density_type.upper()} from {file_path.name}")

                    # Load CSV file
                    try:
                        df = pd.read_csv(file_path)

                        # Validate required columns
                        if 'height_m' not in df.columns or 'scaling_factor' not in df.columns:
                            print(f"Warning: Manual scaling factors file for {density_type.upper()} missing required columns 'height_m' and 'scaling_factor'")
                            continue

                        # Convert to dictionary
                        scaling_factors = dict(zip(df['height_m'], df['scaling_factor']))

                        # Store with interpolation method and extrapolation window
                        self.manual_scaling_factors[density_type] = {
                            'factors': scaling_factors,
                            'interpolation_method': interpolation_method,
                            'extrapolation_window': extrapolation_window
                        }
                        
                        print(f"Successfully loaded {len(scaling_factors)} manual scaling factors for {density_type.upper()}")
                        print(f"Height range: {min(scaling_factors.keys()):.2f}m to {max(scaling_factors.keys()):.2f}m")
                        print(f"Scaling factor range: {min(scaling_factors.values()):.3f} to {max(scaling_factors.values()):.3f}")
                        
                        loaded_any = True
                        
                    except Exception as e:
                        print(f"Error loading manual scaling factors for {density_type.upper()}: {str(e)}")
                        continue
            
            if loaded_any:
                print(f"Manual scaling factors loaded with interpolation method: {interpolation_method}")
            
            return loaded_any
            
        except Exception as e:
            print(f"Error loading manual scaling factors: {str(e)}")
            return False
    
    def get_manual_scaling_factors(self, density_type: str, heights: np.ndarray,
                                    data_z_range: tuple = None) -> Dict[float, float]:
        """
        Get interpolated manual scaling factors for specified heights.

        Six interpolation methods are available, configured via the
        ``interpolation_method`` key in ``manual_z_scale_factors``:

        **last_value** — Step function (no interpolation).
            Uses the factor from the nearest lower calibration height.
            Outside range: clamps to the single first/last factor value.

        **boundary_clamp** — Direct linear interpolation within the calibration
            range. Outside range: clamps to the single first/last boundary
            factor value. Simple and conservative, but produces an inflection
            (slope discontinuity) at the calibration boundary.

        **boundary_mean** — Direct linear interpolation within the calibration
            range. Outside range: clamps to the windowed mean of the first/last
            ``extrapolation_window`` factor values. Reduces noise sensitivity
            at the boundary compared to ``boundary_clamp``, but still produces
            an inflection.

        **height_normalized** — Full-height normalized stretch. Each voxel
            height is normalized to [0, 1] within the tree's z range, then
            mapped into the calibration factor height range. Preserves the
            factor curve *shape* across any tree height, but remaps ALL heights
            including those within the calibration range, which can distort the
            profile when calibration factors are height-specific (e.g., TLS
            occlusion corrections). Requires ``data_z_range`` to be provided.

        **slope_extrapolation** — Direct linear interpolation within the
            calibration range (factors applied at their physically meaningful
            heights). Outside range: linear extrapolation using the boundary
            slope estimated from the last/first ``extrapolation_window`` data
            points via least-squares regression. Provides C1-continuous
            extrapolation that smoothly continues the factor curve's natural
            trend. Extrapolated factors are clamped to
            ``scaling_factor_bounds.lower``. **Caution**: when the calibration
            curve has a steep declining slope at the upper boundary (common
            with TLS reference trees), extrapolation can push factors below 1.0,
            producing calibrated densities lower than the uncalibrated baseline.

        **boundary_taper** — Direct linear interpolation within the calibration
            range. Outside range: smooth cosine taper from the boundary factor
            toward 1.0 (no correction) at the tree top/base. **(Recommended)**

            Physical rationale: TLS occlusion correction factors should always
            be >= 1.0 (the scanner underestimates, never overestimates, canopy
            density). At the treetop, occlusion is minimal so the factor should
            approach 1.0. The cosine taper provides a C1-continuous transition
            that is adaptive to each tree's height — short trees get a rapid
            taper, tall trees get a gradual one.

            Requires ``data_z_range`` to be provided (available automatically
            in the per-tree processing pipeline). Falls back to
            ``boundary_clamp`` behaviour if tree range is not available.

        The legacy name ``stretch`` is accepted as an alias for
        ``slope_extrapolation``.

        Args:
            density_type: Density type ('lad', 'wad', 'pad')
            heights: Array of heights to get scaling factors for
            data_z_range: Optional (z_min, z_max) of the current tree. Required
                for 'height_normalized' and 'boundary_taper' modes. Ignored by
                other modes.

        Returns:
            Dictionary mapping height to scaling factor
        """
        if density_type not in self.manual_scaling_factors:
            return {}

        manual_data = self.manual_scaling_factors[density_type]
        stored_factors = manual_data['factors']
        interpolation_method = manual_data['interpolation_method']
        extrapolation_window = manual_data.get('extrapolation_window', 5)

        if not stored_factors:
            return {}

        # Get sorted height and factor arrays
        stored_heights = np.array(sorted(stored_factors.keys()))
        stored_scaling_factors = np.array([stored_factors[h] for h in stored_heights])

        cal_min = stored_heights.min()
        cal_max = stored_heights.max()
        lower_bound = self.scaling_bounds.get('lower', 0.1)
        n = len(stored_scaling_factors)

        # Pre-compute boundary values used by multiple methods
        upper_boundary_factor = float(stored_scaling_factors[-1])
        lower_boundary_factor = float(stored_scaling_factors[0])

        # Pre-compute windowed mean (used by boundary_mean)
        upper_window = min(extrapolation_window, n)
        lower_window = min(extrapolation_window, n)
        upper_mean_factor = float(np.mean(stored_scaling_factors[-upper_window:]))
        lower_mean_factor = float(np.mean(stored_scaling_factors[:lower_window]))

        # Pre-compute boundary slopes (used by slope_extrapolation)
        if upper_window >= 2:
            upper_slope = float(np.polyfit(stored_heights[-upper_window:],
                                           stored_scaling_factors[-upper_window:], 1)[0])
        else:
            upper_slope = 0.0
        if lower_window >= 2:
            lower_slope = float(np.polyfit(stored_heights[:lower_window],
                                           stored_scaling_factors[:lower_window], 1)[0])
        else:
            lower_slope = 0.0

        # Resolve legacy alias
        method = interpolation_method
        if method == 'stretch':
            method = 'slope_extrapolation'

        # Initialize result dictionary
        result_factors = {}

        for height in heights:

            # ── last_value ──────────────────────────────────────────────
            # Step function: nearest lower calibration height value.
            # Outside range: single boundary value.
            if method == 'last_value':
                if height in stored_factors:
                    result_factors[height] = stored_factors[height]
                elif height < cal_min:
                    result_factors[height] = lower_boundary_factor
                elif height > cal_max:
                    result_factors[height] = upper_boundary_factor
                else:
                    idx = np.searchsorted(stored_heights, height) - 1
                    result_factors[height] = stored_scaling_factors[idx]

            # ── boundary_clamp ──────────────────────────────────────────
            # Linear interpolation within range.
            # Outside range: clamp to single boundary value.
            elif method == 'boundary_clamp':
                result_factors[height] = float(
                    np.interp(height, stored_heights, stored_scaling_factors)
                )

            # ── boundary_mean ───────────────────────────────────────────
            # Linear interpolation within range.
            # Outside range: clamp to windowed mean of boundary factors.
            elif method == 'boundary_mean':
                if cal_min <= height <= cal_max:
                    result_factors[height] = float(
                        np.interp(height, stored_heights, stored_scaling_factors)
                    )
                elif height > cal_max:
                    result_factors[height] = upper_mean_factor
                else:
                    result_factors[height] = lower_mean_factor

            # ── height_normalized ───────────────────────────────────────
            # Full-height normalized stretch: maps ALL voxel heights through
            # [0,1] within the tree's z range into the calibration range.
            # WARNING: remaps heights within the calibration range, which
            # distorts profiles when factors are tied to absolute heights.
            elif method == 'height_normalized':
                if data_z_range is not None:
                    tree_z_min, tree_z_max = data_z_range
                    tree_range = tree_z_max - tree_z_min
                    if tree_range > 0:
                        t = (height - tree_z_min) / tree_range
                        t = np.clip(t, 0.0, 1.0)
                        cal_height = cal_min + t * (cal_max - cal_min)
                        result_factors[height] = float(
                            np.interp(cal_height, stored_heights, stored_scaling_factors)
                        )
                    else:
                        result_factors[height] = float(np.mean(stored_scaling_factors))
                else:
                    # No z range provided — fall back to boundary clamping
                    result_factors[height] = float(
                        np.interp(height, stored_heights, stored_scaling_factors)
                    )

            # ── slope_extrapolation ─────────────────────────────────────
            # Linear interpolation within range (factors at actual heights).
            # Outside range: linear extrapolation from boundary slope,
            # clamped to scaling_factor_bounds.lower.
            # CAUTION: steep boundary slopes (common with TLS data) can push
            # factors below 1.0, producing calibrated densities lower than
            # the uncalibrated baseline. Consider boundary_taper instead.
            elif method == 'slope_extrapolation':
                if cal_min <= height <= cal_max:
                    result_factors[height] = float(
                        np.interp(height, stored_heights, stored_scaling_factors)
                    )
                elif height > cal_max:
                    extrapolated = upper_boundary_factor + upper_slope * (height - cal_max)
                    result_factors[height] = float(max(extrapolated, lower_bound))
                else:
                    extrapolated = lower_boundary_factor + lower_slope * (height - cal_min)
                    result_factors[height] = float(max(extrapolated, lower_bound))

            # ── boundary_taper (recommended) ───────────────────────────
            # Linear interpolation within calibration range (factors at
            # their actual, physically meaningful heights).
            # Outside range: smooth cosine taper from the boundary factor
            # toward 1.0 (no correction) at the tree top/base.
            #
            # Physical rationale:
            #   - TLS always underestimates canopy density → factor >= 1.0
            #   - At the treetop, occlusion is minimal → factor → 1.0
            #   - The cosine taper is C1-continuous (zero derivative at
            #     both the calibration boundary and the tree top), producing
            #     a smooth transition with no inflection
            #   - The taper distance adapts to each tree's height: a tree
            #     barely above the range gets a short, gentle taper; a tree
            #     far above gets a longer, more gradual one
            #
            # Requires data_z_range. Falls back to boundary_clamp if not
            # available.
            elif method == 'boundary_taper':
                if cal_min <= height <= cal_max:
                    # Within calibration range: direct interpolation
                    result_factors[height] = float(
                        np.interp(height, stored_heights, stored_scaling_factors)
                    )
                elif height > cal_max:
                    # Above calibration range: taper toward 1.0 at tree top
                    if data_z_range is not None and data_z_range[1] > cal_max:
                        tree_top = data_z_range[1]
                        extrapolation_distance = tree_top - cal_max
                        t = min((height - cal_max) / extrapolation_distance, 1.0)
                        # Cosine taper: smooth S-curve from boundary factor to 1.0
                        # At t=0: weight=0 → factor = boundary_factor
                        # At t=1: weight=1 → factor = 1.0
                        cosine_weight = 0.5 * (1.0 - np.cos(np.pi * t))
                        factor = upper_boundary_factor + (1.0 - upper_boundary_factor) * cosine_weight
                        result_factors[height] = float(max(factor, 1.0))
                    else:
                        # No tree range info: fall back to boundary clamp
                        result_factors[height] = float(max(upper_boundary_factor, 1.0))
                else:
                    # Below calibration range: taper toward 1.0 at tree base
                    if data_z_range is not None and data_z_range[0] < cal_min:
                        tree_base = data_z_range[0]
                        extrapolation_distance = cal_min - tree_base
                        t = min((cal_min - height) / extrapolation_distance, 1.0)
                        cosine_weight = 0.5 * (1.0 - np.cos(np.pi * t))
                        factor = lower_boundary_factor + (1.0 - lower_boundary_factor) * cosine_weight
                        result_factors[height] = float(max(factor, 1.0))
                    else:
                        # No tree range info: fall back to boundary clamp
                        result_factors[height] = float(max(lower_boundary_factor, 1.0))

        return result_factors
    
    def _load_amapvox_data(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Load AmapVox format data."""
        try:
            df = pd.read_csv(file_path)
            
            # Standardize column names - AmapVox typically has 'pad' column
            density_cols = ['pad', 'lad', 'wad']
            density_col = None
            
            for col in density_cols:
                if col in df.columns:
                    density_col = col
                    break
            
            if density_col is None:
                print(f"Warning: No recognized density column found in AmapVox file")
                return None
            
            # Ensure required columns exist
            required_cols = ['x', 'y', 'z']
            if not all(col in df.columns for col in required_cols):
                print(f"Warning: Missing required columns in AmapVox file")
                return None
            
            # Keep original Z coordinates to match VoxPy point cloud coordinate system.
            # Previously normalized to start from 0, but this caused height mismatch with
            # VoxPy profiles which use the raw point cloud Z values.

            # Rename density column to standardized name
            df['density'] = df[density_col]

            # Filter out zero density values
            df = df[df['density'] > 0]

            return df[['x', 'y', 'z', 'density']]

        except Exception as e:
            print(f"Error loading AmapVox data: {str(e)}")
            return None

    def _load_voxlad_data(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Load VoxLAD format data.

        VoxLAD outputs voxel coordinates as the lower corner (x_min, y_min,
        z_min) of each voxel, NOT the voxel center.  VoxPy uses voxel-center
        coordinates internally.  To align the two grids we detect the VoxLAD
        voxel size from the Z spacing and shift all coordinates by half a
        voxel so that VoxLAD positions represent true voxel centers—matching
        VoxPy's convention.
        """
        try:
            df = pd.read_csv(file_path, delim_whitespace=True,
                             skiprows=self._voxlad_header_rows(file_path), names=[
                'x', 'y', 'z',
                'lad_1', 'percent_explored_1',
                'lad_2', 'percent_explored_2',
                'lad_3', 'percent_explored_3',
                'best_scan'
            ])

            # Use LAD from best scan
            df['density'] = df.apply(lambda row: row[f'lad_{int(row.best_scan)}'], axis=1)

            # Convert VoxLAD bottom-edge coordinates to voxel centers.
            # VoxLAD's output format writes (x_min, y_min, z_min) — the lower
            # corner of each voxel.  VoxPy stores voxel *centers* (x + vs/2,
            # y + vs/2, z + vs/2).  Without this correction the VoxLAD profile
            # is shifted down by half a voxel (0.125 m for 0.25 m voxels),
            # which misaligns the calibration factors with VoxPy height layers.
            #
            # Detect VoxLAD voxel size from the Z spacing of unique sorted
            # values (robust to missing layers because we take the minimum
            # non-zero step).
            unique_z = np.sort(df['z'].unique())
            if len(unique_z) > 1:
                z_diffs = np.diff(unique_z)
                voxlad_voxel_size = np.min(z_diffs[z_diffs > 1e-6])
            else:
                # Fallback: use VoxPy's configured voxel size
                voxlad_voxel_size = self.voxel_size

            half_voxel = voxlad_voxel_size / 2.0
            df['x'] = df['x'] + half_voxel
            df['y'] = df['y'] + half_voxel
            df['z'] = df['z'] + half_voxel

            # Filter out zero density values
            df = df[df['density'] > 0]

            return df[['x', 'y', 'z', 'density']]

        except Exception as e:
            print(f"Error loading VoxLAD data: {str(e)}")
            return None
    
    def _load_voxpy_data(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Load VoxPy format data."""
        try:
            df = pd.read_csv(file_path)
            
            # Handle different VoxPy column naming conventions
            density_cols = ['pad', 'lad', 'wad', 'density_value']
            density_col = None
            
            for col in density_cols:
                if col in df.columns:
                    density_col = col
                    break
            
            if density_col is None:
                print(f"Warning: No recognized density column found in VoxPy file")
                return None
            
            # Ensure required columns exist
            required_cols = ['x', 'y', 'z']
            if not all(col in df.columns for col in required_cols):
                print(f"Warning: Missing required columns in VoxPy file")
                return None
            
            # Keep original Z coordinates to match VoxPy point cloud coordinate system.
            # Previously normalized to start from 0, but this caused height mismatch with
            # VoxPy profiles which use the raw point cloud Z values.

            # Rename density column to standardized name
            df['density'] = df[density_col]

            # Filter out zero density values
            df = df[df['density'] > 0]

            return df[['x', 'y', 'z', 'density']]

        except Exception as e:
            print(f"Error loading VoxPy data: {str(e)}")
            return None
    
    def _calculate_vertical_profile(self, data: pd.DataFrame) -> VerticalProfile:
        """Calculate vertical density profile from data."""
        if len(data) == 0:
            return VerticalProfile(
                heights=np.array([]),
                density_values=np.array([]),
                layer_thickness=self.layer_thickness
            )
        
        z_min = data['z'].min()
        z_max = data['z'].max()
        
        # Create height bins
        heights = np.arange(z_min, z_max + self.layer_thickness, self.layer_thickness)
        density_profile = np.zeros(len(heights) - 1)
        
        # Calculate mean density for each layer
        for i in range(len(heights) - 1):
            layer_mask = (data['z'] >= heights[i]) & (data['z'] < heights[i + 1])
            if np.any(layer_mask):
                density_profile[i] = data.loc[layer_mask, 'density'].mean()
        
        return VerticalProfile(
            heights=heights[:-1],
            density_values=density_profile,
            layer_thickness=self.layer_thickness
        )
    
    def get_target_vertical_profile(self, density_type: str) -> Optional[VerticalProfile]:
        """
        Calculate target vertical profile by averaging calibration models for specific density type.
        
        Args:
            density_type: Type of density ('lad', 'wad', 'pad')
            
        Returns:
            Target vertical profile or None if no calibration models
        """
        # Get models available for this density type
        available_models = self.density_type_models.get(density_type, [])
        
        if not available_models:
            print(f"Warning: No calibration models available for {density_type.upper()}")
            return None
        
        print(f"\nCalculating target vertical profile for {density_type.upper()} using {len(available_models)} calibration models:")
        for model_id in available_models:
            print(f"  - {model_id}")
        
        # Find common height range
        min_heights = []
        max_heights = []
        
        for model_id in available_models:
            if model_id in self.calibration_models:
                model = self.calibration_models[model_id]
                if len(model.vertical_profile.heights) > 0:
                    min_heights.append(model.vertical_profile.heights.min())
                    max_heights.append(model.vertical_profile.heights.max())
        
        if not min_heights:
            print(f"Warning: No valid vertical profiles found in calibration models for {density_type.upper()}")
            return None
        
        common_z_min = max(min_heights)  # Use maximum of minimums for overlap
        common_z_max = min(max_heights)  # Use minimum of maximums for overlap
        
        if common_z_min >= common_z_max:
            print(f"Warning: No overlapping height range found between calibration models for {density_type.upper()}")
            return None
        
        print(f"Common height range: {common_z_min:.2f}m to {common_z_max:.2f}m")
        
        # Create common height grid
        common_heights = np.arange(common_z_min, common_z_max + self.layer_thickness, self.layer_thickness)
        
        # Interpolate and average profiles
        averaged_profile = np.zeros(len(common_heights) - 1)
        valid_models = 0
        
        for model_id in available_models:
            if model_id not in self.calibration_models:
                continue
                
            model = self.calibration_models[model_id]
            profile = model.vertical_profile
            
            if len(profile.heights) == 0 or len(profile.density_values) == 0:
                print(f"  Skipping {model_id}: empty profile")
                continue
            
            # Interpolate to common height grid
            try:
                # Use only non-zero values for interpolation
                valid_mask = profile.density_values > 0
                if not np.any(valid_mask):
                    print(f"  Skipping {model_id}: no non-zero density values")
                    continue
                
                valid_heights = profile.heights[valid_mask]
                valid_densities = profile.density_values[valid_mask]
                
                # Extend the range if needed
                if valid_heights.min() > common_z_min or valid_heights.max() < common_z_max:
                    # Pad with zeros at boundaries
                    extended_heights = np.concatenate([
                        [common_z_min - self.layer_thickness],
                        valid_heights,
                        [common_z_max + self.layer_thickness]
                    ])
                    extended_densities = np.concatenate([
                        [0],
                        valid_densities,
                        [0]
                    ])
                else:
                    extended_heights = valid_heights
                    extended_densities = valid_densities
                
                # Interpolate
                interp_func = interp1d(extended_heights, extended_densities, 
                                     kind='linear', bounds_error=False, fill_value=0)
                
                layer_centers = common_heights[:-1] + self.layer_thickness / 2
                interpolated_values = interp_func(layer_centers)
                
                # Add to average
                averaged_profile += interpolated_values
                valid_models += 1
                
                print(f"  Included {model_id}: max density = {valid_densities.max():.3f}")
                
            except Exception as e:
                print(f"  Error interpolating {model_id}: {str(e)}")
                continue
        
        if valid_models == 0:
            print(f"Warning: No valid calibration models could be processed for {density_type.upper()}")
            return None
        
        # Calculate average
        averaged_profile /= valid_models
        
        # Remove layers below minimum density threshold
        min_density_threshold = 0.001
        valid_layers = averaged_profile > min_density_threshold
        
        if not np.any(valid_layers):
            print(f"Warning: No layers above minimum density threshold in averaged profile for {density_type.upper()}")
            return None
        
        target_profile = VerticalProfile(
            heights=common_heights[:-1][valid_layers],
            density_values=averaged_profile[valid_layers],
            layer_thickness=self.layer_thickness
        )
        
        print(f"Target profile created with {len(target_profile.heights)} layers")
        print(f"Target profile density range: {target_profile.density_values.min():.3f} to {target_profile.density_values.max():.3f}")
        
        return target_profile
    
    def calculate_vertical_calibration_factors(self, voxpy_profile: VerticalProfile,
                                              target_profile: VerticalProfile,
                                              density_type: str,
                                              calibration_mode: str = 'multiplicative') -> Dict[str, Dict[float, float]]:
        """
        Calculate height-specific calibration factors to match target profile.

        Supports three modes:
        - multiplicative: scale_factor = target / voxpy (original behavior)
        - additive: offset = target - voxpy
        - hybrid: both scale_factor AND offset computed

        Args:
            voxpy_profile: VoxPy vertical profile to be calibrated
            target_profile: Target profile from calibration models
            density_type: Type of density being calibrated
            calibration_mode: 'multiplicative', 'additive', or 'hybrid'

        Returns:
            Dictionary with 'scale_factors' and/or 'offsets' mapping height to factor value
        """
        print(f"\nCalculating vertical calibration factors for {density_type.upper()} (mode: {calibration_mode})...")

        result = {'scale_factors': {}, 'offsets': {}}

        if len(voxpy_profile.heights) == 0 or len(target_profile.heights) == 0:
            print("Warning: Empty profiles provided for calibration factor calculation")
            return result

        # FIX(fn-1.1c): Trim VoxPy profile to its nonzero density range before
        # computing the overlap.  Outlier points above the true canopy extend the
        # profile into zero-density layers; including those in the overlap causes
        # interp1d to create tiny interpolated values at the boundary, which in
        # turn produce extreme scaling factors (target / tiny_value >> 1).
        voxpy_profile = self._trim_profile_to_nonzero_range(voxpy_profile)

        if len(voxpy_profile.heights) == 0:
            print("Warning: VoxPy profile has no nonzero density layers after trimming")
            return result

        # Find overlapping height range
        overlap_min = max(voxpy_profile.heights.min(), target_profile.heights.min())
        overlap_max = min(voxpy_profile.heights.max(), target_profile.heights.max())

        if overlap_min >= overlap_max:
            print("Warning: No overlapping height range between VoxPy and target profiles")
            return result

        print(f"Overlapping height range: {overlap_min:.2f}m to {overlap_max:.2f}m")

        # Create common height grid for overlap region
        common_heights = np.arange(overlap_min, overlap_max + self.layer_thickness, self.layer_thickness)
        layer_centers = common_heights[:-1] + self.layer_thickness / 2

        # Interpolate both profiles to common grid
        try:
            # VoxPy profile interpolation
            voxpy_centers = voxpy_profile.heights + self.layer_thickness / 2
            voxpy_interp = interp1d(voxpy_centers, voxpy_profile.density_values,
                                  kind='linear', bounds_error=False, fill_value=0)
            voxpy_values = voxpy_interp(layer_centers)

            # Target profile interpolation
            target_centers = target_profile.heights + self.layer_thickness / 2
            target_interp = interp1d(target_centers, target_profile.density_values,
                                   kind='linear', bounds_error=False, fill_value=0)
            target_values = target_interp(layer_centers)

        except Exception as e:
            print(f"Error interpolating profiles: {str(e)}")
            return result

        # Calculate factors based on mode
        valid_scale_factors = 0
        valid_offsets = 0

        for i, height in enumerate(layer_centers):
            voxpy_val = voxpy_values[i]
            target_val = target_values[i]

            if calibration_mode in ['multiplicative', 'hybrid']:
                if voxpy_val > 1e-6:  # Avoid division by very small numbers
                    scale_factor = target_val / voxpy_val
                    # Apply bounds to scale factor
                    scale_factor = np.clip(scale_factor,
                            self.scaling_bounds['lower'],
                            self.scaling_bounds['upper'])
                    result['scale_factors'][height] = scale_factor
                    valid_scale_factors += 1
                else:
                    # If VoxPy has no density but target does, use 1.0 for multiplicative
                    if target_val > 1e-6:
                        result['scale_factors'][height] = 1.0

            if calibration_mode in ['additive', 'hybrid']:
                # Additive offset: target = voxpy + offset => offset = target - voxpy
                offset = target_val - voxpy_val
                result['offsets'][height] = offset
                valid_offsets += 1

        # Print summary
        if calibration_mode in ['multiplicative', 'hybrid'] and valid_scale_factors > 0:
            factor_values = list(result['scale_factors'].values())
            print(f"Calculated {valid_scale_factors} scale factors")
            print(f"Scale factor range: {min(factor_values):.3f} to {max(factor_values):.3f}")
            print(f"Mean scale factor: {np.mean(factor_values):.3f}")

        if calibration_mode in ['additive', 'hybrid'] and valid_offsets > 0:
            offset_values = list(result['offsets'].values())
            print(f"Calculated {valid_offsets} offset values")
            print(f"Offset range: {min(offset_values):.4f} to {max(offset_values):.4f}")
            print(f"Mean offset: {np.mean(offset_values):.4f}")

        return result

    def calculate_vertical_scaling_factors(self, voxpy_profile: VerticalProfile,
                                         target_profile: VerticalProfile,
                                         density_type: str) -> Dict[float, float]:
        """
        Calculate height-specific scaling factors to match target profile.
        
        Args:
            voxpy_profile: VoxPy vertical profile to be calibrated
            target_profile: Target profile from calibration models
            density_type: Type of density being calibrated
            
        Returns:
            Dictionary mapping height to scaling factor
        """
        print(f"\nCalculating vertical scaling factors for {density_type.upper()}...")

        if len(voxpy_profile.heights) == 0 or len(target_profile.heights) == 0:
            print("Warning: Empty profiles provided for scaling factor calculation")
            return {}

        # FIX(fn-1.1c): Trim VoxPy profile to its nonzero density range.
        # See _trim_profile_to_nonzero_range() docstring for full rationale.
        voxpy_profile = self._trim_profile_to_nonzero_range(voxpy_profile)

        if len(voxpy_profile.heights) == 0:
            print("Warning: VoxPy profile has no nonzero density layers after trimming")
            return {}

        # Find overlapping height range
        overlap_min = max(voxpy_profile.heights.min(), target_profile.heights.min())
        overlap_max = min(voxpy_profile.heights.max(), target_profile.heights.max())
        
        if overlap_min >= overlap_max:
            print("Warning: No overlapping height range between VoxPy and target profiles")
            return {}
        
        print(f"Overlapping height range: {overlap_min:.2f}m to {overlap_max:.2f}m")
        
        # Create common height grid for overlap region
        common_heights = np.arange(overlap_min, overlap_max + self.layer_thickness, self.layer_thickness)
        layer_centers = common_heights[:-1] + self.layer_thickness / 2
        
        # Interpolate both profiles to common grid
        try:
            # VoxPy profile interpolation
            voxpy_centers = voxpy_profile.heights + self.layer_thickness / 2
            voxpy_interp = interp1d(voxpy_centers, voxpy_profile.density_values,
                                  kind='linear', bounds_error=False, fill_value=0)
            voxpy_values = voxpy_interp(layer_centers)
            
            # Target profile interpolation
            target_centers = target_profile.heights + self.layer_thickness / 2
            target_interp = interp1d(target_centers, target_profile.density_values,
                                   kind='linear', bounds_error=False, fill_value=0)
            target_values = target_interp(layer_centers)
            
        except Exception as e:
            print(f"Error interpolating profiles: {str(e)}")
            return {}
        
        # Calculate scaling factors for each height
        scaling_factors = {}
        valid_factors = 0
        
        for i, height in enumerate(layer_centers):
            voxpy_val = voxpy_values[i]
            target_val = target_values[i]
            
            if voxpy_val > 1e-6:  # Avoid division by very small numbers
                scaling_factor = target_val / voxpy_val
                
                # Apply reasonable bounds to scaling factors
                scaling_factor = np.clip(scaling_factor, 
                        self.scaling_bounds['lower'], # Added lower bound
                        self.scaling_bounds['upper']) # Added upper bound
                
                scaling_factors[height] = scaling_factor
                valid_factors += 1
            else:
                # If VoxPy has no density but target does, use a default factor
                if target_val > 1e-6:
                    scaling_factors[height] = 1.0
        
        print(f"Calculated {valid_factors} valid scaling factors")
        
        if valid_factors > 0:
            factor_values = list(scaling_factors.values())
            print(f"Scaling factor range: {min(factor_values):.3f} to {max(factor_values):.3f}")
            print(f"Mean scaling factor: {np.mean(factor_values):.3f}")
        
        return scaling_factors
    
    def print_calibration_summary(self):
        """Print summary of loaded calibration models."""
        if not self.calibration_models:
            print("No calibration models loaded")
            return
        
        print(f"\nCalibration Models Summary:")
        print(f"{'Model Name':<30} {'File':<40} {'Voxels':<10} {'Height Range':<20}")
        print("-" * 100)
        
        for model_name, model in self.calibration_models.items():
            file_name = Path(model.file_path).name
            voxel_count = len(model.data)
            
            if len(model.vertical_profile.heights) > 0:
                height_range = f"{model.vertical_profile.heights.min():.1f}-{model.vertical_profile.heights.max():.1f}m"
            else:
                height_range = "No data"
            
            print(f"{model_name:<30} {file_name:<40} {voxel_count:<10} {height_range:<20}")
        
        # Print density type availability summary
        print(f"\nDensity Type Model Availability:")
        for density_type in ['lad', 'wad', 'pad']:
            models = self.density_type_models[density_type]
            if models:
                print(f"{density_type.upper()}: {len(models)} models available - {', '.join(models)}")
            else:
                print(f"{density_type.upper()}: No models available")
        
        # Print manual scaling factors summary if loaded
        if self.manual_scaling_factors:
            print(f"\nManual Scaling Factors Summary:")
            for density_type, data in self.manual_scaling_factors.items():
                factors = data['factors']
                method = data['interpolation_method']
                print(f"{density_type.upper()}: {len(factors)} height levels, interpolation method: {method}")
    
    def get_available_density_types(self) -> Dict[str, bool]:
        """
        Get availability status for each density type.
        
        Returns:
            Dictionary indicating which density types have calibration models available
        """
        availability = {}
        for density_type in ['lad', 'wad', 'pad']:
            # Check both calibration models and manual scaling factors
            has_models = len(self.density_type_models[density_type]) > 0
            has_manual = density_type in self.manual_scaling_factors
            availability[density_type] = has_models or has_manual
        
        return availability

def _sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with open(file_path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _model_type_of(reference_file: Path) -> str:
    """VoxLAD writes whitespace-delimited .txt; AmapVox and VoxPy fields are CSV with named columns."""
    return 'voxlad' if Path(reference_file).suffix.lower() == '.txt' else 'voxpy'


def cross_field_vertical_offset(anchor: pd.DataFrame, field: pd.DataFrame, voxel_size: float) -> float:
    """
    Vertical offset (m) of ``field`` from ``anchor``, two voxel fields of one canopy.

    The fields may be in horizontally translated frames (the Britz leaf-off
    wood field is). The offset is the translation that maximises the number of
    occupied voxels the two fields share, found by cross-correlating their
    occupancy grids; its resolution is one voxel. Of equally good translations
    the one with the smallest vertical offset is reported.
    """
    xyz = [data[['x', 'y', 'z']].to_numpy() for data in (anchor, field)]
    origins = [values.min(axis=0) for values in xyz]
    indices = [np.round((values - origin) / voxel_size).astype(int) for values, origin in zip(xyz, origins)]
    anchor_shape = indices[0].max(axis=0) + 1
    shape = tuple(anchor_shape + indices[1].max(axis=0))
    grids = []
    for index in indices:
        grid = np.zeros(shape)
        grid[tuple(index.T)] = 1.0
        grids.append(grid)
    shared = np.fft.irfftn(np.fft.rfftn(grids[0]) * np.conj(np.fft.rfftn(grids[1])), s=shape)
    best = np.argwhere(shared > shared.max() - 0.5)[:, 2]
    lags = np.where(best < anchor_shape[2], best, best - shape[2])
    offsets = (origins[1][2] - origins[0][2]) - lags * voxel_size
    return round(float(offsets[np.argmin(np.abs(offsets))]), 6) + 0.0


def cross_field_offsets(fields: Dict[str, pd.DataFrame], voxel_size: float) -> Dict[str, float]:
    """
    Vertical offset (m) of each density field from the anchor field of its model.

    ``fields`` maps density type to loaded voxels (``x, y, z``). The anchor is
    the plant field when there is one (it holds leaves and wood), otherwise the
    first field given.
    """
    if not fields:
        return {}
    anchor = 'pad' if 'pad' in fields else next(iter(fields))
    return {density_type: 0.0 if density_type == anchor
            else cross_field_vertical_offset(fields[anchor], data, voxel_size)
            for density_type, data in fields.items()}


def raise_on_cross_field_offset(offsets: Dict[str, float], voxel_size: float, context: str) -> None:
    """Raise DatumMismatchError when a field is more than one voxel above or below its anchor field."""
    anchor = 'pad' if 'pad' in offsets else next(iter(offsets), None)
    shifted = {density_type: offset for density_type, offset in offsets.items() if abs(offset) > voxel_size}
    if shifted:
        detail = '; '.join(f"{density_type.upper()} {offset:+.3f} m" for density_type, offset in shifted.items())
        raise DatumMismatchError(
            f"{context}: reference fields are not on one vertical datum ({detail} relative to "
            f"{str(anchor).upper()}); the limit is one voxel ({voxel_size} m)."
        )


def _load_reference_field(reference_file: Path, voxel_size: float, layer_thickness: float,
                          model_type: Optional[str] = None):
    """(description, loaded voxels) of one reference field; see ``describe_reference_field``."""
    reference_file = Path(reference_file)
    model_type = model_type or _model_type_of(reference_file)
    calibrator = VerticalProfileCalibrator(voxel_size=voxel_size, layer_thickness=layer_thickness)
    data = calibrator._load_model_data(reference_file, model_type)
    if data is None or len(data) == 0:
        raise ValueError(f"No positive-density voxels in reference field {reference_file}")
    calibrator._check_reference_datum(reference_file.name, reference_file, model_type, data)
    native = calibrator._read_native_xyz(reference_file, model_type).loc[data.index]
    profile = calibrator._calculate_vertical_profile(data)
    return {
        'path': str(reference_file),
        'sha256': _sha256(reference_file),
        'model_type': model_type,
        'positive_voxels': int(len(data)),
        'native_z_min': float(native['z'].min()),
        'native_z_max': float(native['z'].max()),
        'native_xy_bounds': [float(native['x'].min()), float(native['x'].max()),
                             float(native['y'].min()), float(native['y'].max())],
        'loader_offset_m': calibrator.reference_datum_offsets[reference_file.name],
        'voxpy_frame_height_min': float(profile.heights.min()),
        'voxpy_frame_height_max': float(profile.heights.max()),
    }, data


def describe_reference_field(reference_file: Path, voxel_size: float, layer_thickness: float,
                             model_type: Optional[str] = None) -> Dict:
    """Vertical frame of one reference field: as written in the file and as VoxPy loads it."""
    return _load_reference_field(reference_file, voxel_size, layer_thickness, model_type)[0]


def recorded_reference_datum(info_csv: Path, voxel_size: float = 0.25, layer_thickness: float = 0.25,
                             reference_dir: Optional[Path] = None) -> List[Dict]:
    """
    Vertical datum of every reference field a calibration run recorded.

    ``info_csv`` is the ``*_calibration_models_info.csv`` a calibration run
    writes beside its S(h) tables. The height range recorded there is compared
    with the range the same reference file has in the VoxPy frame.

    Args:
        info_csv: Recorded calibration models table of a run.
        voxel_size: Voxel size of the run in meters; also the datum tolerance.
        layer_thickness: Profile layer thickness of the run in meters.
        reference_dir: Directory holding the reference files, when the recorded
            absolute paths belong to another checkout.

    Each field also carries ``cross_field_offset_m``, its vertical offset from
    the anchor field of the run (``cross_field_offsets``). That offset is
    measured and not raised here; ``build_run_manifest`` fails a run that
    applies the tables, and a run that fits tables fails when it loads the
    fields.

    Raises:
        DatumMismatchError: A reference field was registered more than one
            voxel from the VoxPy frame.
    """
    fields = []
    loaded = {}
    for row in pd.read_csv(info_csv).itertuples():
        reference_file = Path(row.file_path)
        if reference_dir is not None:
            reference_file = Path(reference_dir) / reference_file.name
        field, loaded[row.density_type] = _load_reference_field(reference_file, voxel_size, layer_thickness)
        field.update({
            'density_type': row.density_type,
            'recorded_height_min': float(row.height_min),
            'recorded_height_max': float(row.height_max),
        })
        offsets = (field['recorded_height_min'] - field['voxpy_frame_height_min'],
                   field['recorded_height_max'] - field['voxpy_frame_height_max'])
        field['datum_offset_m'] = float(max(offsets, key=abs))
        fields.append(field)
    between_fields = cross_field_offsets(loaded, voxel_size)
    for field in fields:
        field['cross_field_offset_m'] = between_fields[field['density_type']]

    shifted = [f for f in fields if abs(f['datum_offset_m']) > voxel_size]
    if shifted:
        detail = '; '.join(f"{f['density_type'].upper()} {f['datum_offset_m']:+.3f} m" for f in shifted)
        raise DatumMismatchError(
            f"{info_csv}: reference fields registered off the VoxPy vertical frame ({detail}); "
            f"the limit is one voxel ({voxel_size} m)."
        )
    return fields


def build_run_manifest(config_path: Path) -> Dict:
    """
    Provenance record of one VoxPy run, established before the run starts.

    Records the config and its sha256, every calibration table and its sha256,
    the code commit, and the vertical datum of every reference field behind the
    calibration. Run from the directory ``main.py`` is run from, so relative
    paths resolve as they do for the run.

    Raises:
        DatumMismatchError: A reference field is more than one voxel off the
            VoxPy vertical frame, or the run fits S(h) on, or applies S(h)
            tables fitted on, fields that are more than one voxel apart
            vertically.
        FileNotFoundError: A manual S(h) table has no recorded
            ``*_calibration_models_info.csv`` beside it, so the datum of its
            reference fields cannot be established.
    """
    config_path = Path(config_path)
    with open(config_path, 'r') as handle:
        config = yaml.safe_load(handle)

    voxel_size = float(config['general']['voxel_size'])
    layer_thickness = float(config['general'].get('layer_thickness', voxel_size))
    cal_config = config.get('vertical_calibration', {})
    repo_root = Path(__file__).resolve().parent.parent

    def git(*args: str) -> str:
        return subprocess.run(['git', '-C', str(repo_root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    source_path = Path(config['io']['source_path'])
    source_files = sorted(p for p in source_path.iterdir() if p.suffix.lower() in ('.asc', '.las'))
    if not source_files:
        raise FileNotFoundError(f"No .asc or .las point cloud in source_path {source_path}")

    calibration = {
        'z_scale_factor': cal_config.get('z_scale_factor', 'original'),
        'scaling_factor_bounds': cal_config.get('scaling_factor_bounds'),
        'tables': {},
        'reference_fields': [],
    }

    manual = cal_config.get('manual_z_scale_factors', {})
    if str(calibration['z_scale_factor']).endswith('_manual'):
        calibration['interpolation_method'] = manual.get('interpolation_method')
        calibration['extrapolation_window'] = manual.get('extrapolation_window')
        info_csvs = set()
        for density_type, table_path in manual.get('file_paths', {}).items():
            table_path = Path(table_path)
            table = pd.read_csv(table_path)
            calibration['tables'][density_type] = {
                'path': str(table_path),
                'sha256': _sha256(table_path),
                'bins': int(len(table)),
                'height_min': float(table['height_m'].min()),
                'height_max': float(table['height_m'].max()),
            }
            suffix = f"_{density_type}_vertical_scaling_factors.csv"
            info_csvs.add(table_path.with_name(table_path.name.replace(suffix, '_calibration_models_info.csv')))
        for info_csv in sorted(info_csvs):
            if not info_csv.exists():
                raise FileNotFoundError(
                    f"{info_csv} is missing: the vertical datum of the reference fields behind "
                    f"the S(h) tables cannot be established."
                )
            recorded = recorded_reference_datum(info_csv, voxel_size, layer_thickness)
            raise_on_cross_field_offset(
                {field['density_type']: field['cross_field_offset_m'] for field in recorded},
                voxel_size, f"{config_path}, S(h) tables fitted on the fields recorded in {info_csv}")
            calibration['reference_fields'].extend(
                dict(field, recorded_in=str(info_csv), recorded_in_sha256=_sha256(info_csv))
                for field in recorded
            )
    else:
        for model_name, model_config in cal_config.get('calibration_models', {}).items():
            model_fields, loaded = [], {}
            for density_type, reference_file in model_config.get('file_paths', {}).items():
                field, loaded[density_type] = _load_reference_field(
                    reference_file, voxel_size, layer_thickness, model_config['model_type'])
                field.update({'model': model_name, 'density_type': density_type})
                model_fields.append(field)
            between_fields = cross_field_offsets(loaded, voxel_size)
            raise_on_cross_field_offset(between_fields, voxel_size, f"{config_path}, calibration model '{model_name}'")
            for field in model_fields:
                field['cross_field_offset_m'] = between_fields[field['density_type']]
            calibration['reference_fields'].extend(model_fields)

    return {
        'written_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'config': {'path': str(config_path), 'sha256': _sha256(config_path)},
        'code': {
            'commit': git('rev-parse', 'HEAD'),
            'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
            'uncommitted_tracked_changes': git('status', '--porcelain', '--untracked-files=no').splitlines(),
        },
        'python': sys.version.split()[0],
        'output_dir': str(Path(config['io']['output_dir']).resolve()),
        'source_cloud': {
            'path': str(source_path),
            'files': [{'name': p.name, 'size_bytes': p.stat().st_size,
                       'modified_utc': datetime.fromtimestamp(p.stat().st_mtime, timezone.utc)
                                               .isoformat(timespec='seconds')}
                      for p in source_files],
        },
        'voxel_size': voxel_size,
        'vertical_frame': (
            "z of the source point cloud (scanner project frame), voxel centres. "
            "Not height above ground: tree_height is measured from each tree's lowest point."
        ),
        'datum_tolerance_m': voxel_size,
        'vertical_calibration': calibration,
    }


def write_run_manifest(config_path: Path) -> Path:
    """Write ``run_manifest.json`` into the output directory the config names."""
    manifest = build_run_manifest(config_path)
    output_dir = Path(manifest['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / 'run_manifest.json'
    with open(manifest_path, 'w') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    return manifest_path


def scaling_table_difference(calibration_dir: Path, baseline_dir: Path) -> pd.DataFrame:
    """
    Per-bin difference between the S(h) tables of two calibration runs.

    Args:
        calibration_dir: ``vertical_calibration`` directory of the run of interest.
        baseline_dir: ``vertical_calibration`` directory of the run compared against.

    Returns:
        One row per density type and height bin present in either table:
        ``density_type, height_m, baseline_factor, factor, difference, ratio``.
        A bin fitted in only one run has NaN for the other.
    """
    rows = []
    for density_type in ['lad', 'wad', 'pad']:
        tables = []
        for directory in (baseline_dir, calibration_dir):
            matches = sorted(Path(directory).glob(f"*_{density_type}_vertical_scaling_factors.csv"))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected one {density_type.upper()} S(h) table in {directory}, found {len(matches)}")
            tables.append(pd.read_csv(matches[0]).set_index('height_m')['scaling_factor'])
        both = pd.concat(tables, axis=1, keys=['baseline_factor', 'factor']).sort_index()
        both['difference'] = both['factor'] - both['baseline_factor']
        both['ratio'] = both['factor'] / both['baseline_factor']
        both.insert(0, 'density_type', density_type)
        rows.append(both.reset_index())
    return pd.concat(rows, ignore_index=True)[
        ['density_type', 'height_m', 'baseline_factor', 'factor', 'difference', 'ratio']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=(
        "Write run_manifest.json for a VoxPy config (fails on a vertical datum mismatch), "
        "or report the per-bin difference between the S(h) tables of two calibration runs."))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--config_file')
    action.add_argument('--table_difference', nargs=3, metavar=('CALIBRATION_DIR', 'BASELINE_DIR', 'OUTPUT_CSV'))
    args = parser.parse_args()
    if args.config_file:
        print(f"Run manifest written: {write_run_manifest(args.config_file)}")
    else:
        calibration_dir, baseline_dir, output_csv = args.table_difference
        scaling_table_difference(calibration_dir, baseline_dir).to_csv(output_csv, index=False)
        print(f"S(h) table difference written: {output_csv}")
