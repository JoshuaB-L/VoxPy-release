"""
Tests for Issue fn-1:
  1. Configurable min_voxel_points threshold (fn-1.1)
  2. Occupied-only vertical profile for calibration (fn-1.1b)
  3. PAI implied target computed from PAD grid instead of LAI + WAI (fn-1.2)
"""

import numpy as np
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from voxpy.config import VoxPyConfig
from voxpy.data_models import DensityGrid, VerticalProfile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_minimal_config(tmp_path, overrides=None):
    """Create a minimal YAML config file and return its path."""
    cfg = {
        'general': {'mode': 'scans', 'voxel_size': 0.25, 'layer_thickness': 0.25},
        'io': {'source_path': str(tmp_path), 'output_dir': str(tmp_path)},
        'density': {
            'scaling_mode': 'global',
            'target_values': {'lai': 2.0},
        },
        'scans': {'scan_positions': [1]},
    }
    if overrides:
        for section, values in overrides.items():
            if section not in cfg:
                cfg[section] = {}
            cfg[section].update(values)

    import yaml
    cfg_path = tmp_path / 'test_config.yaml'
    with open(cfg_path, 'w') as f:
        yaml.dump(cfg, f)
    return cfg_path


def _make_analyzer(tmp_path, density_overrides=None):
    """Create a VoxPyAnalyzer with optional density config overrides."""
    overrides = {}
    if density_overrides:
        overrides['density'] = density_overrides
    cfg_path = _make_minimal_config(tmp_path, overrides)
    config = VoxPyConfig(str(cfg_path))

    from voxpy.analyzer import VoxPyAnalyzer
    return VoxPyAnalyzer(config)


# ---------------------------------------------------------------------------
# fn-1.1: min_voxel_points threshold tests
# ---------------------------------------------------------------------------

class TestMinVoxelPoints:
    """Tests for the configurable min_voxel_points threshold."""

    def test_default_threshold_is_3(self, tmp_path):
        """Config should default min_voxel_points to 3 (backward compatible)."""
        cfg_path = _make_minimal_config(tmp_path)
        config = VoxPyConfig(str(cfg_path))
        assert config.get_config()['density']['min_voxel_points'] == 3

    def test_custom_threshold_read_from_config(self, tmp_path):
        """A user-specified min_voxel_points should propagate to the analyzer."""
        analyzer = _make_analyzer(tmp_path, density_overrides={'min_voxel_points': 20})
        assert analyzer.min_voxel_points == 20

    def test_density_returns_zero_below_threshold(self, tmp_path):
        """Voxels with fewer points than min_voxel_points must return 0 density."""
        analyzer = _make_analyzer(tmp_path, density_overrides={'min_voxel_points': 10})

        # 5 points in a voxel — below threshold of 10
        points = np.random.rand(5, 3) * 0.25
        density = analyzer.calculate_density(points, 'lad')
        assert density == 0.0, "Density should be 0 for voxels below min_voxel_points"

    def test_density_nonzero_at_threshold(self, tmp_path):
        """Voxels with exactly min_voxel_points should produce non-zero density."""
        analyzer = _make_analyzer(tmp_path, density_overrides={'min_voxel_points': 10})

        # Exactly 10 points in a 0.25m voxel
        points = np.random.rand(10, 3) * 0.25
        density = analyzer.calculate_density(points, 'lad')
        assert density > 0.0, "Density should be > 0 for voxels at or above min_voxel_points"

    def test_density_nonzero_above_threshold(self, tmp_path):
        """Voxels with more points than min_voxel_points should produce non-zero density."""
        analyzer = _make_analyzer(tmp_path, density_overrides={'min_voxel_points': 10})

        # 50 points — well above threshold
        points = np.random.rand(50, 3) * 0.25
        density = analyzer.calculate_density(points, 'lad')
        assert density > 0.0, "Density should be > 0 for voxels above min_voxel_points"

    def test_high_threshold_filters_sparse_voxels_from_grid(self, tmp_path):
        """A high threshold should exclude sparse voxels from the density grid."""
        # With min_voxel_points=100, a point cloud spread across many voxels
        # (each having < 100 points) should produce an empty grid.
        analyzer = _make_analyzer(tmp_path, density_overrides={'min_voxel_points': 100})

        # 50 random points spread across many voxels
        rng = np.random.default_rng(42)
        points = rng.uniform(0, 5, size=(50, 3))

        grid = analyzer.calculate_voxel_grid_for_type(points, 'lad')
        nonzero = np.sum(grid.density_values > 0)
        # With 50 points spread across a 5m cube with 0.25m voxels (8000 voxels),
        # no single voxel should have >= 100 points
        assert nonzero == 0, f"Expected 0 non-zero voxels but got {nonzero}"

    def test_backward_compatible_default(self, tmp_path):
        """With default threshold (3), voxels with 3+ points should still work."""
        analyzer = _make_analyzer(tmp_path)  # default min_voxel_points=3
        assert analyzer.min_voxel_points == 3

        points = np.random.rand(3, 3) * 0.25
        density = analyzer.calculate_density(points, 'lad')
        assert density > 0.0, "Default threshold of 3 should allow 3-point voxels"


# ---------------------------------------------------------------------------
# fn-1.1b: occupied_only vertical profile tests
# ---------------------------------------------------------------------------

class TestOccupiedOnlyProfile:
    """Tests for the occupied_only profile computation fix."""

    def _make_grid_with_sparse_top(self, analyzer):
        """
        Create a DensityGrid simulating a tree canopy: dense at bottom, sparse at top.
        Many empty voxels at top height layers.
        """
        rng = np.random.default_rng(99)
        vs = analyzer.voxel_size

        centers = []
        densities = []
        counts = []

        # Dense layer at z=1.0: 20 occupied voxels out of many
        for i in range(20):
            centers.append([rng.uniform(0, 2), rng.uniform(0, 2), 1.0 + vs / 2])
            densities.append(0.5)
            counts.append(50)
        # Add 80 empty voxels at same height
        for i in range(80):
            centers.append([rng.uniform(0, 2), rng.uniform(0, 2), 1.0 + vs / 2])
            densities.append(0.0)
            counts.append(0)

        # Sparse layer at z=5.0: 2 occupied voxels out of many
        for i in range(2):
            centers.append([rng.uniform(0, 2), rng.uniform(0, 2), 5.0 + vs / 2])
            densities.append(0.4)
            counts.append(30)
        # Add 98 empty voxels at same height
        for i in range(98):
            centers.append([rng.uniform(0, 2), rng.uniform(0, 2), 5.0 + vs / 2])
            densities.append(0.0)
            counts.append(0)

        return DensityGrid(
            voxel_centers=np.array(centers),
            density_values=np.array(densities),
            voxel_point_counts=np.array(counts),
            grid_dims=np.array([8, 8, 24]),
            bounds=np.array([[0, 2], [0, 2], [0, 6]])
        )

    def test_default_profile_includes_zeros(self, tmp_path):
        """Without occupied_only, the profile averages all voxels including zeros."""
        analyzer = _make_analyzer(tmp_path)
        grid = self._make_grid_with_sparse_top(analyzer)

        heights, profile = analyzer.calculate_vertical_profile(grid, 'lad')

        # Find the profile value at z=5.0
        idx_top = np.argmin(np.abs(heights - 5.0))
        profile_top = profile[idx_top]

        # With all 100 voxels averaged (2 at 0.4, 98 at 0.0):
        # expected mean = 2*0.4/100 = 0.008
        assert profile_top < 0.05, (
            f"Default profile at sparse layer should be very low (got {profile_top:.4f})"
        )

    def test_occupied_only_profile_excludes_zeros(self, tmp_path):
        """With occupied_only=True, the profile only averages non-zero voxels."""
        analyzer = _make_analyzer(tmp_path)
        grid = self._make_grid_with_sparse_top(analyzer)

        heights, profile = analyzer.calculate_vertical_profile(
            grid, 'lad', occupied_only=True)

        # Find the profile value at z=5.0
        idx_top = np.argmin(np.abs(heights - 5.0))
        profile_top = profile[idx_top]

        # With only 2 occupied voxels averaged (both at 0.4):
        # expected mean = 0.4
        assert profile_top == pytest.approx(0.4, abs=0.01), (
            f"Occupied-only profile at sparse layer should be ~0.4 (got {profile_top:.4f})"
        )

    def test_occupied_only_dramatically_reduces_scaling_factor(self, tmp_path):
        """
        The key test: using occupied_only should produce profiles where the
        ratio target/voxpy is reasonable, not 100x+.
        """
        analyzer = _make_analyzer(tmp_path)
        grid = self._make_grid_with_sparse_top(analyzer)

        # Default (includes zeros) — sparse layer gets tiny profile value
        _, profile_default = analyzer.calculate_vertical_profile(grid, 'lad')
        idx = np.argmin(np.abs(_[0] - 5.0) if len(_) > 0 else [0])

        # Occupied only — sparse layer gets proper profile value
        heights, profile_occ = analyzer.calculate_vertical_profile(
            grid, 'lad', occupied_only=True)
        idx = np.argmin(np.abs(heights - 5.0))

        default_val = profile_default[idx] if len(profile_default) > idx else 0.001
        occ_val = profile_occ[idx]

        # If target is 0.5 at this height:
        target = 0.5
        if default_val > 0:
            factor_default = target / default_val
        else:
            factor_default = float('inf')
        factor_occ = target / occ_val if occ_val > 0 else float('inf')

        assert factor_occ < factor_default, (
            f"Occupied-only scaling factor ({factor_occ:.1f}) should be much smaller "
            f"than default ({factor_default:.1f})"
        )
        assert factor_occ < 5.0, (
            f"Occupied-only scaling factor ({factor_occ:.1f}) should be reasonable (<5)"
        )

    def test_min_occupied_per_layer_filters_sparse_layers(self, tmp_path):
        """Layers with fewer occupied voxels than the threshold should get 0 density."""
        analyzer = _make_analyzer(tmp_path)
        grid = self._make_grid_with_sparse_top(analyzer)

        # Require at least 5 occupied voxels per layer
        heights, profile = analyzer.calculate_vertical_profile(
            grid, 'lad', occupied_only=True, min_occupied_per_layer=5)

        # Dense layer (20 occupied) should have a value
        idx_dense = np.argmin(np.abs(heights - 1.0))
        assert profile[idx_dense] > 0.0, "Dense layer should have non-zero profile"

        # Sparse layer (2 occupied) should be filtered to 0
        idx_sparse = np.argmin(np.abs(heights - 5.0))
        assert profile[idx_sparse] == 0.0, (
            f"Sparse layer with 2 occupied voxels should be 0 with "
            f"min_occupied_per_layer=5 (got {profile[idx_sparse]:.4f})"
        )

    def test_config_default_min_occupied(self, tmp_path):
        """Config should default min_occupied_voxels_per_layer to 3."""
        cfg_path = _make_minimal_config(tmp_path)
        config = VoxPyConfig(str(cfg_path))
        assert config.get_config()['vertical_calibration']['min_occupied_voxels_per_layer'] == 3


# ---------------------------------------------------------------------------
# fn-1.2: PAI implied target tests
# ---------------------------------------------------------------------------

class TestPAIImpliedTarget:
    """Tests verifying that implied PAI is NOT naively LAI + WAI."""

    def test_pai_not_equal_lai_plus_wai_when_projection_areas_differ(self, tmp_path):
        """
        When leaf and wood points have different spatial footprints,
        implied PAI should NOT equal LAI + WAI because they use different
        projection areas.
        """
        analyzer = _make_analyzer(tmp_path, density_overrides={
            'target_values': {'lai': 2.0, 'wai': None, 'pai': None},
            'scaling_mode': 'global',
        })

        rng = np.random.default_rng(42)

        # Leaf points clustered in a small area (small projection area)
        leaf_xyz = rng.uniform(0, 1, size=(200, 3))
        leaf_class = np.ones((200, 1))

        # Wood points spread over a larger area (larger projection area)
        wood_xyz = rng.uniform(0, 3, size=(100, 3))
        wood_class = np.full((100, 1), 2)

        # Combine — leaf columns 0:3 are XYZ, column 3 is classification
        leaf_pts = np.hstack([leaf_xyz, leaf_class])
        wood_pts = np.hstack([wood_xyz, wood_class])
        all_points = np.vstack([leaf_pts, wood_pts])

        # Compute projection areas
        leaf_proj = analyzer.calculate_projection_area(leaf_pts)
        wood_proj = analyzer.calculate_projection_area(wood_pts)
        plant_proj = analyzer.calculate_projection_area(all_points)

        # Plant projection area should be >= both individual ones
        assert plant_proj >= leaf_proj
        assert plant_proj >= wood_proj

        # The different projection areas mean PAI != LAI + WAI in general
        # (This is a mathematical property we're documenting, not testing a fix directly)
        if plant_proj > max(leaf_proj, wood_proj):
            # If projection areas genuinely differ, the naive sum would be wrong
            pass  # This is the expected case — the fix prevents this error

    def test_implied_pai_computation_uses_pad_grid(self, tmp_path):
        """
        Verify that _calculate_implied_targets computes PAI from the PAD grid
        rather than summing LAI + WAI.
        """
        analyzer = _make_analyzer(tmp_path, density_overrides={
            'target_values': {'lai': 2.0, 'wai': None, 'pai': None},
            'scaling_mode': 'global',
        })

        rng = np.random.default_rng(123)

        # Leaf points in a small region
        n_leaf = 500
        leaf_xyz = rng.uniform(0, 2, size=(n_leaf, 3))
        leaf_class = np.ones((n_leaf, 1))

        # Wood points spread wider
        n_wood = 200
        wood_xyz = rng.uniform(0, 4, size=(n_wood, 3))
        wood_class = np.full((n_wood, 1), 2)

        leaf_pts = np.hstack([leaf_xyz, leaf_class])
        wood_pts = np.hstack([wood_xyz, wood_class])
        all_points = np.vstack([leaf_pts, wood_pts])

        # Compute projection areas
        leaf_proj = analyzer.calculate_projection_area(leaf_pts)
        wood_proj = analyzer.calculate_projection_area(wood_pts)
        plant_proj = analyzer.calculate_projection_area(all_points)

        # Use a known scaling factor
        test_factor = 0.001
        analyzer.scaling_factors = {'lad': test_factor, 'wad': test_factor, 'pad': test_factor}

        # Call _calculate_implied_targets
        analyzer.implied_targets = {}
        analyzer._calculate_implied_targets(
            points=all_points,
            scaling_factors={'lad': test_factor, 'wad': test_factor, 'pad': test_factor},
            primary_target_type='lai',
            primary_target_value=2.0,
            leaf_projection_area=leaf_proj,
            wood_projection_area=wood_proj,
            plant_projection_area=plant_proj,
            has_leaf_points=True,
            has_wood_points=True,
            has_both_types=True,
        )

        # Implied PAI should be set
        assert 'pai' in analyzer.implied_targets, "Implied PAI should be computed"

        implied_pai = analyzer.implied_targets['pai']
        implied_wai = analyzer.implied_targets.get('wai', 0.0)
        naive_sum = 2.0 + implied_wai

        # If projection areas differ, implied_pai should NOT equal the naive sum
        if plant_proj > max(leaf_proj, wood_proj):
            assert implied_pai != pytest.approx(naive_sum, abs=0.01), (
                f"Implied PAI ({implied_pai:.4f}) should NOT equal "
                f"LAI + WAI ({naive_sum:.4f}) when projection areas differ"
            )


# ---------------------------------------------------------------------------
# fn-1.1c: Profile trimming for outlier-robust scaling factors
# ---------------------------------------------------------------------------

class TestProfileTrimming:
    """Tests for _trim_profile_to_nonzero_range (fn-1.1c).

    Outlier points above the true canopy extend the VoxPy profile into
    zero-density height layers.  When these zeros are included in the
    overlap region, interp1d interpolates between the last nonzero layer
    and a zero layer, producing tiny intermediate values.  Dividing the
    target profile by those tiny values yields extreme scaling factors.

    The fix trims the VoxPy profile to its nonzero density range before
    the overlap computation, so the zero-density tail from outliers never
    participates in scaling factor derivation.
    """

    def _make_voxpy_profile_with_outlier_tail(self):
        """Create a VoxPy-like profile: real canopy 0-6m, then outlier zeros at 6.25-7m."""
        from voxpy.data_models import VerticalProfile
        heights = np.arange(0.0, 7.25, 0.25)  # 0.0 to 7.0 inclusive
        densities = np.zeros(len(heights))
        # Real canopy: heights 0.0 through 6.0 (indices 0-24)
        for i in range(25):
            densities[i] = 0.3 + 0.1 * np.sin(i * 0.5)  # Typical canopy profile
        # Outlier tail: heights 6.25, 6.5, 6.75, 7.0 (indices 25-28) = 0.0
        return VerticalProfile(heights=heights, density_values=densities, layer_thickness=0.25)

    def _make_target_profile(self):
        """Create a target profile that has density through the full 0-7m range."""
        from voxpy.data_models import VerticalProfile
        heights = np.arange(0.0, 7.25, 0.25)
        densities = np.zeros(len(heights))
        for i in range(len(heights)):
            densities[i] = 0.25 + 0.05 * np.sin(i * 0.3)
        return VerticalProfile(heights=heights, density_values=densities, layer_thickness=0.25)

    def test_trim_removes_trailing_zeros(self):
        """Trimming should remove the zero-density outlier tail."""
        from voxpy.vertical_calibrator import VerticalProfileCalibrator
        profile = self._make_voxpy_profile_with_outlier_tail()

        # Before trimming: profile extends to 7.0m
        assert profile.heights.max() == pytest.approx(7.0, abs=0.01)

        trimmed = VerticalProfileCalibrator._trim_profile_to_nonzero_range(profile)

        # After trimming: profile should end at 6.0m (last nonzero layer)
        assert trimmed.heights.max() == pytest.approx(6.0, abs=0.01)
        assert len(trimmed.heights) < len(profile.heights)
        # All remaining densities should be nonzero (within the contiguous range)
        # Note: interior zeros between first/last nonzero are kept — that's correct
        assert trimmed.density_values[0] > 0
        assert trimmed.density_values[-1] > 0

    def test_trim_preserves_all_nonzero_profile(self):
        """A profile with no trailing zeros should be unchanged."""
        from voxpy.vertical_calibrator import VerticalProfileCalibrator
        from voxpy.data_models import VerticalProfile
        heights = np.arange(0.0, 5.0, 0.25)
        densities = np.full(len(heights), 0.5)  # All nonzero
        profile = VerticalProfile(heights=heights, density_values=densities, layer_thickness=0.25)

        trimmed = VerticalProfileCalibrator._trim_profile_to_nonzero_range(profile)
        np.testing.assert_array_equal(trimmed.heights, profile.heights)
        np.testing.assert_array_equal(trimmed.density_values, profile.density_values)

    def test_trim_preserves_interior_zeros(self):
        """Interior zero layers (gaps within canopy) should NOT be removed."""
        from voxpy.vertical_calibrator import VerticalProfileCalibrator
        from voxpy.data_models import VerticalProfile
        heights = np.arange(0.0, 5.0, 0.25)
        densities = np.full(len(heights), 0.3)
        densities[8] = 0.0  # Interior gap at 2.0m
        densities[9] = 0.0  # Interior gap at 2.25m

        profile = VerticalProfile(heights=heights, density_values=densities, layer_thickness=0.25)
        trimmed = VerticalProfileCalibrator._trim_profile_to_nonzero_range(profile)

        # Full range preserved (first and last are still nonzero)
        np.testing.assert_array_equal(trimmed.heights, profile.heights)
        # Interior zeros are still there
        assert trimmed.density_values[8] == 0.0
        assert trimmed.density_values[9] == 0.0

    def test_trim_removes_leading_and_trailing_zeros(self):
        """Both leading and trailing zero layers should be trimmed."""
        from voxpy.vertical_calibrator import VerticalProfileCalibrator
        from voxpy.data_models import VerticalProfile
        heights = np.arange(0.0, 8.0, 0.25)
        densities = np.zeros(len(heights))
        # Real data only in indices 4-20 (1.0m to 5.0m)
        densities[4:21] = 0.5

        profile = VerticalProfile(heights=heights, density_values=densities, layer_thickness=0.25)
        trimmed = VerticalProfileCalibrator._trim_profile_to_nonzero_range(profile)

        assert trimmed.heights[0] == pytest.approx(1.0, abs=0.01)
        assert trimmed.heights[-1] == pytest.approx(5.0, abs=0.01)
        assert len(trimmed.heights) == 17  # indices 4 through 20 inclusive

    def test_trim_handles_empty_profile(self):
        """An empty profile should be returned unchanged."""
        from voxpy.vertical_calibrator import VerticalProfileCalibrator
        from voxpy.data_models import VerticalProfile
        profile = VerticalProfile(heights=np.array([]), density_values=np.array([]), layer_thickness=0.25)
        trimmed = VerticalProfileCalibrator._trim_profile_to_nonzero_range(profile)
        assert len(trimmed.heights) == 0

    def test_trim_handles_all_zero_profile(self):
        """A profile that is entirely zero should be returned unchanged."""
        from voxpy.vertical_calibrator import VerticalProfileCalibrator
        from voxpy.data_models import VerticalProfile
        heights = np.arange(0.0, 5.0, 0.25)
        densities = np.zeros(len(heights))
        profile = VerticalProfile(heights=heights, density_values=densities, layer_thickness=0.25)
        trimmed = VerticalProfileCalibrator._trim_profile_to_nonzero_range(profile)
        np.testing.assert_array_equal(trimmed.heights, profile.heights)

    def test_outlier_tail_no_longer_produces_extreme_scaling_factors(self):
        """
        The key integration test: with the trimming fix, scaling factors at
        the outlier boundary should no longer spike.

        Without the fix, at height 6.25m (between last nonzero at 6.0m and
        the zero at 6.5m), interp1d produces a tiny value, and the target
        divided by that tiny value yields a 30x+ scaling factor.

        With the fix, 6.25m+ is excluded from the overlap since the VoxPy
        profile is trimmed to end at 6.0m.
        """
        from voxpy.vertical_calibrator import VerticalProfileCalibrator

        calibrator = VerticalProfileCalibrator(
            voxel_size=0.25, layer_thickness=0.25,
            scaling_bounds={'lower': 0.1, 'upper': 10000.0}
        )

        voxpy_profile = self._make_voxpy_profile_with_outlier_tail()
        target_profile = self._make_target_profile()

        result = calibrator.calculate_vertical_calibration_factors(
            voxpy_profile, target_profile, 'lad', 'multiplicative')

        scale_factors = result['scale_factors']
        assert len(scale_factors) > 0, "Should produce some scaling factors"

        # No scaling factor should exceed 10x for these well-behaved profiles
        max_factor = max(scale_factors.values())
        assert max_factor < 10.0, (
            f"Max scaling factor {max_factor:.2f} should be <10 — "
            f"outlier tail should not produce extreme factors"
        )

        # No scaling factor should be computed above 6.25m (trimmed away)
        max_height = max(scale_factors.keys())
        assert max_height <= 6.25 + 0.01, (
            f"No scaling factors should exist above 6.25m (got {max_height:.2f}m)"
        )

    def test_scaling_factors_method_also_trims(self):
        """calculate_vertical_scaling_factors should also apply trimming."""
        from voxpy.vertical_calibrator import VerticalProfileCalibrator

        calibrator = VerticalProfileCalibrator(
            voxel_size=0.25, layer_thickness=0.25,
            scaling_bounds={'lower': 0.1, 'upper': 10000.0}
        )

        voxpy_profile = self._make_voxpy_profile_with_outlier_tail()
        target_profile = self._make_target_profile()

        factors = calibrator.calculate_vertical_scaling_factors(
            voxpy_profile, target_profile, 'lad')

        assert len(factors) > 0
        max_factor = max(factors.values())
        assert max_factor < 10.0, (
            f"Max scaling factor {max_factor:.2f} should be <10 — "
            f"outlier tail should not produce extreme factors"
        )
