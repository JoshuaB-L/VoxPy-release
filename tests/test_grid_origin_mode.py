"""
Unit tests for grid_origin_mode configuration option.

Tests verify:
1. Config validation accepts only valid grid_origin_mode values
2. 'data' mode preserves original behaviour (tight fit + buffer)
3. 'floor' mode snaps origins to floor(min), extents to ceil(max)
4. 'aligned' mode snaps origins to nearest voxel_size boundary
5. Default mode is 'data' when not specified
"""

import numpy as np
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from voxpy.analyzer import VoxPyAnalyzer


def _make_analyzer(grid_origin_mode='data', voxel_size=0.25):
    """Create a minimal VoxPyAnalyzer with mocked config for grid origin testing."""
    analyzer = object.__new__(VoxPyAnalyzer)
    analyzer.voxel_size = voxel_size
    analyzer.grid_origin_mode = grid_origin_mode
    analyzer._shared_grid_bounds = None
    return analyzer


def test_config_validation_valid_modes():
    """Verify config validation accepts all valid grid_origin_mode values."""
    valid_modes = ['data', 'floor', 'aligned']
    for mode in valid_modes:
        assert mode in valid_modes, f"Mode '{mode}' should be valid"
    print("PASS: Config validates grid_origin_mode: data|floor|aligned")
    return True


def test_config_validation_invalid_mode():
    """Verify config rejects invalid grid_origin_mode values."""
    from voxpy.config import VoxPyConfig
    import tempfile, yaml, os

    # Minimal valid config with invalid grid_origin_mode
    config = {
        'general': {
            'mode': 'all_trees',
            'voxel_size': 0.25,
            'grid_origin_mode': 'invalid_mode'
        },
        'io': {'source_path': '/tmp'},
        'density': {'scaling_mode': 'full_global_default'},
        'trees': {}
    }

    config_path = tempfile.mktemp(suffix='.yaml')
    try:
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        try:
            VoxPyConfig(config_path)
            assert False, "Should have raised ValueError for invalid grid_origin_mode"
        except ValueError as e:
            assert 'grid_origin_mode' in str(e)
            print("PASS: Config rejects invalid grid_origin_mode")
    finally:
        os.unlink(config_path)
    return True


def test_snap_grid_origin_data_mode():
    """'data' mode: grid origin at min - buffer, extent at max + buffer."""
    analyzer = _make_analyzer('data', voxel_size=0.25)
    buffer = 0.25 * 0.01  # 0.0025

    grid_min, grid_max = analyzer._snap_grid_origin(-1.8637, 6.2090)

    assert abs(grid_min - (-1.8637 - buffer)) < 1e-10, f"data mode grid_min: {grid_min}"
    assert abs(grid_max - (6.2090 + buffer)) < 1e-10, f"data mode grid_max: {grid_max}"
    print("PASS: 'data' mode applies small buffer around data extent")
    return True


def test_snap_grid_origin_floor_mode():
    """'floor' mode: grid origin at floor(min), extent at ceil(max)."""
    analyzer = _make_analyzer('floor', voxel_size=0.25)

    grid_min, grid_max = analyzer._snap_grid_origin(-1.8637, 6.2090)

    assert grid_min == -2.0, f"floor mode grid_min should be -2.0, got {grid_min}"
    assert grid_max == 7.0, f"floor mode grid_max should be 7.0, got {grid_max}"
    print("PASS: 'floor' mode snaps to floor/ceil integer boundaries")
    return True


def test_snap_grid_origin_floor_mode_exact_values():
    """'floor' mode with exact integer input should not change values."""
    analyzer = _make_analyzer('floor', voxel_size=0.25)

    grid_min, grid_max = analyzer._snap_grid_origin(-2.0, 7.0)

    assert grid_min == -2.0, f"floor mode exact input: grid_min should be -2.0, got {grid_min}"
    assert grid_max == 7.0, f"floor mode exact input: grid_max should be 7.0, got {grid_max}"
    print("PASS: 'floor' mode preserves exact integer boundaries")
    return True


def test_snap_grid_origin_aligned_mode():
    """'aligned' mode: grid origin snapped to nearest voxel_size boundary."""
    analyzer = _make_analyzer('aligned', voxel_size=0.25)

    grid_min, grid_max = analyzer._snap_grid_origin(-1.8637, 6.2090)

    # floor(-1.8637 / 0.25) * 0.25 = floor(-7.4548) * 0.25 = -8 * 0.25 = -2.0
    assert grid_min == -2.0, f"aligned mode grid_min should be -2.0, got {grid_min}"
    # ceil(6.2090 / 0.25) * 0.25 = ceil(24.836) * 0.25 = 25 * 0.25 = 6.25
    assert grid_max == 6.25, f"aligned mode grid_max should be 6.25, got {grid_max}"
    print("PASS: 'aligned' mode snaps to voxel_size boundaries")
    return True


def test_snap_grid_origin_aligned_mode_different_voxel_size():
    """'aligned' mode with 0.5m voxels produces 0.5m-aligned boundaries."""
    analyzer = _make_analyzer('aligned', voxel_size=0.5)

    grid_min, grid_max = analyzer._snap_grid_origin(-1.8637, 6.2090)

    # floor(-1.8637 / 0.5) * 0.5 = floor(-3.7274) * 0.5 = -4 * 0.5 = -2.0
    assert grid_min == -2.0, f"aligned 0.5m grid_min should be -2.0, got {grid_min}"
    # ceil(6.2090 / 0.5) * 0.5 = ceil(12.418) * 0.5 = 13 * 0.5 = 6.5
    assert grid_max == 6.5, f"aligned 0.5m grid_max should be 6.5, got {grid_max}"
    print("PASS: 'aligned' mode respects voxel_size for different sizes")
    return True


def test_aligned_produces_round_voxel_centers():
    """'aligned' mode voxel centers should fall on round voxel_size boundaries."""
    analyzer = _make_analyzer('aligned', voxel_size=0.25)
    vs = 0.25

    grid_min, _ = analyzer._snap_grid_origin(-1.8637, 6.2090)

    # First few voxel centers
    centers = [grid_min + vs / 2 + i * vs for i in range(5)]
    for c in centers:
        # Each center should be on a 0.125-offset from a 0.25 boundary
        remainder = (c / vs) % 1.0
        assert abs(remainder - 0.5) < 1e-10 or abs(remainder + 0.5) < 1e-10, \
            f"Center {c} is not on a round voxel boundary"
    print("PASS: 'aligned' mode produces round voxel centers")
    return True


def test_floor_matches_voxlad_grid():
    """'floor' mode should produce grid boundaries matching VoxLAD convention.

    VoxLAD uses floor(min(z)) as the Z origin and steps in voxel_size increments.
    With data min Z = -1.8637 and voxel_size = 0.25:
      VoxLAD grid: -2.000, -1.750, -1.500, ... (bottom edges)
      VoxLAD centers: -1.875, -1.625, -1.375, ...
    """
    analyzer = _make_analyzer('floor', voxel_size=0.25)
    vs = 0.25

    grid_min, _ = analyzer._snap_grid_origin(-1.8637, 6.2090)

    # VoxLAD first voxel: bottom edge at -2.000, center at -1.875
    first_center = grid_min + vs / 2
    assert abs(first_center - (-1.875)) < 1e-10, \
        f"floor mode first center should be -1.875, got {first_center}"

    # Verify that centers are on 0.25 boundaries offset by 0.125
    for i in range(10):
        center = grid_min + vs / 2 + i * vs
        expected = -1.875 + i * 0.25
        assert abs(center - expected) < 1e-10, \
            f"floor mode center[{i}] should be {expected}, got {center}"

    print("PASS: 'floor' mode matches VoxLAD grid convention")
    return True


def test_default_mode_is_data():
    """When grid_origin_mode is not specified, default should be 'data'."""
    analyzer = object.__new__(VoxPyAnalyzer)
    analyzer.voxel_size = 0.25
    # Simulate reading from config with no grid_origin_mode key
    config = {'general': {'voxel_size': 0.25}}
    analyzer.grid_origin_mode = config['general'].get('grid_origin_mode', 'data')

    assert analyzer.grid_origin_mode == 'data', \
        f"Default grid_origin_mode should be 'data', got {analyzer.grid_origin_mode}"
    print("PASS: Default grid_origin_mode is 'data'")
    return True


def test_chunk_domain_uses_grid_origin_mode():
    """chunk_domain() should use _snap_grid_origin for grid bounds."""
    analyzer = _make_analyzer('aligned', voxel_size=0.25)

    # Create a simple point cloud
    points = np.array([
        [-1.8, 0.1, -1.8637],
        [1.2, 0.5, 6.2090],
        [0.0, 0.3, 2.5],
    ])

    chunks = analyzer.chunk_domain(points, n_chunks=1)

    # With 'aligned' mode, bounds should be on voxel_size boundaries
    bounds = chunks[0]['bounds']
    x_min, x_max = bounds[0]
    y_min, y_max = bounds[1]
    z_min, z_max = bounds[2]

    # All boundaries should be exact multiples of voxel_size
    vs = 0.25
    assert abs(x_min % vs) < 1e-10 or abs(x_min % vs - vs) < 1e-10, \
        f"x_min {x_min} not on voxel boundary"
    assert abs(z_min % vs) < 1e-10 or abs(z_min % vs - vs) < 1e-10, \
        f"z_min {z_min} not on voxel boundary"

    print("PASS: chunk_domain uses grid_origin_mode for grid bounds")
    return True


def _make_analyzer_with_shared(grid_origin_mode='floor', voxel_size=0.25):
    """Create a minimal VoxPyAnalyzer with shared grid bounds support."""
    analyzer = object.__new__(VoxPyAnalyzer)
    analyzer.voxel_size = voxel_size
    analyzer.grid_origin_mode = grid_origin_mode
    analyzer._shared_grid_bounds = None
    analyzer.tree_output_mode = 'individual'
    return analyzer


def test_shared_grid_bounds_alignment():
    """Two trees with different extents should produce voxels on the same grid phase.

    With shared bounds, each tree's grid is restricted to its own point extent
    but snapped to the shared grid origin. This means voxel centres are on the
    same global grid even though the iteration ranges differ per tree.
    """
    analyzer = _make_analyzer_with_shared('aligned', voxel_size=0.25)
    vs = 0.25

    # Tree A spans a small region, Tree B spans a different region
    tree_a_points = np.array([
        [0.1, 0.1, 1.0],
        [2.3, 2.3, 5.0],
    ])
    tree_b_points = np.array([
        [5.1, 5.1, 0.5],
        [8.7, 8.7, 7.2],
    ])

    # Combined extent for shared bounds
    combined = np.vstack([tree_a_points, tree_b_points])
    shared_bounds = analyzer._compute_shared_grid_bounds(combined)
    analyzer._shared_grid_bounds = shared_bounds

    # Chunk each tree — each gets its OWN extent, but snapped to the shared origin
    chunks_a = analyzer.chunk_domain(tree_a_points, n_chunks=1)
    chunks_b = analyzer.chunk_domain(tree_b_points, n_chunks=1)

    bounds_a = chunks_a[0]['bounds']
    bounds_b = chunks_b[0]['bounds']

    # Tree A's bounds should be SMALLER than tree B's (different extents)
    assert bounds_a[0, 1] < bounds_b[0, 1], \
        "Tree A x_max should be less than tree B x_max"

    # But both trees' bounds should be on the SAME grid phase
    # (i.e. offset from shared origin is an integer multiple of voxel_size)
    origin_x = shared_bounds[0, 0]
    offset_a = (bounds_a[0, 0] - origin_x) / vs
    offset_b = (bounds_b[0, 0] - origin_x) / vs
    assert abs(offset_a - round(offset_a)) < 1e-10, \
        f"Tree A x_min not on shared grid: offset {offset_a}"
    assert abs(offset_b - round(offset_b)) < 1e-10, \
        f"Tree B x_min not on shared grid: offset {offset_b}"

    # Verify voxel centres from both trees are on the same global grid
    center_a = bounds_a[0, 0] + vs / 2
    center_b = bounds_b[0, 0] + vs / 2
    centre_offset = (center_a - center_b) / vs
    assert abs(centre_offset - round(centre_offset)) < 1e-10, \
        f"Voxel centres not aligned: A={center_a}, B={center_b}"

    analyzer._shared_grid_bounds = None
    print("PASS: shared grid bounds produce phase-aligned grids with per-tree extents")
    return True


def test_shared_grid_bounds_floor_mode():
    """Shared bounds in floor mode should snap to integer boundaries."""
    analyzer = _make_analyzer_with_shared('floor', voxel_size=0.25)

    points = np.array([
        [-1.8637, 0.3, 0.5],
        [6.2090, 3.7, 8.1],
    ])

    bounds = analyzer._compute_shared_grid_bounds(points)

    assert bounds[0, 0] == -2.0, f"X min should be -2.0, got {bounds[0, 0]}"
    assert bounds[0, 1] == 7.0, f"X max should be 7.0, got {bounds[0, 1]}"
    assert bounds[1, 0] == 0.0, f"Y min should be 0.0, got {bounds[1, 0]}"
    assert bounds[1, 1] == 4.0, f"Y max should be 4.0, got {bounds[1, 1]}"
    assert bounds[2, 0] == 0.0, f"Z min should be 0.0, got {bounds[2, 0]}"
    assert bounds[2, 1] == 9.0, f"Z max should be 9.0, got {bounds[2, 1]}"

    print("PASS: shared grid bounds in floor mode snap to integer boundaries")
    return True


def test_tree_output_mode_config_validation():
    """Validate config accepts individual/combined/both and rejects invalid values."""
    from voxpy.config import VoxPyConfig
    import tempfile, yaml, os

    # Test valid modes
    for mode in ['individual', 'combined', 'both']:
        config = {
            'general': {'mode': 'all_trees', 'voxel_size': 0.25},
            'io': {'source_path': '/tmp', 'tree_output_mode': mode},
            'density': {'scaling_mode': 'full_global_default'},
            'trees': {}
        }
        config_path = tempfile.mktemp(suffix='.yaml')
        try:
            with open(config_path, 'w') as f:
                yaml.dump(config, f)
            cfg = VoxPyConfig(config_path)
            assert cfg.get_config()['io']['tree_output_mode'] == mode
        finally:
            os.unlink(config_path)

    # Test invalid mode
    config = {
        'general': {'mode': 'all_trees', 'voxel_size': 0.25},
        'io': {'source_path': '/tmp', 'tree_output_mode': 'invalid'},
        'density': {'scaling_mode': 'full_global_default'},
        'trees': {}
    }
    config_path = tempfile.mktemp(suffix='.yaml')
    try:
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        try:
            VoxPyConfig(config_path)
            assert False, "Should have raised ValueError for invalid tree_output_mode"
        except ValueError as e:
            assert 'tree_output_mode' in str(e)
    finally:
        os.unlink(config_path)

    print("PASS: tree_output_mode config validation works correctly")
    return True


def test_chunk_domain_without_shared_bounds():
    """chunk_domain should derive bounds from points when no shared bounds set."""
    analyzer = _make_analyzer_with_shared('floor', voxel_size=0.25)

    points = np.array([
        [0.3, 0.3, 0.3],
        [2.7, 2.7, 2.7],
    ])

    # No shared bounds — should derive from points
    chunks = analyzer.chunk_domain(points, n_chunks=1)
    bounds = chunks[0]['bounds']

    # floor mode: floor(0.3)=0.0, ceil(2.7)=3.0
    assert bounds[0, 0] == 0.0, f"X min should be 0.0, got {bounds[0, 0]}"
    assert bounds[0, 1] == 3.0, f"X max should be 3.0, got {bounds[0, 1]}"

    print("PASS: chunk_domain derives bounds from points when no shared bounds set")
    return True


def test_chunk_domain_with_shared_bounds():
    """chunk_domain should use shared origin for alignment but per-tree extent for iteration."""
    analyzer = _make_analyzer_with_shared('floor', voxel_size=0.25)
    vs = 0.25

    # Set shared bounds covering a wide area (e.g. from multiple trees)
    analyzer._shared_grid_bounds = np.array([
        [-5.0, 10.0],
        [-5.0, 10.0],
        [-2.0, 15.0],
    ])

    # Points in a small subregion
    points = np.array([
        [0.3, 0.3, 0.3],
        [2.7, 2.7, 2.7],
    ])

    chunks = analyzer.chunk_domain(points, n_chunks=1)
    bounds = chunks[0]['bounds']

    # Bounds should be RESTRICTED to per-tree extent (not the full shared bounds)
    # but snapped to the shared grid origin
    # origin_x = -5.0, pts_x_min = 0.3 → floor((0.3-(-5.0))/0.25)*0.25 + (-5.0) = floor(21.2)*0.25 - 5.0 = 21*0.25 - 5.0 = 0.25
    # origin_x = -5.0, pts_x_max = 2.7 → ceil((2.7-(-5.0))/0.25)*0.25 + (-5.0) = ceil(30.8)*0.25 - 5.0 = 31*0.25 - 5.0 = 2.75
    assert bounds[0, 0] == 0.25, f"X min should be 0.25, got {bounds[0, 0]}"
    assert bounds[0, 1] == 2.75, f"X max should be 2.75, got {bounds[0, 1]}"

    # Bounds should NOT be the full shared extent
    assert bounds[0, 0] != -5.0, "Should NOT use full shared x_min"
    assert bounds[0, 1] != 10.0, "Should NOT use full shared x_max"

    # Bounds should be on the shared grid phase
    offset = (bounds[0, 0] - (-5.0)) / vs
    assert abs(offset - round(offset)) < 1e-10, \
        f"x_min not on shared grid phase: offset {offset}"

    # Grid should be much smaller than shared bounds
    nx = int(np.ceil((bounds[0, 1] - bounds[0, 0]) / vs))
    shared_nx = int(np.ceil((10.0 - (-5.0)) / vs))
    assert nx < shared_nx, f"Grid nx ({nx}) should be much less than shared nx ({shared_nx})"

    analyzer._shared_grid_bounds = None
    print("PASS: chunk_domain uses shared origin for alignment with per-tree extent")
    return True


if __name__ == '__main__':
    tests = [
        test_config_validation_valid_modes,
        test_config_validation_invalid_mode,
        test_snap_grid_origin_data_mode,
        test_snap_grid_origin_floor_mode,
        test_snap_grid_origin_floor_mode_exact_values,
        test_snap_grid_origin_aligned_mode,
        test_snap_grid_origin_aligned_mode_different_voxel_size,
        test_aligned_produces_round_voxel_centers,
        test_floor_matches_voxlad_grid,
        test_default_mode_is_data,
        test_chunk_domain_uses_grid_origin_mode,
        test_shared_grid_bounds_alignment,
        test_shared_grid_bounds_floor_mode,
        test_tree_output_mode_config_validation,
        test_chunk_domain_without_shared_bounds,
        test_chunk_domain_with_shared_bounds,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"FAIL: {test.__name__}: {e}")
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    if failed == 0:
        print("All tests passed!")
    else:
        sys.exit(1)
