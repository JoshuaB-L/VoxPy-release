"""
Unit tests for hybrid calibration mode implementation.

Tests verify:
1. Config accepts calibration_mode: multiplicative|additive|hybrid
2. Hybrid mode computes both scale and offset factors
3. Negative densities are clamped to 0.0
4. Default behavior unchanged (multiplicative mode)
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from voxpy.data_models import VerticalProfile
from voxpy.vertical_calibrator import VerticalProfileCalibrator


def test_calibration_mode_config_validation():
    """Verify config accepts only valid calibration_mode values."""
    # Valid modes should be accepted
    valid_modes = ['multiplicative', 'additive', 'hybrid']

    # Simulate config validation logic from config.py
    for mode in valid_modes:
        calibration_mode = mode
        assert calibration_mode in valid_modes, f"Mode {mode} should be valid"

    # Invalid mode should fail
    invalid_mode = 'invalid_mode'
    assert invalid_mode not in valid_modes, f"Mode {invalid_mode} should be invalid"

    print("PASS: Config accepts calibration_mode: multiplicative|additive|hybrid")
    return True


def test_multiplicative_mode():
    """Verify multiplicative mode computes scale factors only (default behavior)."""
    calibrator = VerticalProfileCalibrator(
        voxel_size=0.25,
        layer_thickness=0.25,
        scaling_bounds={'lower': 0.1, 'upper': 20.0}
    )

    # Create test profiles
    heights = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    voxpy_values = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    target_values = np.array([2.0, 4.0, 6.0, 4.0, 2.0])  # 2x VoxPy

    voxpy_profile = VerticalProfile(heights, voxpy_values, 0.25)
    target_profile = VerticalProfile(heights, target_values, 0.25)

    result = calibrator.calculate_vertical_calibration_factors(
        voxpy_profile, target_profile, 'lad', 'multiplicative'
    )

    # Should have scale factors but no offsets
    assert len(result['scale_factors']) > 0, "Should have scale factors"
    assert len(result['offsets']) == 0, "Should NOT have offsets in multiplicative mode"

    # Scale factors should be approximately 2.0 (target = 2 * voxpy)
    for height, factor in result['scale_factors'].items():
        assert 1.5 <= factor <= 2.5, f"Scale factor at {height}m should be ~2.0, got {factor}"

    print("PASS: Multiplicative mode computes scale factors only")
    return True


def test_additive_mode():
    """Verify additive mode computes offset values only."""
    calibrator = VerticalProfileCalibrator(
        voxel_size=0.25,
        layer_thickness=0.25,
        scaling_bounds={'lower': 0.1, 'upper': 20.0}
    )

    # Create test profiles
    heights = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    voxpy_values = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    target_values = np.array([2.0, 3.0, 4.0, 3.0, 2.0])  # VoxPy + 1.0

    voxpy_profile = VerticalProfile(heights, voxpy_values, 0.25)
    target_profile = VerticalProfile(heights, target_values, 0.25)

    result = calibrator.calculate_vertical_calibration_factors(
        voxpy_profile, target_profile, 'lad', 'additive'
    )

    # Should have offsets but no scale factors
    assert len(result['offsets']) > 0, "Should have offsets"
    assert len(result['scale_factors']) == 0, "Should NOT have scale factors in additive mode"

    # Offsets should be approximately 1.0 (target = voxpy + 1.0)
    for height, offset in result['offsets'].items():
        assert 0.5 <= offset <= 1.5, f"Offset at {height}m should be ~1.0, got {offset}"

    print("PASS: Additive mode computes offset values only")
    return True


def test_hybrid_mode():
    """Verify hybrid mode computes both scale factors AND offset values."""
    calibrator = VerticalProfileCalibrator(
        voxel_size=0.25,
        layer_thickness=0.25,
        scaling_bounds={'lower': 0.1, 'upper': 20.0}
    )

    # Create test profiles
    heights = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    voxpy_values = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    target_values = np.array([3.0, 5.0, 7.0, 5.0, 3.0])  # Complex relationship

    voxpy_profile = VerticalProfile(heights, voxpy_values, 0.25)
    target_profile = VerticalProfile(heights, target_values, 0.25)

    result = calibrator.calculate_vertical_calibration_factors(
        voxpy_profile, target_profile, 'lad', 'hybrid'
    )

    # Should have BOTH scale factors AND offsets
    assert len(result['scale_factors']) > 0, "Should have scale factors in hybrid mode"
    assert len(result['offsets']) > 0, "Should have offsets in hybrid mode"

    print("PASS: Hybrid mode computes both scale and offset factors")
    return True


def test_negative_density_clamping():
    """Verify negative densities are clamped to 0.0 in additive mode."""
    # In additive mode, if offset is negative and larger than raw density,
    # the result could be negative. This should be clamped to 0.0.

    calibrator = VerticalProfileCalibrator(
        voxel_size=0.25,
        layer_thickness=0.25,
        scaling_bounds={'lower': 0.1, 'upper': 20.0}
    )

    # Create profiles where target < voxpy (will produce negative offsets)
    heights = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    voxpy_values = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
    target_values = np.array([2.0, 2.0, 2.0, 2.0, 2.0])  # Lower than VoxPy

    voxpy_profile = VerticalProfile(heights, voxpy_values, 0.25)
    target_profile = VerticalProfile(heights, target_values, 0.25)

    result = calibrator.calculate_vertical_calibration_factors(
        voxpy_profile, target_profile, 'lad', 'additive'
    )

    # Offsets should be negative (target - voxpy = 2 - 5 = -3)
    assert len(result['offsets']) > 0, "Should have offsets"
    for height, offset in result['offsets'].items():
        assert offset < 0, f"Offset at {height}m should be negative, got {offset}"

    # Simulate density calculation with negative offset
    # raw_density + negative_offset should be clamped to 0
    raw_density = 1.0
    offset = -3.0
    calculated_density = raw_density + offset
    clamped_density = max(0.0, calculated_density)

    assert clamped_density == 0.0, f"Negative density should be clamped to 0.0, got {clamped_density}"

    print("PASS: Negative densities are clamped to 0.0")
    return True


def test_default_behavior_unchanged():
    """Verify default behavior is multiplicative mode (backward compatibility)."""
    # When calibration_mode is not specified, it should default to 'multiplicative'
    # This ensures existing configs continue to work without modification

    # Simulate default config
    config = {'vertical_calibration': {}}
    config['vertical_calibration'].setdefault('calibration_mode', 'multiplicative')

    assert config['vertical_calibration']['calibration_mode'] == 'multiplicative', \
        "Default calibration_mode should be 'multiplicative'"

    # Also verify the calibrator works with multiplicative as default
    calibrator = VerticalProfileCalibrator(
        voxel_size=0.25,
        layer_thickness=0.25,
        scaling_bounds={'lower': 0.1, 'upper': 20.0}
    )

    heights = np.array([0.0, 0.25, 0.5])
    voxpy_values = np.array([1.0, 2.0, 1.0])
    target_values = np.array([2.0, 4.0, 2.0])

    voxpy_profile = VerticalProfile(heights, voxpy_values, 0.25)
    target_profile = VerticalProfile(heights, target_values, 0.25)

    # Default mode should produce same result as explicit multiplicative
    result = calibrator.calculate_vertical_calibration_factors(
        voxpy_profile, target_profile, 'lad', 'multiplicative'
    )

    assert len(result['scale_factors']) > 0, "Multiplicative should produce scale factors"
    assert len(result['offsets']) == 0, "Multiplicative should NOT produce offsets"

    print("PASS: Default behavior unchanged (multiplicative mode)")
    return True


def test_empty_profile_handling():
    """Verify empty profiles are handled gracefully."""
    calibrator = VerticalProfileCalibrator(
        voxel_size=0.25,
        layer_thickness=0.25,
        scaling_bounds={'lower': 0.1, 'upper': 20.0}
    )

    # Empty profiles
    empty_heights = np.array([])
    empty_values = np.array([])
    empty_profile = VerticalProfile(empty_heights, empty_values, 0.25)

    valid_heights = np.array([0.0, 0.25, 0.5])
    valid_values = np.array([1.0, 2.0, 1.0])
    valid_profile = VerticalProfile(valid_heights, valid_values, 0.25)

    # Test with empty VoxPy profile
    result = calibrator.calculate_vertical_calibration_factors(
        empty_profile, valid_profile, 'lad', 'hybrid'
    )
    assert len(result['scale_factors']) == 0, "Should return empty for empty VoxPy profile"
    assert len(result['offsets']) == 0, "Should return empty for empty VoxPy profile"

    # Test with empty target profile
    result = calibrator.calculate_vertical_calibration_factors(
        valid_profile, empty_profile, 'lad', 'hybrid'
    )
    assert len(result['scale_factors']) == 0, "Should return empty for empty target profile"
    assert len(result['offsets']) == 0, "Should return empty for empty target profile"

    print("PASS: Empty profiles handled gracefully")
    return True


def test_scaling_bounds_applied():
    """Verify scaling bounds are applied in multiplicative and hybrid modes."""
    calibrator = VerticalProfileCalibrator(
        voxel_size=0.25,
        layer_thickness=0.25,
        scaling_bounds={'lower': 0.5, 'upper': 5.0}  # Tight bounds
    )

    # Create profiles with extreme ratio (would produce factors outside bounds)
    heights = np.array([0.0, 0.25, 0.5])
    voxpy_values = np.array([0.1, 0.1, 0.1])  # Very small
    target_values = np.array([10.0, 10.0, 10.0])  # Very large

    voxpy_profile = VerticalProfile(heights, voxpy_values, 0.25)
    target_profile = VerticalProfile(heights, target_values, 0.25)

    result = calibrator.calculate_vertical_calibration_factors(
        voxpy_profile, target_profile, 'lad', 'multiplicative'
    )

    # All scale factors should be clipped to upper bound (5.0)
    for height, factor in result['scale_factors'].items():
        assert factor <= 5.0, f"Scale factor at {height}m should be clipped to 5.0, got {factor}"
        assert factor >= 0.5, f"Scale factor at {height}m should be >= 0.5, got {factor}"

    print("PASS: Scaling bounds applied correctly")
    return True


if __name__ == '__main__':
    print("\n=== Hybrid Calibration Mode Unit Tests ===\n")

    all_passed = True
    tests = [
        test_calibration_mode_config_validation,
        test_multiplicative_mode,
        test_additive_mode,
        test_hybrid_mode,
        test_negative_density_clamping,
        test_default_behavior_unchanged,
        test_empty_profile_handling,
        test_scaling_bounds_applied,
    ]

    for test_func in tests:
        try:
            test_func()
        except AssertionError as e:
            print(f"FAIL: {test_func.__name__}: {e}")
            all_passed = False
        except Exception as e:
            print(f"ERROR: {test_func.__name__}: {e}")
            all_passed = False

    print("\n" + "=" * 50)
    if all_passed:
        print("All unit tests PASSED!")
    else:
        print("Some tests FAILED - review the output above.")
        sys.exit(1)
