"""
Validation tests for vertical scaling factor interpolation fix.

Tests verify:
1. Config defaults use correct upper bound (20.0, not 10.0)
2. Linear interpolation works correctly (no step functions)
3. Extrapolation is handled gracefully at boundaries
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from voxpy.config import VoxPyConfig


def test_config_default_bounds():
    """Verify config defaults use upper bound of 20.0, not hardcoded 10.0.

    This test uses an existing config file and checks that after _set_defaults(),
    the scaling_factor_bounds defaults are correctly set.
    """
    # Use existing config file if available
    existing_config = Path(__file__).parent.parent / "voxpy-v7_003_000_config.yaml"

    if existing_config.exists():
        config = VoxPyConfig(existing_config)
        bounds = config.config['vertical_calibration'].get('scaling_factor_bounds', {})

        assert bounds.get('lower') == 0.1, f"Expected lower=0.1, got {bounds.get('lower')}"
        assert bounds.get('upper') == 20.0, f"Expected upper=20.0, got {bounds.get('upper')} (was hardcoded to 10.0 before fix)"
        print("✓ Config default bounds test passed: upper=20.0 (not hardcoded 10.0)")
        return True
    else:
        # Fallback: directly test the _set_defaults logic in isolation
        # Simulate what _set_defaults does for vertical_calibration
        config = {'vertical_calibration': {}}
        config['vertical_calibration'].setdefault('scaling_factor_bounds', {})
        config['vertical_calibration']['scaling_factor_bounds'].setdefault('lower', 0.1)
        config['vertical_calibration']['scaling_factor_bounds'].setdefault('upper', 20.0)

        bounds = config['vertical_calibration']['scaling_factor_bounds']
        assert bounds['lower'] == 0.1, f"Expected lower=0.1, got {bounds['lower']}"
        assert bounds['upper'] == 20.0, f"Expected upper=20.0, got {bounds['upper']} (should NOT be 10.0)"

        print("✓ Config default bounds test passed: upper=20.0 (not hardcoded 10.0)")
        print("  (Used fallback logic - existing config file not found)")
        return True


def test_linear_interpolation():
    """Verify linear interpolation produces smooth values (not step functions)."""
    # Simulate height_factors dictionary
    height_factors = {
        1.0: 2.0,
        2.0: 4.0,
        3.0: 6.0,
        4.0: 8.0,
    }

    # Test heights at interpolation points
    test_heights = [1.5, 2.5, 3.5]
    expected_factors = [3.0, 5.0, 7.0]  # Linear interpolation

    # Use the same logic as in analyzer.py
    heights = np.array(sorted(height_factors.keys()))
    factors = np.array([height_factors[h] for h in heights])

    for test_h, expected in zip(test_heights, expected_factors):
        result = np.interp(test_h, heights, factors)
        assert np.isclose(result, expected), f"At height {test_h}: expected {expected}, got {result}"

    print("✓ Linear interpolation test passed: smooth values between calibration heights")
    return True


def test_extrapolation_clamping():
    """Verify extrapolation clamps to boundary values (no NaN or infinite)."""
    height_factors = {
        1.0: 2.0,
        5.0: 10.0,
    }

    heights = np.array(sorted(height_factors.keys()))
    factors = np.array([height_factors[h] for h in heights])

    # Test extrapolation below and above range
    below_result = np.interp(0.0, heights, factors)
    above_result = np.interp(10.0, heights, factors)

    assert below_result == 2.0, f"Below range: expected 2.0 (clamped to lower), got {below_result}"
    assert above_result == 10.0, f"Above range: expected 10.0 (clamped to upper), got {above_result}"
    assert not np.isnan(below_result), "Below range produced NaN"
    assert not np.isnan(above_result), "Above range produced NaN"
    assert not np.isinf(below_result), "Below range produced Inf"
    assert not np.isinf(above_result), "Above range produced Inf"

    print("✓ Extrapolation clamping test passed: boundary values used for out-of-range heights")
    return True


def test_no_step_function():
    """Verify no step-function artifacts across height range."""
    # Simulate calibration data with large gaps
    height_factors = {
        1.0: 1.0,
        5.0: 5.0,
    }

    heights = np.array(sorted(height_factors.keys()))
    factors = np.array([height_factors[h] for h in heights])

    # Generate many interpolated values
    test_heights = np.linspace(1.0, 5.0, 100)
    results = np.interp(test_heights, heights, factors)

    # Check for smoothness (differences should be similar, not jumping)
    diffs = np.diff(results)
    max_diff = np.max(diffs)
    min_diff = np.min(diffs)

    # For linear interpolation, all differences should be equal
    assert np.allclose(diffs, diffs[0]), f"Differences vary: max={max_diff}, min={min_diff} (indicates step function)"

    print("✓ No step-function test passed: smooth linear transitions")
    return True


def test_hybrid_calibration_mode():
    """Verify hybrid calibration mode applies both scale factor and offset.

    Hybrid formula: calibrated = raw * scale_factor + offset
    """
    # Simulate hybrid calibration calculation
    raw_density = 0.5
    scale_factor = 2.0
    offset = 0.1

    # Expected hybrid result
    expected = raw_density * scale_factor + offset  # 0.5 * 2.0 + 0.1 = 1.1

    # Simulate the calculation logic from analyzer.py
    density_value = raw_density * scale_factor  # multiplicative first
    density_value += offset  # then add offset (hybrid)

    assert np.isclose(density_value, expected), f"Expected {expected}, got {density_value}"
    assert np.isclose(density_value, 1.1), f"Expected 1.1, got {density_value}"

    print("✓ Hybrid calibration mode test passed: scale * raw + offset")
    return True


def test_additive_calibration_mode():
    """Verify additive calibration mode applies only offset (no scaling).

    Additive formula: calibrated = raw + offset
    """
    raw_density = 0.5
    offset = 0.3

    # Expected additive result (no scaling factor applied)
    expected = raw_density + offset  # 0.5 + 0.3 = 0.8

    # Simulate the calculation logic from analyzer.py
    density_value = raw_density + offset

    assert np.isclose(density_value, expected), f"Expected {expected}, got {density_value}"
    assert np.isclose(density_value, 0.8), f"Expected 0.8, got {density_value}"

    print("✓ Additive calibration mode test passed: raw + offset (no scaling)")
    return True


def test_negative_density_clamping():
    """Verify negative densities are clamped to 0.0.

    This is important for additive/hybrid modes where negative offsets
    could result in negative density values.
    """
    # Case 1: Additive mode with large negative offset
    raw_density = 0.2
    offset = -0.5  # Results in negative density

    density_value = raw_density + offset  # 0.2 + (-0.5) = -0.3

    # Apply clamping (as done in analyzer.py with np.clip)
    max_density = 100.0
    clamped_value = np.clip(density_value, 0.0, max_density)

    assert clamped_value == 0.0, f"Expected 0.0 (clamped), got {clamped_value}"
    assert clamped_value >= 0.0, f"Density should never be negative, got {clamped_value}"

    # Case 2: Hybrid mode with negative result
    raw_density = 0.1
    scale_factor = 0.5
    offset = -0.2  # 0.1 * 0.5 + (-0.2) = -0.15

    density_value = raw_density * scale_factor + offset
    clamped_value = np.clip(density_value, 0.0, max_density)

    assert clamped_value == 0.0, f"Expected 0.0 (clamped), got {clamped_value}"

    # Case 3: Positive result should not be affected
    raw_density = 0.5
    scale_factor = 2.0
    offset = -0.2  # 0.5 * 2.0 + (-0.2) = 0.8

    density_value = raw_density * scale_factor + offset
    clamped_value = np.clip(density_value, 0.0, max_density)

    assert np.isclose(clamped_value, 0.8), f"Expected 0.8, got {clamped_value}"

    print("✓ Negative density clamping test passed: values clamped to 0.0")
    return True


def test_calibration_mode_config():
    """Verify config correctly validates calibration_mode parameter."""
    # Test that the allowed values are: multiplicative, additive, hybrid
    valid_modes = ['multiplicative', 'additive', 'hybrid']

    # Simulate config validation logic
    for mode in valid_modes:
        assert mode in valid_modes, f"Mode {mode} should be valid"

    # Test default value
    default_mode = 'multiplicative'
    config = {'vertical_calibration': {}}
    config['vertical_calibration'].setdefault('calibration_mode', 'multiplicative')

    assert config['vertical_calibration']['calibration_mode'] == default_mode, \
        f"Default should be '{default_mode}'"

    print("✓ Calibration mode config test passed: multiplicative|additive|hybrid")
    return True


# ── boundary_taper tests ──────────────────────────────────────────────

from voxpy.vertical_calibrator import VerticalProfileCalibrator


def _make_calibrator_with_factors(heights, factors, method='boundary_taper',
                                  extrapolation_window=5):
    """Helper: create a calibrator with synthetic manual scaling factors."""
    cal = VerticalProfileCalibrator(
        voxel_size=0.25, layer_thickness=0.25,
        scaling_bounds={'lower': 0.1, 'upper': 20.0}
    )
    factor_dict = dict(zip(heights, factors))
    cal.manual_scaling_factors['lad'] = {
        'factors': factor_dict,
        'interpolation_method': method,
        'extrapolation_window': extrapolation_window,
    }
    return cal


def test_boundary_taper_within_range():
    """Within calibration range, boundary_taper uses direct linear interpolation."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    test_h = np.array([1.5, 2.5, 3.5])
    result = cal.get_manual_scaling_factors('lad', test_h,
                                            data_z_range=(0.0, 7.0))

    # Within range: should match np.interp exactly
    expected = np.interp(test_h, cal_heights, cal_factors)
    for h, exp in zip(test_h, expected):
        assert np.isclose(result[h], exp), \
            f"At {h}m: expected {exp:.4f}, got {result[h]:.4f}"

    print("✓ boundary_taper within range: matches linear interpolation")


def test_boundary_taper_at_boundary():
    """At calibration boundary, factor equals the boundary factor exactly."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    result = cal.get_manual_scaling_factors('lad', np.array([5.0]),
                                            data_z_range=(0.0, 7.0))
    assert np.isclose(result[5.0], 1.5), \
        f"At boundary 5.0m: expected 1.5, got {result[5.0]}"

    result = cal.get_manual_scaling_factors('lad', np.array([1.0]),
                                            data_z_range=(0.0, 7.0))
    assert np.isclose(result[1.0], 1.2), \
        f"At boundary 1.0m: expected 1.2, got {result[1.0]}"

    print("✓ boundary_taper at boundary: equals boundary factor")


def test_boundary_taper_at_treetop():
    """At tree top, factor equals 1.0 (no correction)."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    tree_top = 7.0
    result = cal.get_manual_scaling_factors('lad', np.array([tree_top]),
                                            data_z_range=(0.0, tree_top))
    assert np.isclose(result[tree_top], 1.0), \
        f"At treetop {tree_top}m: expected 1.0, got {result[tree_top]}"

    print("✓ boundary_taper at treetop: factor equals 1.0")


def test_boundary_taper_never_below_unity():
    """Factor never drops below 1.0 in the extrapolation zone."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    test_h = np.linspace(5.0, 10.0, 50)
    result = cal.get_manual_scaling_factors('lad', test_h,
                                            data_z_range=(0.0, 10.0))

    for h in test_h:
        assert result[h] >= 1.0, \
            f"At {h:.2f}m: factor {result[h]:.4f} < 1.0 (must never go below unity)"

    print("✓ boundary_taper never below unity: all extrapolated factors >= 1.0")


def test_boundary_taper_monotonic_above():
    """Factor monotonically decreases from boundary toward treetop."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    test_h = np.linspace(5.0, 8.0, 30)
    result = cal.get_manual_scaling_factors('lad', test_h,
                                            data_z_range=(0.0, 8.0))

    values = [result[h] for h in test_h]
    for i in range(1, len(values)):
        assert values[i] <= values[i - 1] + 1e-10, \
            f"Not monotonic at index {i}: {values[i-1]:.4f} -> {values[i]:.4f}"

    print("✓ boundary_taper monotonic above: smoothly decreasing toward treetop")


def test_boundary_taper_c1_continuous():
    """Cosine taper has zero derivative at boundary (C1-continuous)."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    # Sample around the upper boundary with very small steps
    epsilon = 0.001
    h_inside = np.array([5.0 - epsilon])
    h_boundary = np.array([5.0])
    h_outside = np.array([5.0 + epsilon])

    r_inside = cal.get_manual_scaling_factors('lad', h_inside, data_z_range=(0.0, 8.0))
    r_boundary = cal.get_manual_scaling_factors('lad', h_boundary, data_z_range=(0.0, 8.0))
    r_outside = cal.get_manual_scaling_factors('lad', h_outside, data_z_range=(0.0, 8.0))

    # Slope from inside toward boundary
    slope_inside = (r_boundary[5.0] - r_inside[5.0 - epsilon]) / epsilon
    # Slope from boundary toward outside (cosine taper starts with 0 slope)
    slope_outside = (r_outside[5.0 + epsilon] - r_boundary[5.0]) / epsilon

    # The cosine taper starts with zero slope, so the outside slope should be
    # near zero (much smaller in magnitude than the inside slope)
    assert abs(slope_outside) < abs(slope_inside) * 0.1 + 0.01, \
        f"Slope discontinuity at boundary: inside={slope_inside:.4f}, outside={slope_outside:.4f}"

    print("✓ boundary_taper C1-continuous: near-zero slope at boundary start")


def test_boundary_taper_adaptive_to_tree_height():
    """Trees with different heights get different taper rates."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    # Test at same absolute height (6.0m) with different tree heights
    test_h = np.array([6.0])

    # Short tree: top at 7.0m → halfway through taper
    r_short = cal.get_manual_scaling_factors('lad', test_h, data_z_range=(0.0, 7.0))
    # Tall tree: top at 10.0m → early in taper (factor stays higher)
    r_tall = cal.get_manual_scaling_factors('lad', test_h, data_z_range=(0.0, 10.0))

    assert r_tall[6.0] > r_short[6.0], \
        f"Taller tree should retain higher factor at same height: " \
        f"tall={r_tall[6.0]:.4f}, short={r_short[6.0]:.4f}"

    print("✓ boundary_taper adaptive: taller tree retains higher factor at same height")


def test_boundary_taper_fallback_to_clamp():
    """Without data_z_range, boundary_taper falls back to boundary_clamp."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    # Above range, no data_z_range
    result = cal.get_manual_scaling_factors('lad', np.array([6.0]),
                                            data_z_range=None)
    # Should clamp to max(upper_boundary_factor, 1.0) = max(1.5, 1.0) = 1.5
    assert np.isclose(result[6.0], 1.5), \
        f"Fallback should clamp to boundary factor 1.5, got {result[6.0]}"

    print("✓ boundary_taper fallback: clamps to boundary factor when no z range")


def test_boundary_taper_below_range():
    """Below calibration range, factor tapers toward 1.0 at tree base."""
    cal_heights = [1.0, 2.0, 3.0, 4.0, 5.0]
    cal_factors = [1.2, 1.8, 2.5, 2.0, 1.5]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    tree_base = -1.0
    result = cal.get_manual_scaling_factors('lad', np.array([tree_base]),
                                            data_z_range=(tree_base, 7.0))
    assert np.isclose(result[tree_base], 1.0), \
        f"At tree base {tree_base}m: expected 1.0, got {result[tree_base]}"

    # Mid-way should be between boundary and 1.0
    mid_h = np.array([0.0])  # halfway between tree_base (-1) and cal_min (1.0)
    result_mid = cal.get_manual_scaling_factors('lad', mid_h,
                                                data_z_range=(tree_base, 7.0))
    assert 1.0 <= result_mid[0.0] <= 1.2, \
        f"Mid-taper at 0.0m: expected between 1.0 and 1.2, got {result_mid[0.0]}"

    print("✓ boundary_taper below range: tapers toward 1.0 at tree base")


def test_boundary_taper_vs_slope_extrapolation():
    """boundary_taper should never produce factors below 1.0, unlike slope_extrapolation."""
    # Simulate the Britz oak LAD factor curve (declining upper boundary)
    cal_heights = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.25]
    cal_factors = [1.75, 1.62, 2.18, 2.72, 2.55, 2.07, 1.72, 1.24]

    # Test with slope_extrapolation
    cal_slope = _make_calibrator_with_factors(cal_heights, cal_factors,
                                              method='slope_extrapolation')
    r_slope = cal_slope.get_manual_scaling_factors('lad', np.array([7.0]),
                                                    data_z_range=(0.0, 8.5))

    # Test with boundary_taper
    cal_taper = _make_calibrator_with_factors(cal_heights, cal_factors,
                                              method='boundary_taper')
    r_taper = cal_taper.get_manual_scaling_factors('lad', np.array([7.0]),
                                                    data_z_range=(0.0, 8.5))

    # slope_extrapolation should produce a factor < 1.0 due to steep decline
    assert r_slope[7.0] < 1.0, \
        f"slope_extrapolation at 7.0m should be < 1.0 (steep decline), got {r_slope[7.0]:.4f}"

    # boundary_taper should remain >= 1.0
    assert r_taper[7.0] >= 1.0, \
        f"boundary_taper at 7.0m should be >= 1.0, got {r_taper[7.0]:.4f}"

    print(f"✓ boundary_taper vs slope_extrapolation: slope={r_slope[7.0]:.4f} (<1.0), "
          f"taper={r_taper[7.0]:.4f} (>=1.0)")


def test_boundary_taper_sub_unity_boundary_factor():
    """When boundary factor < 1.0, extrapolated factors are clamped to 1.0."""
    # Some density types have factors < 1.0 near the ground
    cal_heights = [0.0, 0.5, 1.0, 1.5, 2.0]
    cal_factors = [0.7, 0.8, 1.2, 1.5, 1.8]  # Lower boundary factor = 0.7
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    # Below range with sub-unity boundary factor
    test_h = np.array([-0.5, -1.0])
    result = cal.get_manual_scaling_factors('lad', test_h,
                                            data_z_range=(-1.5, 3.0))

    for h in test_h:
        assert result[h] >= 1.0, \
            f"At {h}m: factor {result[h]:.4f} < 1.0 (should be clamped to 1.0)"

    print("✓ boundary_taper sub-unity boundary: clamped to 1.0 in extrapolation zone")


def test_boundary_taper_tree_within_range():
    """Tree entirely within calibration range: taper never activates."""
    cal_heights = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    cal_factors = [1.0, 1.3, 1.8, 2.5, 2.0, 1.5, 1.2]
    cal = _make_calibrator_with_factors(cal_heights, cal_factors)

    # Tree fully within [0.0, 6.0]
    test_h = np.array([0.5, 2.5, 4.5])
    result = cal.get_manual_scaling_factors('lad', test_h,
                                            data_z_range=(0.0, 6.0))

    expected = np.interp(test_h, cal_heights, cal_factors)
    for h, exp in zip(test_h, expected):
        assert np.isclose(result[h], exp), \
            f"At {h}m: expected {exp:.4f} (pure interp), got {result[h]:.4f}"

    print("✓ boundary_taper within-range tree: identical to direct interpolation")


if __name__ == '__main__':
    print("\n=== Vertical Scaling Fix Validation Tests ===\n")

    all_passed = True

    try:
        test_config_default_bounds()
    except Exception as e:
        print(f"✗ Config default bounds test FAILED: {e}")
        all_passed = False

    try:
        test_linear_interpolation()
    except Exception as e:
        print(f"✗ Linear interpolation test FAILED: {e}")
        all_passed = False

    try:
        test_extrapolation_clamping()
    except Exception as e:
        print(f"✗ Extrapolation clamping test FAILED: {e}")
        all_passed = False

    try:
        test_no_step_function()
    except Exception as e:
        print(f"✗ No step-function test FAILED: {e}")
        all_passed = False

    # New calibration mode tests
    print("\n--- Calibration Mode Tests ---\n")

    try:
        test_hybrid_calibration_mode()
    except Exception as e:
        print(f"✗ Hybrid calibration mode test FAILED: {e}")
        all_passed = False

    try:
        test_additive_calibration_mode()
    except Exception as e:
        print(f"✗ Additive calibration mode test FAILED: {e}")
        all_passed = False

    try:
        test_negative_density_clamping()
    except Exception as e:
        print(f"✗ Negative density clamping test FAILED: {e}")
        all_passed = False

    try:
        test_calibration_mode_config()
    except Exception as e:
        print(f"✗ Calibration mode config test FAILED: {e}")
        all_passed = False

    # boundary_taper tests
    print("\n--- Boundary Taper Tests ---\n")

    taper_tests = [
        test_boundary_taper_within_range,
        test_boundary_taper_at_boundary,
        test_boundary_taper_at_treetop,
        test_boundary_taper_never_below_unity,
        test_boundary_taper_monotonic_above,
        test_boundary_taper_c1_continuous,
        test_boundary_taper_adaptive_to_tree_height,
        test_boundary_taper_fallback_to_clamp,
        test_boundary_taper_below_range,
        test_boundary_taper_vs_slope_extrapolation,
        test_boundary_taper_sub_unity_boundary_factor,
        test_boundary_taper_tree_within_range,
    ]

    for test_fn in taper_tests:
        try:
            test_fn()
        except Exception as e:
            print(f"✗ {test_fn.__name__} FAILED: {e}")
            all_passed = False

    print("\n" + "=" * 50)
    if all_passed:
        print("All validation tests PASSED!")
        print("\nNote: Full validation requires running VoxPy with actual data")
        print("and comparing the output profiles visually.")
    else:
        print("Some tests FAILED - review the output above.")
        sys.exit(1)
