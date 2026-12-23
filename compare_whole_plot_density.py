"""
Compare density profiles for the whole plot:
  1. Global-only (no vertical scaling)
  2. Vertically calibrated (as produced by the pipeline)
  3. VoxLAD reference model

Reconstructs global-only density by dividing out the vertical scaling factors
from the calibrated output.

Area indices are computed correctly as:
    AI = sum(density × voxel_volume) / total_canopy_projection_area
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from voxpy.data_models import VerticalProfile
from voxpy.vertical_calibrator import VerticalProfileCalibrator


def load_vertical_factors(csv_path: Path) -> tuple:
    """Load vertical scaling factors from CSV, return (heights, factors) arrays."""
    df = pd.read_csv(csv_path)
    heights = df['height_m'].values
    factors = df['scaling_factor'].values
    idx = np.argsort(heights)
    return heights[idx], factors[idx]


def get_vertical_factor_extrapolated(z_values: np.ndarray, sf_heights: np.ndarray,
                                     sf_values: np.ndarray,
                                     extrapolation_window: int = 5,
                                     lower_bound: float = 0.1) -> np.ndarray:
    """Compute vertical scaling factors: direct interpolation within calibration
    range, slope-based linear extrapolation outside.

    The boundary slope is estimated from the last/first ``extrapolation_window``
    data points via least-squares regression, giving smooth C1-continuous
    extrapolation that follows the factor curve's natural trend.

    Args:
        z_values: Array of voxel heights
        sf_heights: Sorted calibration factor heights
        sf_values: Calibration factor values (same order as sf_heights)
        extrapolation_window: Number of boundary points for slope estimation
        lower_bound: Minimum allowed factor value
    """
    cal_min, cal_max = sf_heights.min(), sf_heights.max()
    n = len(sf_values)

    # Boundary slopes via least-squares regression
    upper_n = min(extrapolation_window, n)
    upper_slope = np.polyfit(sf_heights[-upper_n:], sf_values[-upper_n:], 1)[0] if upper_n >= 2 else 0.0
    upper_boundary = sf_values[-1]

    lower_n = min(extrapolation_window, n)
    lower_slope = np.polyfit(sf_heights[:lower_n], sf_values[:lower_n], 1)[0] if lower_n >= 2 else 0.0
    lower_boundary = sf_values[0]

    # Direct interpolation within range (np.interp clamps at boundaries)
    result = np.interp(z_values, sf_heights, sf_values)

    # Override above cal_max with slope-based extrapolation
    above_mask = z_values > cal_max
    if above_mask.any():
        extrapolated = upper_boundary + upper_slope * (z_values[above_mask] - cal_max)
        result[above_mask] = np.maximum(extrapolated, lower_bound)

    # Override below cal_min with slope-based extrapolation
    below_mask = z_values < cal_min
    if below_mask.any():
        extrapolated = lower_boundary + lower_slope * (z_values[below_mask] - cal_min)
        result[below_mask] = np.maximum(extrapolated, lower_bound)

    return result


def build_layer_profile(z_values: np.ndarray, density_values: np.ndarray,
                        layer_thickness: float) -> VerticalProfile:
    """Build a vertical profile by averaging density per height layer (occupied voxels only)."""
    z_min = np.floor(z_values.min() / layer_thickness) * layer_thickness
    z_max = np.ceil(z_values.max() / layer_thickness) * layer_thickness
    layer_bottoms = np.arange(z_min, z_max, layer_thickness)

    mean_densities = []
    valid_bottoms = []
    for lb in layer_bottoms:
        mask = (z_values >= lb) & (z_values < lb + layer_thickness)
        if mask.sum() > 0:
            mean_densities.append(density_values[mask].mean())
            valid_bottoms.append(lb)

    return VerticalProfile(
        heights=np.array(valid_bottoms),
        density_values=np.array(mean_densities),
        layer_thickness=layer_thickness
    )


def compute_area_index(density_values: np.ndarray, voxel_size: float,
                       projection_area: float) -> float:
    """Compute area index: sum(density × voxel_volume) / projection_area."""
    voxel_volume = voxel_size ** 3
    total_area = density_values.sum() * voxel_volume
    return total_area / projection_area if projection_area > 0 else 0.0


def main():
    config_path = Path('input/britz_oak_whole_plot_v004_shared_grid_config_v3.yaml')
    with open(config_path) as f:
        config = yaml.safe_load(f)

    output_dir = Path(config['io']['output_dir'])
    layer_thickness = config['general']['layer_thickness']
    voxel_size = config['general']['voxel_size']

    # Load vertical scaling factor CSVs
    sf_dir = Path('output/britz_oak_transect_v004_shared_grid/vertical_calibration')
    vertical_factors = {}
    for dtype in ['lad', 'wad', 'pad']:
        csv_path = sf_dir / f"all_trees_scans_{dtype}_vertical_scaling_factors.csv"
        if csv_path.exists():
            vertical_factors[dtype] = load_vertical_factors(csv_path)
            print(f"Loaded {len(vertical_factors[dtype][0])} vertical factors for {dtype.upper()}")

    # Load VoxLAD reference models
    cal_config_path = Path('input/britz_oak_transect_v004_shared_grid_config.yaml')
    with open(cal_config_path) as f:
        transect_config = yaml.safe_load(f)

    calibrator = VerticalProfileCalibrator(transect_config)
    cal_models_config = transect_config['vertical_calibration']['calibration_models']
    for model_name, model_config in cal_models_config.items():
        model_type = model_config.get('model_type', 'unknown')
        calibrator.load_calibration_model(model_name, model_config, model_type)

    ref_profiles = {}
    for model_id, model in calibrator.calibration_models.items():
        for dtype in ['lad', 'wad', 'pad']:
            if model_id.endswith(f"_{dtype}"):
                ref_profiles[dtype] = model.vertical_profile

    # Load combined density data
    print("\nLoading combined density CSV...")
    density_df = pd.read_csv(output_dir / 'all_trees_combined_density.csv')
    n_trees = density_df['tree_id'].nunique()
    print(f"Loaded {len(density_df)} voxels across {n_trees} trees")

    # Compute per-tree projection areas (take first row per tree since repeated)
    trees = density_df.groupby('tree_id').first()

    # Projection area columns per density type
    proj_area_cols = {
        'lad': 'leaf_projection_area',
        'wad': 'wood_projection_area',
        'pad': 'plant_projection_area'
    }

    # Build profiles and compute area indices for each density type
    profiles = {}
    area_indices = {}

    for dtype in ['lad', 'wad', 'pad']:
        dtype_upper = dtype.upper()
        ai_label = {'lad': 'LAI', 'wad': 'WAI', 'pad': 'PAI'}[dtype]
        df = density_df[density_df['density_type'] == dtype_upper].copy()

        if len(df) == 0:
            print(f"No {dtype_upper} data found")
            continue

        # Total projection area across all trees for this density type
        total_proj_area = trees[proj_area_cols[dtype]].sum()

        print(f"\n{dtype_upper}: {len(df)} voxels, total projection area: {total_proj_area:.2f} m²")

        # ---- Calibrated (as produced by pipeline) ----
        cal_profile = build_layer_profile(df['z'].values, df['density_value'].values,
                                          layer_thickness)
        cal_ai = compute_area_index(df['density_value'].values, voxel_size, total_proj_area)

        # ---- Global-only (divide out vertical factors) ----
        if dtype in vertical_factors:
            sf_h, sf_v = vertical_factors[dtype]
            v_factors = get_vertical_factor_extrapolated(df['z'].values, sf_h, sf_v)
            global_only_density = df['density_value'].values / v_factors
        else:
            global_only_density = df['density_value'].values

        global_profile = build_layer_profile(df['z'].values, global_only_density,
                                             layer_thickness)
        go_ai = compute_area_index(global_only_density, voxel_size, total_proj_area)

        profiles[dtype] = {
            'calibrated': cal_profile,
            'global_only': global_profile,
            'reference': ref_profiles.get(dtype)
        }
        area_indices[dtype] = {'calibrated': cal_ai, 'global_only': go_ai}

        print(f"  Global-only {ai_label}: {go_ai:.4f}")
        print(f"  Calibrated  {ai_label}: {cal_ai:.4f}")

    # ---- Generate comparison plots ----
    plot_dir = output_dir / "scaling_comparison"
    plot_dir.mkdir(exist_ok=True)

    active = [dt for dt in ['lad', 'wad', 'pad'] if dt in profiles]
    n = len(active)

    fig, axes = plt.subplots(1, n, figsize=(7 * n, 9), squeeze=False)

    for idx, dtype in enumerate(active):
        ax = axes[0, idx]
        p = profiles[dtype]
        ai = area_indices[dtype]
        dtype_upper = dtype.upper()
        ai_label = {'lad': 'LAI', 'wad': 'WAI', 'pad': 'PAI'}[dtype]

        # Global-only profile
        prof = p['global_only']
        centers = prof.heights + prof.layer_thickness / 2
        ax.plot(prof.density_values, centers, color='blue', linewidth=2,
                label=f'Global only ({ai_label}={ai["global_only"]:.3f})')

        # Calibrated profile
        prof = p['calibrated']
        centers = prof.heights + prof.layer_thickness / 2
        ax.plot(prof.density_values, centers, color='red', linewidth=2,
                label=f'Vertically calibrated ({ai_label}={ai["calibrated"]:.3f})')

        # VoxLAD reference profile (shape only — different spatial extent)
        if p['reference'] is not None:
            prof = p['reference']
            centers = prof.heights + prof.layer_thickness / 2
            ax.plot(prof.density_values, centers, color='gray', linewidth=1.5,
                    linestyle='--', label=f'VoxLAD reference (transect)')

        ax.set_xlabel(f'{dtype_upper} (m\u00b2/m\u00b3)')
        ax.set_ylabel('Height (m)')
        ax.set_title(f'{dtype_upper} Profile Comparison\nWhole Plot ({n_trees} trees)')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Britz Oak Whole Plot: Global-Only vs Vertically Calibrated vs VoxLAD Reference',
                 fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plot_path = plot_dir / "whole_plot_scaling_comparison_grouped.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved comparison plot: {plot_path}")

    # ---- Save comparison profiles CSV ----
    all_heights = set()
    for dtype in active:
        for key in ['global_only', 'calibrated']:
            prof = profiles[dtype][key]
            all_heights.update(prof.heights.tolist())
        if profiles[dtype]['reference'] is not None:
            all_heights.update(profiles[dtype]['reference'].heights.tolist())

    heights_sorted = np.array(sorted(all_heights))
    result = {'height_m': heights_sorted}

    for dtype in active:
        for label, key in [('global_only', 'global_only'), ('calibrated', 'calibrated'),
                           ('reference', 'reference')]:
            col = f"{label}_{dtype}"
            prof = profiles[dtype][key]
            if prof is not None:
                result[col] = np.interp(heights_sorted, prof.heights, prof.density_values,
                                        left=0.0, right=0.0)
            else:
                result[col] = np.full_like(heights_sorted, np.nan)

    csv_path = plot_dir / "whole_plot_scaling_comparison_profiles.csv"
    pd.DataFrame(result).to_csv(csv_path, index=False)
    print(f"Saved comparison profiles: {csv_path}")

    # ---- Print summary ----
    print(f"\n{'='*60}")
    print(f"SUMMARY — Whole Plot Area Indices ({n_trees} trees)")
    print(f"{'='*60}")
    print(f"{'Metric':<8} {'Global-only':>12} {'Calibrated':>12}")
    print(f"{'-'*32}")
    for dtype in active:
        ai_label = {'lad': 'LAI', 'wad': 'WAI', 'pad': 'PAI'}[dtype]
        go = area_indices[dtype]['global_only']
        cal = area_indices[dtype]['calibrated']
        print(f"{ai_label:<8} {go:>12.4f} {cal:>12.4f}")
    print(f"\nTransect target LAI: 2.19")
    print(f"Per-tree mean LAI: {trees['lai'].mean():.4f}")


if __name__ == '__main__':
    main()
