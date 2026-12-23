"""
Regenerate vertical calibration and scaling comparison plots from saved CSV data.

Reads the calibration model files and previously saved profile/scaling factor CSVs
to recreate all calibration plots without re-running the full pipeline.

Produces:
  1. Enhanced vertical calibration plots (LAD/WAD/PAD + summary)
  2. Scaling comparison plots (global-only vs calibrated vs reference)

Usage:
    python regenerate_calibration_plots.py --config_file <config.yaml>
    python regenerate_calibration_plots.py --config_file <config.yaml> --output_dir <dir>
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import yaml

# Add voxpy package to path
sys.path.insert(0, str(Path(__file__).parent))

from voxpy.data_models import CalibrationModel, VerticalProfile
from voxpy.vertical_calibrator import VerticalProfileCalibrator
from voxpy.file_io import FileIOHandler
from voxpy.scaling_comparison import ScalingComparisonEngine


def load_scaling_factors_from_csv(cal_dir: Path, prefix: str) -> dict:
    """Load vertical scaling factors from saved CSVs."""
    scaling_factors = {}
    for density_type in ['lad', 'wad', 'pad']:
        csv_path = cal_dir / f"{prefix}_{density_type}_vertical_scaling_factors.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            scaling_factors[density_type] = dict(zip(df['height_m'], df['scaling_factor']))
            print(f"Loaded {len(df)} scaling factors for {density_type.upper()} from {csv_path.name}")
    return scaling_factors


def load_raw_profiles(output_dir: Path) -> dict:
    """Load raw (pre-calibration) VoxPy profiles from saved CSVs.

    Returns dict keyed by density type with VerticalProfile values.
    """
    profiles = {}
    for density_type in ['lad', 'wad', 'pad']:
        csv_path = output_dir / f"raw_voxpy_{density_type}_profile.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            col = f"raw_{density_type}_density"
            if 'height_m' in df.columns and col in df.columns:
                heights = df['height_m'].values
                densities = df[col].values
                layer_thickness = np.median(np.diff(heights)) if len(heights) > 1 else 0.25
                profiles[density_type] = VerticalProfile(heights, densities, layer_thickness)
                print(f"Loaded raw {density_type.upper()} profile: {len(heights)} layers from {csv_path.name}")
    return profiles


def build_calibrated_profiles(raw_profiles: dict, scaling_factors: dict) -> dict:
    """Apply vertical scaling factors to raw profiles to reconstruct calibrated profiles.

    For each height in the raw profile, interpolates the scaling factor and
    multiplies the raw density. Heights outside the scaling factor range get
    factor=1.0 (no scaling).
    """
    calibrated = {}
    for dtype, raw_prof in raw_profiles.items():
        if dtype not in scaling_factors or not scaling_factors[dtype]:
            print(f"No scaling factors for {dtype.upper()}, using raw profile as calibrated")
            calibrated[dtype] = raw_prof
            continue

        sf_heights = np.array(sorted(scaling_factors[dtype].keys()))
        sf_values = np.array([scaling_factors[dtype][h] for h in sf_heights])

        # Interpolate scaling factors to raw profile heights
        # Use factor=1.0 outside the calibrated range
        factors = np.interp(raw_prof.heights, sf_heights, sf_values,
                            left=sf_values[0], right=sf_values[-1])

        cal_densities = raw_prof.density_values * factors
        calibrated[dtype] = VerticalProfile(raw_prof.heights, cal_densities,
                                            raw_prof.layer_thickness)
        print(f"Built calibrated {dtype.upper()} profile: {len(cal_densities)} layers")

    return calibrated


def get_reference_profiles(calibration_models: dict) -> dict:
    """Extract per-density-type reference profiles from loaded calibration models."""
    ref_profiles = {}
    for model_id, model in calibration_models.items():
        # Model IDs are like "VoxLAD_TLS_lad", "VoxLAD_TLS_wad", etc.
        for dtype in ['lad', 'wad', 'pad']:
            if model_id.endswith(f"_{dtype}"):
                ref_profiles[dtype] = model.vertical_profile
                break
    return ref_profiles


def main():
    parser = argparse.ArgumentParser(
        description='Regenerate vertical calibration and scaling comparison plots')
    parser.add_argument('--config_file', required=True, help='Path to VoxPy config YAML')
    parser.add_argument('--output_dir', help='Override output directory (default: from config)')
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config_file)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(config['io']['output_dir'])

    # Determine prefix from mode
    mode = config['general']['mode']
    prefix = mode  # e.g., "all_trees_scans"
    cal_dir = output_dir / "vertical_calibration"

    print(f"Output directory: {output_dir}")
    print(f"Using prefix: {prefix}")
    print()

    # ----------------------------------------------------------------
    # Load calibration models (VoxLAD reference profiles)
    # ----------------------------------------------------------------
    cal_config = config.get('vertical_calibration', {})
    calibration_models_config = cal_config.get('calibration_models', {})

    calibration_models = {}
    if calibration_models_config:
        calibrator = VerticalProfileCalibrator(config)
        for model_name, model_config in calibration_models_config.items():
            model_type = model_config.get('model_type', 'unknown')
            calibrator.load_calibration_model(model_name, model_config, model_type)
        calibration_models = calibrator.calibration_models
        print(f"Loaded {len(calibration_models)} calibration model(s)")
    else:
        print("Warning: No calibration_models section in config")

    # ----------------------------------------------------------------
    # 1. Vertical calibration plots
    # ----------------------------------------------------------------
    if cal_dir.exists():
        print(f"\n--- Vertical Calibration Plots ---")
        scaling_factors = load_scaling_factors_from_csv(cal_dir, prefix)

        file_handler = FileIOHandler(config)
        file_handler.create_enhanced_vertical_profile_plots(
            cal_dir, prefix, calibration_models, scaling_factors
        )
    else:
        print(f"\nSkipping vertical calibration plots (directory not found: {cal_dir})")
        scaling_factors = {}

    # ----------------------------------------------------------------
    # 2. Scaling comparison plots
    # ----------------------------------------------------------------
    print(f"\n--- Scaling Comparison Plots ---")

    # Check if scaling comparison CSVs already exist (from a runtime run)
    sc_dir = output_dir / "scaling_comparison"
    existing_sc_csv = list(sc_dir.glob("*_scaling_comparison_profiles.csv")) if sc_dir.exists() else []

    if existing_sc_csv:
        # Postprocess from existing CSV
        print(f"Found existing comparison profiles: {existing_sc_csv[0].name}")
        sc_engine = ScalingComparisonEngine(config)
        # Override to enable
        sc_engine.enabled = True
        if sc_engine.load_comparison_data(sc_dir):
            sc_engine.generate_plots(sc_dir, prefix)
        else:
            print("Failed to load existing scaling comparison data")
    else:
        # Reconstruct from raw profiles + scaling factors + reference models
        raw_profiles = load_raw_profiles(output_dir)
        if not raw_profiles:
            print("No raw VoxPy profiles found — cannot generate scaling comparison plots")
            print("(expected files like raw_voxpy_lad_profile.csv in output directory)")
        else:
            # Load scaling factors if not already loaded
            if not scaling_factors and cal_dir.exists():
                scaling_factors = load_scaling_factors_from_csv(cal_dir, prefix)

            # Build calibrated profiles
            calibrated_profiles = build_calibrated_profiles(raw_profiles, scaling_factors)

            # Get reference profiles from calibration models
            ref_profiles = get_reference_profiles(calibration_models)

            # Populate ScalingComparisonEngine
            sc_engine = ScalingComparisonEngine(config)
            sc_engine.enabled = True

            for dtype in ['lad', 'wad', 'pad']:
                if dtype in raw_profiles:
                    sc_engine.capture_global_only_data(dtype, None, raw_profiles[dtype])
                if dtype in calibrated_profiles:
                    sc_engine.capture_calibrated_profile(dtype, calibrated_profiles[dtype])
                if dtype in ref_profiles:
                    sc_engine.set_reference_profile(dtype, ref_profiles[dtype])

            # Load target area indices from config
            target_values = config.get('density', {}).get('target_values', {})
            target_ai = {}
            for key, ai_key in [('lai', 'lad'), ('wai', 'wad'), ('pai', 'pad')]:
                val = target_values.get(key)
                if val is not None:
                    target_ai[ai_key] = val
            if target_ai:
                sc_engine.set_target_area_indices(target_ai)

            # Save comparison CSV and generate plots
            sc_dir = output_dir / "scaling_comparison"
            sc_dir.mkdir(exist_ok=True)
            sc_engine.save_comparison_profiles(sc_dir, prefix)
            sc_engine.generate_plots(sc_dir, prefix)

    print("\nPlot regeneration complete.")


if __name__ == '__main__':
    main()
