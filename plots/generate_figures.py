#!/usr/bin/env python3
"""
VoxPy Publication Figures - Main Entry Point.

Generates Elsevier Remote Sensing of Environment (RSE) quality figures from
VoxPy analysis outputs. Configuration is loaded from config.yaml in the same
directory.

Figure numbering matches manuscript order:
  1. Crown Layer Comparison                 (manuscript Fig 1)
  2. Vertical Calibration Panel             (manuscript Fig 2)
  3. Tree Metrics Dashboard                 (manuscript Fig 3)
  4. VoxPy Processing Workflow              (manuscript Fig 6)
  5. Spatial Tree Metrics Distribution      (manuscript Fig 4)
  6. Data Acquisition Board                 (manuscript Fig 5)
  7. SSIM Vertical Profile                  (Extended Data Fig 1)
  8. Hemispherical Photography Comparison   (Extended Data Fig 2)
  9. Five-Tier Spatial Comparison            (Supplementary Figure S7)
 10. SNAP S2 LAI Analysis                   (Supplementary Figure S8)

All figures output PNG, SVG, PDF, TIFF, and EPS (RSE-preferred raster+vector).
Widths are set to RSE column widths: 90mm (single), 140mm (1.5-col), or
190mm (double).

When generating all figures (no --figure flag), computed statistics are
exported to manuscript/computed/ as .tex files for Jinja2 injection.

Usage:
    python generate_figures.py              # Generate all figures + stats
    python generate_figures.py --figure 1   # Generate only Figure 1
    python generate_figures.py --config path/to/config.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure the code directory is on the path
sys.path.insert(0, str(Path(__file__).parent))

import plot_utils as pu


def main() -> None:
    """Parse arguments and dispatch figure generation."""
    parser = argparse.ArgumentParser(
        description="Generate VoxPy publication figures."
    )
    parser.add_argument(
        "--figure", type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], default=None,
        help="Generate only this figure (default: all). 7 = ED Fig 1 SSIM, 8 = ED Fig 2 Hemiphoto, 9 = Supp Five-Tier, 10 = Supp SNAP LAI.",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config.yaml (default: config.yaml in script directory).",
    )
    args = parser.parse_args()

    # Resolve config path
    if args.config:
        config_path = Path(args.config)
    else:
        config_path = Path(__file__).parent / "config.yaml"

    cfg = pu.load_config(config_path)
    pu.setup_typography(cfg)

    print("=" * 60)
    print("VoxPy Publication Figures")
    print("=" * 60)

    t0 = time.time()
    figures_to_generate = [args.figure] if args.figure else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    if 1 in figures_to_generate:
        import fig1_crown_layers
        fig1_crown_layers.generate(cfg)

    if 2 in figures_to_generate:
        import fig2_calibration
        fig2_calibration.generate(cfg)

    if 3 in figures_to_generate:
        import fig3_dashboard
        fig3_dashboard.generate(cfg)

    if 4 in figures_to_generate:
        import fig4_workflow
        fig4_workflow.generate(cfg)

    if 5 in figures_to_generate:
        import fig5_spatial
        fig5_spatial.generate(cfg)

    if 6 in figures_to_generate:
        import fig6_data_acquisition
        fig6_data_acquisition.generate(cfg)

    if 7 in figures_to_generate:
        import fig_ed1_ssim
        fig_ed1_ssim.generate(cfg)

    if 8 in figures_to_generate:
        import fig_ed2_hemiphoto
        fig_ed2_hemiphoto.generate(cfg)

    if 9 in figures_to_generate:
        import fig_s_five_tier
        fig_s_five_tier.generate(cfg)

    if 10 in figures_to_generate:
        import fig_s_snap_lai
        fig_s_snap_lai.generate(cfg)

    # Export computed statistics for manuscript injection
    if args.figure is None:
        import stats_exporter
        stats_exporter.export_computed_values(cfg)

    elapsed = time.time() - t0
    print(f"\nAll figures complete in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
