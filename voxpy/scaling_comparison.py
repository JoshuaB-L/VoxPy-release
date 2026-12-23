"""
Scaling comparison module for VoxPy v7.

Captures global-only and vertically calibrated density profiles side by side,
saves intermediate grids and comparison CSVs, and generates comparison plots
so users can visually assess the effect of vertical calibration.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List

from .data_models import VerticalProfile, DensityGrid


@dataclass
class ScalingComparisonData:
    """Container for comparison data for a single density type."""
    density_type: str
    global_only_profile: Optional[VerticalProfile] = None
    calibrated_profile: Optional[VerticalProfile] = None
    reference_profile: Optional[VerticalProfile] = None
    global_only_grid: Optional[DensityGrid] = None


class ScalingComparisonEngine:
    """Engine for comparing global-only vs vertically calibrated density profiles."""

    def __init__(self, config: dict):
        """
        Initialize from full VoxPy config dict.

        Args:
            config: Full validated VoxPy configuration dictionary
        """
        self.sc_config = config.get('vertical_calibration', {}).get('scaling_comparison', {})
        self.enabled = self.sc_config.get('enabled', False)
        self.mode = self.sc_config.get('mode', 'runtime')
        self.plot_layout = self.sc_config.get('plot_layout', 'grouped')
        self.include_reference = self.sc_config.get('include_reference_model', True)
        self.density_types = self.sc_config.get('density_types', ['lad', 'wad', 'pad'])

        # Storage keyed by density type
        self._data: Dict[str, ScalingComparisonData] = {}

        # Target/implied area indices (LAI, WAI, PAI) keyed by density type
        # These are the ground-truth AI values from the scaling factor derivation.
        self._target_indices: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Runtime capture methods
    # ------------------------------------------------------------------

    def set_target_area_indices(self, indices: Dict[str, float]) -> None:
        """Store target/implied area index values (LAI, WAI, PAI) keyed by density type.

        These are the values that VoxPy's scaling factor derivation was designed to achieve.
        Both global-only and calibrated grids should integrate to these values.
        """
        self._target_indices.update(indices)

    def capture_global_only_data(self, dtype: str, grid: DensityGrid,
                                 profile: VerticalProfile) -> None:
        """Store the global-only (pre-vertical-calibration) grid and profile."""
        if dtype not in self.density_types:
            return
        if dtype not in self._data:
            self._data[dtype] = ScalingComparisonData(density_type=dtype)
        self._data[dtype].global_only_profile = profile
        self._data[dtype].global_only_grid = grid

    def capture_calibrated_profile(self, dtype: str,
                                    profile: VerticalProfile) -> None:
        """Store the vertically calibrated profile."""
        if dtype not in self.density_types:
            return
        if dtype not in self._data:
            self._data[dtype] = ScalingComparisonData(density_type=dtype)
        self._data[dtype].calibrated_profile = profile

    def set_reference_profile(self, dtype: str,
                               profile: VerticalProfile) -> None:
        """Store the reference model (VoxLAD / AMAPVox) profile."""
        if dtype not in self.density_types:
            return
        if dtype not in self._data:
            self._data[dtype] = ScalingComparisonData(density_type=dtype)
        self._data[dtype].reference_profile = profile

    # ------------------------------------------------------------------
    # Save methods
    # ------------------------------------------------------------------

    def save_global_only_grids(self, output_dir: Path, prefix: str) -> None:
        """Save global-only density grids as CSV files."""
        for dtype, data in self._data.items():
            grid = data.global_only_grid
            if grid is None or len(grid.voxel_centers) == 0:
                continue
            df = pd.DataFrame({
                'x': grid.voxel_centers[:, 0],
                'y': grid.voxel_centers[:, 1],
                'z': grid.voxel_centers[:, 2],
                'density': grid.density_values,
                'voxel_points': grid.voxel_point_counts,
            })
            out_path = output_dir / f"{prefix}_global_only_{dtype}_grid.csv"
            df.to_csv(out_path, index=False)
            print(f"Saved global-only {dtype.upper()} grid to {out_path.name}")

    def save_comparison_profiles(self, output_dir: Path, prefix: str) -> None:
        """Save a combined CSV with global-only, calibrated, and reference profiles."""
        # Collect all unique heights across every profile
        all_heights: set = set()
        for data in self._data.values():
            for prof in (data.global_only_profile, data.calibrated_profile, data.reference_profile):
                if prof is not None:
                    all_heights.update(prof.heights.tolist())

        if not all_heights:
            return

        heights_sorted = np.array(sorted(all_heights))
        result: Dict[str, np.ndarray] = {'height_m': heights_sorted}

        for dtype, data in self._data.items():
            for label, prof in [('global_only', data.global_only_profile),
                                ('calibrated', data.calibrated_profile),
                                ('reference', data.reference_profile)]:
                col = f"{label}_{dtype}"
                if prof is not None:
                    # Interpolate onto the common height axis
                    result[col] = np.interp(heights_sorted, prof.heights, prof.density_values,
                                            left=0.0, right=0.0)
                else:
                    result[col] = np.full_like(heights_sorted, np.nan)

        df = pd.DataFrame(result)
        out_path = output_dir / f"{prefix}_scaling_comparison_profiles.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved comparison profiles to {out_path.name}")

    # ------------------------------------------------------------------
    # Load method (postprocess mode)
    # ------------------------------------------------------------------

    def load_comparison_data(self, source_dir: Path) -> bool:
        """Load comparison profiles from CSV for postprocess plotting.

        Returns True if data was loaded successfully.
        """
        profiles_csv = list(source_dir.glob("*_scaling_comparison_profiles.csv"))
        if not profiles_csv:
            print(f"No comparison profile CSVs found in {source_dir}")
            return False

        csv_path = profiles_csv[0]
        df = pd.read_csv(csv_path)
        heights = df['height_m'].values

        for dtype in self.density_types:
            data = ScalingComparisonData(density_type=dtype)
            layer_thickness = np.median(np.diff(heights)) if len(heights) > 1 else 0.25

            go_col = f"global_only_{dtype}"
            if go_col in df.columns and not df[go_col].isna().all():
                data.global_only_profile = VerticalProfile(heights, df[go_col].values, layer_thickness)

            cal_col = f"calibrated_{dtype}"
            if cal_col in df.columns and not df[cal_col].isna().all():
                data.calibrated_profile = VerticalProfile(heights, df[cal_col].values, layer_thickness)

            ref_col = f"reference_{dtype}"
            if ref_col in df.columns and not df[ref_col].isna().all():
                data.reference_profile = VerticalProfile(heights, df[ref_col].values, layer_thickness)

            if data.global_only_profile is not None or data.calibrated_profile is not None:
                self._data[dtype] = data

        print(f"Loaded comparison data from {csv_path.name}")
        return bool(self._data)

    # ------------------------------------------------------------------
    # Plot methods
    # ------------------------------------------------------------------

    def generate_plots(self, output_dir: Path, prefix: str) -> None:
        """Generate comparison plots (dispatches to grouped or individual)."""
        if not self._data:
            print("No comparison data available for plotting")
            return

        if self.plot_layout == 'individual':
            self._create_individual_plots(output_dir, prefix)
        else:
            self._create_grouped_plot(output_dir, prefix)

    def _create_grouped_plot(self, output_dir: Path, prefix: str) -> None:
        """Create a single figure with one subplot per density type."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        active = [dt for dt in self.density_types if dt in self._data]
        if not active:
            return

        n = len(active)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 8), squeeze=False)

        for idx, dtype in enumerate(active):
            self._plot_single_comparison(axes[0, idx], self._data[dtype])

        fig.suptitle('Scaling Comparison: Global-Only vs Vertically Calibrated', fontsize=14, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        out_path = output_dir / f"{prefix}_scaling_comparison_grouped.png"
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved grouped comparison plot to {out_path.name}")

    def _create_individual_plots(self, output_dir: Path, prefix: str) -> None:
        """Create one figure per density type."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        for dtype in self.density_types:
            if dtype not in self._data:
                continue

            fig, ax = plt.subplots(1, 1, figsize=(6, 8))
            self._plot_single_comparison(ax, self._data[dtype])
            fig.suptitle(f'Scaling Comparison: {dtype.upper()}', fontsize=14, y=0.98)
            plt.tight_layout(rect=[0, 0, 1, 0.95])

            out_path = output_dir / f"{prefix}_scaling_comparison_{dtype}.png"
            plt.savefig(out_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved {dtype.upper()} comparison plot to {out_path.name}")

    def _plot_single_comparison(self, ax, data: ScalingComparisonData) -> None:
        """Plot global-only vs calibrated profiles on a single axis."""
        stats_lines: List[str] = []
        dtype = data.density_type

        # Map density type to area index label
        ai_labels = {'lad': 'LAI', 'wad': 'WAI', 'pad': 'PAI'}
        ai_label = ai_labels.get(dtype, 'AI')

        if data.global_only_profile is not None:
            prof = data.global_only_profile
            layer_centers = prof.heights + prof.layer_thickness / 2
            ax.plot(prof.density_values, layer_centers,
                    color='blue', linewidth=2, label='Global only')

        if data.calibrated_profile is not None:
            prof = data.calibrated_profile
            layer_centers = prof.heights + prof.layer_thickness / 2
            ax.plot(prof.density_values, layer_centers,
                    color='red', linewidth=2, label='Vertically calibrated')

        if data.reference_profile is not None:
            prof = data.reference_profile
            layer_centers = prof.heights + prof.layer_thickness / 2
            ax.plot(prof.density_values, layer_centers,
                    color='gray', linewidth=1.5, linestyle='--', label='Reference model')

        # Show the target area index (same for global-only and calibrated by design)
        if dtype in self._target_indices:
            stats_lines.append(f"Target {ai_label}: {self._target_indices[dtype]:.4f}")

        ax.set_xlabel(f'{dtype.upper()} (m\u00b2/m\u00b3)')
        ax.set_ylabel('Height (m)')
        ax.set_title(f'{dtype.upper()} Profile Comparison')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        if stats_lines:
            stats_text = '\n'.join(stats_lines)
            ax.text(0.95, 0.05, stats_text, transform=ax.transAxes,
                    fontsize=8, verticalalignment='bottom', horizontalalignment='right',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.7))
