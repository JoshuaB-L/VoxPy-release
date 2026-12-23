"""
Extended Data Figure 1: SSIM Vertical Profile -- VoxLAD TLS vs VoxPy TLS (LAD).

Standalone figure showing SSIM decomposition by canopy height.
Extracted from Fig. 1 panel (d) to be an Extended Data figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import numpy as np

import plot_utils as pu

# Re-use SSIM computation functions from fig1_crown_layers
from fig1_crown_layers import (
    _build_3d_grid,
    _compute_ssim_profile,
    _load_voxlad_file,
    _load_voxpy_density,
    VOXEL_SIZE,
)


def _fp(size: float) -> Dict[str, Any]:
    """Return font kwargs dict with the given size."""
    return {"fontsize": size}


# ── Main Generate Function ───────────────────────────────────────────

def generate(cfg: Dict[str, Any]) -> None:
    """Generate Extended Data Figure 1: SSIM Vertical Profile and save."""
    ed1_cfg = cfg.get("figure_ed1_ssim", cfg.get("figure_ed1", {}))
    if not ed1_cfg.get("enabled", True):
        print("Extended Data Figure 1 SSIM disabled in config -- skipping.")
        return

    print("\n-- Extended Data Figure 1: SSIM Vertical Profile --")

    pu.setup_typography(cfg)

    # ── Data paths ────────────────────────────────────────────────────
    base_dir = Path(__file__).parent.parent
    cal_dir = base_dir / "input" / "calibration_models"
    voxpy_path = (
        base_dir / "output" / "britz_oak_transect_v004_shared_grid"
        / "all_trees_combined_density.csv"
    )

    data_cfg = cfg.get("data", {})
    if "calibration_models_dir" in data_cfg:
        cal_dir = Path(data_cfg["calibration_models_dir"])
    if "transect_dir" in data_cfg:
        voxpy_path = (
            Path(data_cfg["transect_dir"]) / "all_trees_combined_density.csv"
        )

    # ── Load LAD datasets ─────────────────────────────────────────────
    print("  Loading data...")

    voxlad_tls_lad = _load_voxlad_file(
        cal_dir / "voxlad"
        / "voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_lad_transect.txt",
    )
    voxpy_tls_lad = _load_voxpy_density(voxpy_path, "LAD")

    # Filter out zero, negative, and NaN densities
    for df in [voxlad_tls_lad, voxpy_tls_lad]:
        bad = df["density"].isna() | (df["density"] <= 0)
        df.drop(df[bad].index, inplace=True)

    print(f"    VoxLAD TLS LAD:  {len(voxlad_tls_lad)} voxels")
    print(f"    VoxPy TLS LAD:   {len(voxpy_tls_lad)} voxels")

    # ── SSIM computation ──────────────────────────────────────────────
    print("  Computing SSIM (VoxLAD vs VoxPy LAD)...")

    # Use original coordinates for SSIM so spatial correspondence is preserved
    all_x = np.concatenate([voxlad_tls_lad["x"].values,
                            voxpy_tls_lad["x"].values])
    all_y = np.concatenate([voxlad_tls_lad["y"].values,
                            voxpy_tls_lad["y"].values])
    all_z = np.concatenate([voxlad_tls_lad["z"].values,
                            voxpy_tls_lad["z"].values])

    x_grid = np.sort(np.unique(
        np.round(all_x / VOXEL_SIZE) * VOXEL_SIZE
    ))
    y_grid = np.sort(np.unique(
        np.round(all_y / VOXEL_SIZE) * VOXEL_SIZE
    ))
    z_grid = np.sort(np.unique(
        np.round(all_z / VOXEL_SIZE) * VOXEL_SIZE
    ))

    grid_voxlad = _build_3d_grid(voxlad_tls_lad, x_grid, y_grid, z_grid)
    grid_voxpy = _build_3d_grid(voxpy_tls_lad, x_grid, y_grid, z_grid)

    print(f"    3D grid: {grid_voxlad.shape}")
    print(f"    VoxLAD nonzero: {(grid_voxlad > 0).sum()}")
    print(f"    VoxPy nonzero:  {(grid_voxpy > 0).sum()}")

    # Normalize z for display (z_min = 0)
    z_min_global = z_grid.min()
    z_display = z_grid - z_min_global

    (z_ssim, ssim_per_slice, ssim_3d, mean_ssim,
     lum_per_slice, con_per_slice, str_per_slice) = _compute_ssim_profile(
        grid_voxlad, grid_voxpy, z_display
    )

    print(f"    3D SSIM: {ssim_3d:.4f}")
    print(f"    Mean per-slice SSIM: {mean_ssim:.4f}")
    print(f"    SSIM slices computed: {len(z_ssim)}")

    # ── Create figure ─────────────────────────────────────────────────
    print("  Building figure...")

    figsize_mm = ed1_cfg.get("figsize_mm", [90, 130])
    fig_w = pu.mm_to_inches(figsize_mm[0])
    fig_h = pu.mm_to_inches(figsize_mm[1])
    fig, ax_ssim = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    z_max_display = z_display.max() if len(z_display) > 0 else 10.0

    # Subtle canopy-depth gradient background
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    green_cmap = mcolors.LinearSegmentedColormap.from_list(
        "green_gradient",
        [(0.95, 0.98, 0.95, 1.0), (0.75, 0.90, 0.75, 1.0)],
    )
    ax_ssim.imshow(
        gradient,
        extent=[0, 1, 0, z_max_display],
        origin="lower",
        aspect="auto",
        cmap=green_cmap,
        alpha=0.4,
    )

    if len(z_ssim) > 0:
        # Component decomposition curves (behind main SSIM)
        ax_ssim.plot(
            lum_per_slice, z_ssim,
            color="#E67E22", linewidth=1.0, alpha=0.7,
            linestyle="--", label="Luminance (L)", zorder=3,
        )
        ax_ssim.plot(
            con_per_slice, z_ssim,
            color="#3498DB", linewidth=1.0, alpha=0.7,
            linestyle=":", label="Contrast (C)", zorder=3,
        )
        ax_ssim.plot(
            str_per_slice, z_ssim,
            color="#9B59B6", linewidth=1.0, alpha=0.7,
            linestyle="-.", label="Structure (S)", zorder=3,
        )

        # Main SSIM profile line (on top)
        ax_ssim.plot(
            ssim_per_slice, z_ssim,
            color="white", linewidth=2.5, zorder=4, alpha=0.8,
        )
        ax_ssim.plot(
            ssim_per_slice, z_ssim,
            color="#2ECC71", linewidth=1.5,
            label="SSIM (L\u00d7C\u00d7S)", zorder=5,
        )
        ax_ssim.scatter(
            ssim_per_slice, z_ssim,
            c=ssim_per_slice, cmap="RdYlGn",
            s=20, zorder=6, edgecolors="0.3", linewidths=0.4,
            vmin=0, vmax=1,
        )

    # Reference lines
    if not np.isnan(ssim_3d):
        ax_ssim.axvline(
            x=ssim_3d, color="#E74C3C", linestyle="--", linewidth=0.9,
            alpha=0.8, label=f"3D SSIM = {ssim_3d:.3f}", zorder=2,
        )
    if not np.isnan(mean_ssim):
        ax_ssim.axvline(
            x=mean_ssim, color="#F39C12", linestyle="-.", linewidth=0.9,
            alpha=0.8, label=f"Mean SSIM = {mean_ssim:.3f}", zorder=2,
        )

    ssim_text = f"3D SSIM = {ssim_3d:.3f}  |  Mean = {mean_ssim:.3f}"
    ax_ssim.set_title(
        f"SSIM Vertical Profile (normalised)\n"
        f"VoxLAD TLS vs VoxPy TLS (LAD)\n{ssim_text}",
        **_fp(8), pad=4,
    )

    ax_ssim.set_xlabel("SSIM / Component Value", **_fp(7))
    ax_ssim.set_ylabel("Height (m)", **_fp(7))
    ax_ssim.set_xlim(0, 1.05)
    ax_ssim.set_ylim(0, z_max_display)
    ax_ssim.legend(
        loc="lower left", fontsize=7, framealpha=0.85,
        ncol=1, handlelength=1.5,
    )
    ax_ssim.tick_params(labelsize=7)
    # Height ticks every 2m
    ax_ssim.yaxis.set_major_locator(mticker.MultipleLocator(2.0))

    # SSIM colour scale
    sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar_ssim = fig.colorbar(
        sm, ax=ax_ssim, fraction=0.046, pad=0.04, aspect=20,
    )
    cbar_ssim.set_label("SSIM", **_fp(7))
    cbar_ssim.ax.tick_params(labelsize=7)

    fig.tight_layout()

    # ── Save ──────────────────────────────────────────────────────────
    filename = ed1_cfg.get("filename", "ed_fig1_ssim_profile")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Extended Data Figure 1 SSIM complete.")


# ── Standalone execution ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    config_path = Path(__file__).parent / "config.yaml"
    cfg = pu.load_config(config_path)
    generate(cfg)
