"""
Figure 2: Vertical Calibration Panel (3 x 3 grid).

Row 1 -- Height-specific scaling factors for LAD, WAD, PAD
         (scatter + connecting line plot).
Row 2 -- Vertical density profile comparison: global-only vs calibrated
         vs VoxLAD reference, overlaying transect and whole-plot datasets.
Row 3 -- All-models vertical density profile comparison:
         VoxPy TLS, VoxLAD TLS, AmapVox TLS, AmapVox ALS.

Uses pre-computed plot-level profiles from VoxPy's ScalingComparisonEngine
for accurate vertical profiles (not reconstructed from per-tree voxel data).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import data_loader as dl
import plot_utils as pu


# ── AmapVox / VoxLAD profile loaders for Row 3 ──────────────────────


def _load_amapvox_profile(
    filepath: str | Path,
    density_col: str,
    layer_thickness: float = 0.25,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load an AmapVox CSV voxel file and build a vertical density profile.

    Steps:
      1. Load CSV (columns: x, y, z, <density_col>)
      2. Filter density > 0
      3. Round z to nearest layer_thickness
      4. Compute mean density per z layer
      5. Normalize height so z_min = 0

    Returns:
        (heights, densities) arrays, or None on failure.
    """
    fp = Path(filepath)
    if not fp.exists():
        print(f"  Warning: AmapVox file not found: {fp}")
        return None

    try:
        df = pd.read_csv(fp)
    except Exception as exc:
        print(f"  Error loading AmapVox file {fp}: {exc}")
        return None

    # Identify the density column (pad or wad)
    if density_col not in df.columns:
        # Try lowercase/uppercase variants
        for c in df.columns:
            if c.lower() == density_col.lower():
                density_col = c
                break
        else:
            print(f"  Warning: column '{density_col}' not found in {fp}")
            return None

    # Filter density > 0
    df = df[df[density_col] > 0].copy()
    if len(df) == 0:
        return None

    # Round z to nearest layer
    df["z_layer"] = (df["z"] / layer_thickness).round() * layer_thickness

    # Mean density per z layer
    profile = df.groupby("z_layer")[density_col].mean()
    heights = profile.index.values
    densities = profile.values

    # Sort by height
    idx = np.argsort(heights)
    heights = heights[idx]
    densities = densities[idx]

    # Normalize so z_min = 0
    heights = heights - heights.min()

    return heights, densities


def _load_voxlad_profile(
    filepath: str | Path,
    voxel_size: float = 0.25,
    layer_thickness: float = 0.25,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load a VoxLAD file and build a vertical density profile.

    Uses the same approach as data_loader._load_voxlad_file():
    space-delimited, skiprows=1, uses best_scan density column,
    shifts z by half voxel size to get voxel centres.

    Returns:
        (heights, densities) arrays, or None on failure.
    """
    fp = Path(filepath)
    if not fp.exists():
        print(f"  Warning: VoxLAD file not found: {fp}")
        return None

    try:
        df = pd.read_csv(
            fp, sep=r"\s+", skiprows=1,
            names=["x", "y", "z",
                   "lad_1", "pct_1", "lad_2", "pct_2",
                   "lad_3", "pct_3", "best_scan"],
        )
        # Use best_scan to select the appropriate density value
        df["density"] = df.apply(
            lambda r: r[f"lad_{int(r.best_scan)}"], axis=1
        )
        # Shift from bottom-corner to voxel centre
        unique_z = np.sort(df["z"].unique())
        if len(unique_z) > 1:
            diffs = np.diff(unique_z)
            vs = np.min(diffs[diffs > 1e-6])
        else:
            vs = voxel_size
        half = vs / 2.0
        df["z"] = df["z"] + half

        # Filter density > 0
        df = df[df["density"] > 0].copy()
        if len(df) == 0:
            return None

        # Round z to nearest layer
        df["z_layer"] = (df["z"] / layer_thickness).round() * layer_thickness

        # Mean density per z layer
        profile = df.groupby("z_layer")["density"].mean()
        heights = profile.index.values
        densities = profile.values

        # Sort by height
        idx = np.argsort(heights)
        heights = heights[idx]
        densities = densities[idx]

        # Normalize so z_min = 0
        heights = heights - heights.min()

        return heights, densities
    except Exception as exc:
        print(f"  Error loading VoxLAD file {fp}: {exc}")
        return None


def _build_voxpy_profile(
    profiles_df: Optional[pd.DataFrame],
    dtype_lower: str,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract a calibrated VoxPy TLS profile from pre-computed profiles.

    Returns:
        (heights, densities) arrays, or None if unavailable.
    """
    if profiles_df is None:
        return None

    cal_col = f"calibrated_{dtype_lower}"
    if cal_col not in profiles_df.columns:
        return None

    h = profiles_df["height_m"].values.copy()
    d = profiles_df[cal_col].values.copy()

    mask = d > 0
    if not mask.any():
        return None

    h = h[mask]
    d = d[mask]

    # Normalize so z_min = 0
    h = h - h.min()

    return h, d


def generate(cfg: Dict[str, Any]) -> None:
    """Generate Figure 2 (Vertical Calibration) and save in all configured formats.

    Args:
        cfg: Full configuration dictionary.
    """
    fig2_cfg = cfg.get("figure2", {})
    if not fig2_cfg.get("enabled", True):
        print("Figure 2 disabled in config -- skipping.")
        return

    print("\n-- Figure 2: Vertical Calibration Panel --")

    palette = pu.get_palette(cfg)
    pu.setup_typography(cfg)
    density_types = fig2_cfg.get("density_types", ["LAD", "WAD", "PAD"])

    # -- Load data -----------------------------------------------------
    data_cfg = cfg["data"]
    sf_dir = data_cfg["scaling_factors_dir"]

    scaling_factors = dl.load_scaling_factors(sf_dir)

    # Load pre-computed plot-level profiles (authoritative)
    transect_profiles = dl.load_scaling_comparison_profiles(
        data_cfg["transect_dir"]
    )
    whole_profiles = dl.load_scaling_comparison_profiles(
        data_cfg["whole_plot_dir"]
    )

    if transect_profiles is not None:
        print(f"  Transect profiles: {len(transect_profiles)} height layers")
    else:
        print("  Warning: no pre-computed transect profiles found")

    if whole_profiles is not None:
        print(f"  Whole-plot profiles: {len(whole_profiles)} height layers")
    else:
        print("  Warning: no pre-computed whole-plot profiles found")

    # -- Load Row 3 model data -----------------------------------------
    cal_config_path = data_cfg["calibration_config"]
    import yaml as _yaml
    with open(cal_config_path) as _fh:
        cal_config = _yaml.safe_load(_fh)

    voxel_size = cal_config.get("general", {}).get("voxel_size", 0.25)
    layer_thickness = cal_config.get("general", {}).get("layer_thickness", 0.25)

    # VoxLAD file paths from calibration config
    cal_models = (cal_config.get("vertical_calibration", {})
                  .get("calibration_models", {}))
    voxlad_paths: Dict[str, str] = {}
    for model_name, model_cfg in cal_models.items():
        if model_cfg.get("model_type") == "voxlad":
            for dtype_key, fpath in model_cfg.get("file_paths", {}).items():
                voxlad_paths[dtype_key.lower()] = fpath

    # AmapVox file paths (hardcoded to known locations)
    amapvox_base = Path(cal_config_path).parent / "calibration_models" / "amapvox"
    amapvox_tls_files = {
        "pad": amapvox_base / "amapvox_tls_merged_pad_unfiltered_transect.csv",
        "wad": amapvox_base / "amapvox_tls_merged_wad_unfiltered_transect.csv",
    }
    amapvox_als_files = {
        "pad": amapvox_base / "amapvox_pad_uls_transect.csv",
        "wad": amapvox_base / "amapvox_uls_britz_oak_leaf_off_000.csv",
    }

    # Pre-load all Row 3 profiles
    # Structure: model_profiles[model_name][dtype_lower] = (heights, densities)
    model_profiles: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {
        "VoxPy TLS": {},
        "VoxLAD TLS": {},
        "AmapVox TLS": {},
        "AmapVox ALS": {},
    }

    for dtype in density_types:
        dtype_lower = dtype.lower()

        # VoxPy TLS: from transect pre-computed profiles
        result = _build_voxpy_profile(transect_profiles, dtype_lower)
        if result is not None:
            model_profiles["VoxPy TLS"][dtype_lower] = result

        # VoxLAD TLS
        if dtype_lower in voxlad_paths:
            result = _load_voxlad_profile(
                voxlad_paths[dtype_lower], voxel_size, layer_thickness
            )
            if result is not None:
                model_profiles["VoxLAD TLS"][dtype_lower] = result

        # AmapVox TLS (only PAD and WAD)
        if dtype_lower in amapvox_tls_files:
            result = _load_amapvox_profile(
                amapvox_tls_files[dtype_lower], dtype_lower, layer_thickness
            )
            if result is not None:
                model_profiles["AmapVox TLS"][dtype_lower] = result

        # AmapVox ALS (only PAD and WAD)
        if dtype_lower in amapvox_als_files:
            # ALS WAD file has column 'wad', ALS PAD file has column 'pad'
            result = _load_amapvox_profile(
                amapvox_als_files[dtype_lower], dtype_lower, layer_thickness
            )
            if result is not None:
                model_profiles["AmapVox ALS"][dtype_lower] = result

    for model_name, profiles in model_profiles.items():
        dtypes_loaded = list(profiles.keys())
        if dtypes_loaded:
            print(f"  {model_name}: loaded {', '.join(d.upper() for d in dtypes_loaded)}")
        else:
            print(f"  {model_name}: no profiles loaded")

    # -- Compute global height shift for z-normalization ----------------
    # All height data is shifted so z=0 corresponds to the minimum height
    # across ALL datasets (scaling factors + density profiles).
    all_heights: List[np.ndarray] = []
    for dtype in density_types:
        dtype_lower = dtype.lower()
        if dtype_lower in scaling_factors:
            sf_h, _sf_v = scaling_factors[dtype_lower]
            all_heights.append(sf_h)
    if transect_profiles is not None:
        all_heights.append(transect_profiles["height_m"].values)
    if whole_profiles is not None:
        all_heights.append(whole_profiles["height_m"].values)

    if all_heights:
        global_h_min = float(np.min(np.concatenate(all_heights)))
    else:
        global_h_min = 0.0

    print(f"  Height normalization shift: {global_h_min:.2f} m "
          f"(subtracted so z=0 is ground)")

    # -- Create figure -------------------------------------------------
    figsize_mm = fig2_cfg.get("figsize_mm", [190, 210])
    fig, axes = pu.create_figure(figsize_mm, nrows=3, ncols=3)

    cmap_name = cfg.get("scaling_factor_cmap", "RdYlBu_r")
    sf_vmin = cfg.get("scaling_factor_vmin", 0.5)
    sf_vmax = cfg.get("scaling_factor_vmax", 3.0)
    norm = TwoSlopeNorm(vmin=sf_vmin, vcenter=1.0, vmax=sf_vmax)

    panel_labels = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]

    # We'll collect the last scatter mappable to build a shared colourbar
    last_scatter = None

    # Row 3 styling definitions
    row3_styles = {
        "VoxPy TLS": {
            "color": "#D65F5F",    # red
            "linestyle": "-",      # solid
            "linewidth": 1.6,
        },
        "VoxLAD TLS": {
            "color": "#6ACC65",    # green
            "linestyle": "-.",     # dash-dot
            "linewidth": 1.4,
        },
        "AmapVox TLS": {
            "color": "#4878CF",    # blue
            "linestyle": "--",     # dashed
            "linewidth": 1.2,
        },
        "AmapVox ALS": {
            "color": "#B47CC7",    # purple
            "linestyle": ":",      # dotted
            "linewidth": 1.2,
        },
    }

    for col, dtype in enumerate(density_types):
        dtype_lower = dtype.lower()

        # -- Row 1: Scaling factors (scatter + connecting line) ---------
        ax_sf = axes[0, col]

        if dtype_lower in scaling_factors:
            sf_h, sf_v = scaling_factors[dtype_lower]

            # Normalize height so z=0 is ground level
            sf_h_norm = sf_h - global_h_min

            # Connecting line behind scatter points
            ax_sf.plot(
                sf_v, sf_h_norm,
                color="0.6", linewidth=0.8, zorder=2,
            )

            # Colour-coded scatter (smaller points: s=18)
            sc = ax_sf.scatter(
                sf_v, sf_h_norm,
                c=sf_v, cmap=cmap_name, norm=norm,
                s=18, edgecolors="0.3", linewidths=0.4, zorder=3,
            )
            last_scatter = sc

            # Add colourbar for this panel
            cbar = fig.colorbar(
                sc, ax=ax_sf, fraction=0.046, pad=0.04, aspect=20,
            )
            cbar.ax.tick_params(labelsize=7)
            cbar.set_label("Scaling Factor", fontsize=7)

            # No-scaling reference line
            ax_sf.axvline(x=1.0, color="0.5", linestyle="--",
                          linewidth=0.6, zorder=1)

            # Statistics annotation (positioned to avoid data)
            stats_text = (
                f"Range: {sf_v.min():.2f} – {sf_v.max():.2f}\n"
                f"Mean: {sf_v.mean():.2f}\n"
                f"Median: {np.median(sf_v):.2f}"
            )
            ax_sf.text(
                0.97, 0.03, stats_text,
                transform=ax_sf.transAxes, fontsize=7,
                va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="0.7", alpha=0.85),
            )
        else:
            ax_sf.text(0.5, 0.5, f"No {dtype} data",
                       transform=ax_sf.transAxes, ha="center", va="center")

        ax_sf.set_xlabel("Scaling Factor")
        if col == 0:
            ax_sf.set_ylabel("Height (m)")
        ax_sf.set_title(dtype)
        pu.add_panel_label(ax_sf, panel_labels[col], cfg)

        # -- Row 2: Density profile comparison -------------------------
        ax_dp = axes[1, col]

        for dataset_name, profiles_df, linestyle, alpha in [
            ("Subplot", transect_profiles, "-", 1.0),
            ("Whole-plot", whole_profiles, "--", 0.85),
        ]:
            if profiles_df is None:
                continue

            # Normalize height so z=0 is ground level
            h = profiles_df["height_m"].values - global_h_min
            go_col = f"global_only_{dtype_lower}"
            cal_col = f"calibrated_{dtype_lower}"
            ref_col = f"reference_{dtype_lower}"

            # Determine linewidths based on dataset:
            #   Transect (solid):    calibrated lw=1.8, global lw=1.2
            #   Whole-plot (dashed): calibrated lw=1.8, global lw=1.2
            if dataset_name == "Subplot":
                cal_lw = 1.8
                go_lw = 1.2
                go_alpha = alpha * 0.75
            else:
                cal_lw = 1.8
                go_lw = 1.2
                go_alpha = alpha * 0.75

            # Calibrated profile (top layer: zorder=5)
            # Ensures solid-red transect line stays visually continuous where it
            # crosses the VoxLAD reference line, preventing it from appearing dashed.
            if cal_col in profiles_df.columns:
                cal_d = profiles_df[cal_col].values
                mask = cal_d > 0
                if mask.any():
                    ax_dp.plot(
                        cal_d[mask], h[mask],
                        color=palette["vertical_calibration"],
                        linestyle=linestyle, linewidth=cal_lw,
                        alpha=alpha,
                        zorder=5,
                        label=f"{dataset_name} calibrated",
                    )

            # Global-only profile (bottom layer: zorder=3)
            if go_col in profiles_df.columns:
                go_d = profiles_df[go_col].values
                mask = go_d > 0
                if mask.any():
                    ax_dp.plot(
                        go_d[mask], h[mask],
                        color=palette["global_scaling"],
                        linestyle=linestyle, linewidth=go_lw,
                        alpha=go_alpha,
                        zorder=3,
                        label=f"{dataset_name} global",
                    )

            # Reference model (middle layer: zorder=4; only from transect -- avoid duplication)
            if dataset_name == "Subplot" and ref_col in profiles_df.columns:
                ref_d = profiles_df[ref_col].values
                mask = ref_d > 0
                if mask.any():
                    ax_dp.plot(
                        ref_d[mask], h[mask],
                        color=palette["reference_model"],
                        linestyle="-.", linewidth=1.6,
                        zorder=4,
                        label="VoxLAD reference",
                    )

        ax_dp.set_xlabel(f"{dtype} (m\u00b2/m\u00b3)")
        if col == 0:
            ax_dp.set_ylabel("Height (m)")
        ax_dp.legend(loc="upper right", fontsize=7, handlelength=1.8)
        pu.add_panel_label(ax_dp, panel_labels[col + 3], cfg)

        # -- Row 3: All-models vertical profile comparison -------------
        ax_am = axes[2, col]

        has_data = False
        for model_name in ["VoxPy TLS", "VoxLAD TLS",
                           "AmapVox TLS", "AmapVox ALS"]:
            if dtype_lower not in model_profiles[model_name]:
                continue

            h, d = model_profiles[model_name][dtype_lower]
            style = row3_styles[model_name]

            ax_am.plot(
                d, h,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                label=model_name,
            )
            has_data = True

        if not has_data:
            ax_am.text(0.5, 0.5, f"No {dtype} data",
                       transform=ax_am.transAxes, ha="center", va="center")

        ax_am.set_xlabel(f"{dtype} (m\u00b2/m\u00b3)")
        if col == 0:
            ax_am.set_ylabel("Height (m)")
        ax_am.legend(loc="upper right", fontsize=7, handlelength=1.8)
        pu.add_panel_label(ax_am, panel_labels[col + 6], cfg)

    # Share a common y-axis range across the all-models row (g, h, i) so
    # WAD (leaf-off, lower canopy ceiling) is plotted on the same vertical
    # scale as LAD/PAD (leaf-on, full canopy).
    row3_ylims = [
        axes[2, c].get_ylim() for c in range(len(density_types))
        if axes[2, c].has_data()
    ]
    if row3_ylims:
        y_min = min(yl[0] for yl in row3_ylims)
        y_max = max(yl[1] for yl in row3_ylims)
        for c in range(len(density_types)):
            axes[2, c].set_ylim(y_min, y_max)

    fig.suptitle(
        "Vertical Calibration: Scaling Factors & Density Profile Comparison",
        fontsize=9, y=1.02,
    )
    fig.tight_layout(h_pad=1.5, w_pad=1.0)

    filename = fig2_cfg.get("filename", "fig2_vertical_calibration")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Figure 2 complete.")
