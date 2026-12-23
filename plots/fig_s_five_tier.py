"""
Supplementary Figure: Spatial Comparison Methods (A1, A2, B, C, D, E).

Plan-view LAI maps showing which voxels / trees are included in each of
the spatial decomposition methods used for LAI comparison:

  A1  Original pre-clipped transect data (from transect_dir, used for Fig. 1)
  A2  Whole-plot data spatially clipped to the transect polygon
  B   Full crowns of trees whose stems fall inside the transect
  C   All trees with any crown overlap with the transect
  D   Full whole-plot (all 548 trees)
  E   Non-transect trees only (D minus B)
"""

from __future__ import annotations

from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath

import data_loader as dl
import plot_utils as pu


# -- Transect outline (same as fig5_spatial.py) --------------------------------
_TRANSECT_CORNERS = [
    (4.434, 21.585),
    (15.487, 28.844),
    (7.844, 40.482),
    (-3.209, 33.223),
]

_PANEL_LABELS = "abcdef"


# -- Helper: build transect polygon path -------------------------------------

def _transect_path() -> MplPath:
    """Return a matplotlib Path for the transect polygon."""
    return MplPath(_TRANSECT_CORNERS + [_TRANSECT_CORNERS[0]])


# -- Method filters -----------------------------------------------------------

def _filter_method_a(df: pd.DataFrame, path: MplPath) -> pd.DataFrame:
    """Method A2: voxels whose (x, y) falls inside the transect polygon."""
    xy = np.column_stack([df["x"].values, df["y"].values])
    mask = path.contains_points(xy)
    return df.loc[mask]


def _filter_method_b(df: pd.DataFrame, path: MplPath) -> pd.DataFrame:
    """Method B: full crowns of trees whose centroid is inside the transect."""
    centroids = df.groupby("tree_id").agg(
        x_mean=("x", "mean"), y_mean=("y", "mean"),
    )
    xy = np.column_stack([centroids["x_mean"].values, centroids["y_mean"].values])
    inside = path.contains_points(xy)
    tree_ids = centroids.index[inside]
    return df.loc[df["tree_id"].isin(tree_ids)]


def _filter_method_c(df: pd.DataFrame, path: MplPath) -> pd.DataFrame:
    """Method C: all trees with ANY voxel inside the transect."""
    xy = np.column_stack([df["x"].values, df["y"].values])
    inside = path.contains_points(xy)
    tree_ids = df.loc[inside, "tree_id"].unique()
    return df.loc[df["tree_id"].isin(tree_ids)]


def _filter_method_d(df: pd.DataFrame, _path: MplPath) -> pd.DataFrame:
    """Method D: entire whole-plot (no filter)."""
    return df


def _filter_method_e(df: pd.DataFrame, path: MplPath) -> pd.DataFrame:
    """Method E: non-transect trees (D minus B)."""
    centroids = df.groupby("tree_id").agg(
        x_mean=("x", "mean"), y_mean=("y", "mean"),
    )
    xy = np.column_stack([centroids["x_mean"].values, centroids["y_mean"].values])
    inside = path.contains_points(xy)
    outside_tree_ids = centroids.index[~inside]
    return df.loc[df["tree_id"].isin(outside_tree_ids)]


_METHOD_FILTERS = {
    "A": _filter_method_a,
    "B": _filter_method_b,
    "C": _filter_method_c,
    "D": _filter_method_d,
    "E": _filter_method_e,
}


# -- Main entry point ---------------------------------------------------------

def generate(cfg: Dict[str, Any]) -> None:
    """Generate the five-tier spatial comparison supplementary figure.

    Args:
        cfg: Full configuration dictionary.
    """
    fig_cfg = cfg.get("figure_s_five_tier", {})
    if not fig_cfg.get("enabled", True):
        print("Supplementary figure (five-tier) disabled -- skipping.")
        return

    print("\n-- Supplementary Figure: Five-Tier Spatial Comparison --")

    pu.setup_typography(cfg)

    # -- Configuration --------------------------------------------------------
    point_size: float = fig_cfg.get("point_size", 0.4)
    ao_strength: float = fig_cfg.get("ao_strength", 0.6)
    figsize_mm = fig_cfg.get("figsize_mm", [190, 80])

    # -- Load data ------------------------------------------------------------
    data_cfg = cfg["data"]
    whole_plot_dir = data_cfg["whole_plot_dir"]
    df = dl.load_combined_density(whole_plot_dir)
    print(f"  Whole-plot: {len(df)} voxel rows, "
          f"{df['tree_id'].nunique()} unique trees")

    # Load original transect data (pre-clipped, used for Fig. 1 calibration)
    transect_dir = data_cfg.get("transect_dir")
    df_tr = None
    if transect_dir:
        try:
            df_tr = dl.load_combined_density(transect_dir)
            print(f"  Transect (original): {len(df_tr)} voxel rows, "
                  f"{df_tr['tree_id'].nunique()} unique trees")
        except (FileNotFoundError, KeyError) as exc:
            print(f"  Transect data not found ({exc}), skipping Method A1")

    # Build per-tree metric lookup from whole-plot data
    tree_metric_cols = [
        "tree_id", "lai",
    ]
    available_cols = [c for c in tree_metric_cols if c in df.columns]
    metric_lookup = df.groupby("tree_id")[available_cols].first().set_index("tree_id")

    # Also build lookup from transect data for A1
    metric_lookup_tr = None
    if df_tr is not None:
        available_cols_tr = [c for c in tree_metric_cols if c in df_tr.columns]
        metric_lookup_tr = df_tr.groupby("tree_id")[available_cols_tr].first().set_index("tree_id")

    # Compute per-tree z range for ambient occlusion (whole-plot)
    tree_z_stats = df.groupby("tree_id")["z"].agg(["min", "max"])
    tree_z_stats.columns = ["z_min", "z_max"]

    # Also for transect data
    tree_z_stats_tr = None
    if df_tr is not None:
        tree_z_stats_tr = df_tr.groupby("tree_id")["z"].agg(["min", "max"])
        tree_z_stats_tr.columns = ["z_min", "z_max"]

    # Transect path
    t_path = _transect_path()

    # -- Compute integrated LAI helper ----------------------------------------
    voxel_size = 0.25
    voxel_vol = voxel_size ** 3
    cell_area = voxel_size ** 2

    def _integrated_lai(data: pd.DataFrame) -> float:
        lad_sub = data[data["density_type"] == "LAD"]
        if len(lad_sub) == 0:
            return 0.0
        total_density_vol = lad_sub["density_value"].sum() * voxel_vol
        unique_columns = lad_sub.groupby(["x", "y"]).ngroups
        ground_area = unique_columns * cell_area
        return total_density_vol / ground_area if ground_area > 0 else 0.0

    # -- Build method data for each panel ------------------------------------
    methods = ["A1", "A2", "B", "C", "D", "E"]
    method_labels = {
        "A1": "Method A1\n(original subplot)",
        "A2": "Method A2\n(whole-plot clipped)",
        "B": "Method B\n(full crowns)",
        "C": "Method C\n(overlap trees)",
        "D": "Method D\n(whole-plot)",
        "E": "Method E\n(non-subplot)",
    }
    method_dfs: Dict[str, pd.DataFrame] = {}
    method_lai: Dict[str, float] = {}
    # Which metric lookup and z_stats to use per method
    method_meta_lookup: Dict[str, pd.DataFrame] = {}
    method_z_stats: Dict[str, pd.DataFrame] = {}

    # Method A1: original transect data (no filtering needed)
    if df_tr is not None:
        method_dfs["A1"] = df_tr
        method_lai["A1"] = _integrated_lai(df_tr)
        method_meta_lookup["A1"] = metric_lookup_tr
        method_z_stats["A1"] = tree_z_stats_tr
    else:
        method_dfs["A1"] = pd.DataFrame()
        method_lai["A1"] = 0.0
        method_meta_lookup["A1"] = metric_lookup
        method_z_stats["A1"] = tree_z_stats

    # Derive A2 clipping boundary from the actual A1 data extent
    # so that A1 and A2 clip the exact same spatial footprint
    if df_tr is not None and len(df_tr) > 0:
        from scipy.spatial import ConvexHull
        tr_xy = np.column_stack([df_tr["x"].values, df_tr["y"].values])
        tr_hull = ConvexHull(tr_xy)
        tr_hull_pts = tr_xy[tr_hull.vertices].tolist()
        a2_path = MplPath(tr_hull_pts + [tr_hull_pts[0]])
    else:
        a2_path = t_path  # fallback to transect polygon

    # A1 tree IDs — used for Methods A2 and B
    a1_tree_ids = set(df_tr["tree_id"].unique()) if df_tr is not None else set()

    # Methods A2-E: filtered from whole-plot data
    for method in ["A2", "B", "C", "D", "E"]:
        if method == "A2":
            # Same tree IDs as A1, same spatial clip, but from whole-plot data.
            # This isolates the effect of different voxelisation/scan coverage.
            a2_by_tree = df[df["tree_id"].isin(a1_tree_ids)]
            xy = np.column_stack([a2_by_tree["x"].values, a2_by_tree["y"].values])
            mask = a2_path.contains_points(xy)
            mdf = a2_by_tree.loc[mask]
        elif method == "B":
            # Method B: transect tree IDs (from A1 data), full crowns from
            # whole-plot data. This matches the fig3_dashboard approach.
            mdf = df[df["tree_id"].isin(a1_tree_ids)]
        else:
            mdf = _METHOD_FILTERS[method](df, t_path)
        method_dfs[method] = mdf
        method_lai[method] = _integrated_lai(mdf)
        method_meta_lookup[method] = metric_lookup
        method_z_stats[method] = tree_z_stats

    for method in methods:
        mdf = method_dfs[method]
        n_trees = mdf["tree_id"].nunique() if len(mdf) > 0 else 0
        print(f"  {method}: {len(mdf)} voxels, "
              f"{n_trees} trees, integrated LAI = {method_lai[method]:.2f}")

    # -- Shared colour scale from full dataset --------------------------------
    if "lai" in metric_lookup.columns:
        all_lai = metric_lookup["lai"].dropna().values
        vmin = float(np.nanpercentile(all_lai, 1))
        vmax = float(np.nanpercentile(all_lai, 99))
    else:
        vmin, vmax = 0.0, 1.0
    if vmin == vmax:
        vmin -= 0.5
        vmax += 0.5
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")

    # -- Global axis limits from full dataset ---------------------------------
    x_pad = 2.0
    y_pad = 2.0
    x_min_global = df["x"].min() - x_pad
    x_max_global = df["x"].max() + x_pad
    y_min_global = df["y"].min() - y_pad
    y_max_global = df["y"].max() + y_pad

    # -- Create figure ---------------------------------------------------------
    fig_w = pu.mm_to_inches(figsize_mm[0])
    fig_h = pu.mm_to_inches(figsize_mm[1])
    fig, axes = plt.subplots(1, 6, figsize=(fig_w, fig_h))

    for idx, method in enumerate(methods):
        ax = axes[idx]
        mdf = method_dfs[method]
        m_lookup = method_meta_lookup[method]
        m_z_stats = method_z_stats[method]

        if len(mdf) == 0:
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(method_labels.get(method, method), fontsize=7, pad=4)
            pu.add_panel_label(ax, _PANEL_LABELS[idx], cfg)
            continue

        vx = mdf["x"].values
        vy = mdf["y"].values
        vz = mdf["z"].values
        v_tree_id = mdf["tree_id"].values

        # Map LAI to each voxel via tree_id (using method-specific lookup)
        if "lai" in m_lookup.columns:
            metric_vals = m_lookup.reindex(v_tree_id)["lai"].values
        else:
            metric_vals = np.full(len(v_tree_id), np.nan)

        # AO computation per voxel (using method-specific z stats)
        z_min_per_voxel = m_z_stats.reindex(v_tree_id)["z_min"].values
        z_max_per_voxel = m_z_stats.reindex(v_tree_id)["z_max"].values
        z_range = z_max_per_voxel - z_min_per_voxel
        z_range[z_range < 1e-6] = 1.0
        z_norm = (vz - z_min_per_voxel) / z_range
        z_norm = np.clip(z_norm, 0.0, 1.0)
        ao_factor = (1.0 - ao_strength) + ao_strength * z_norm

        # Mask invalid values
        valid = np.isfinite(metric_vals)
        x_plot = vx[valid]
        y_plot = vy[valid]
        m_plot = metric_vals[valid]
        ao_plot = ao_factor[valid]
        z_valid = vz[valid]

        # Build RGBA with AO
        rgba = cmap(norm(m_plot))
        rgba[:, :3] *= ao_plot[:, np.newaxis]
        rgba[:, :3] = np.clip(rgba[:, :3], 0.0, 1.0)

        # Sort by z ascending so higher (brighter) points draw on top
        z_order = np.argsort(z_valid)
        x_plot = x_plot[z_order]
        y_plot = y_plot[z_order]
        rgba = rgba[z_order]

        ax.scatter(
            x_plot, y_plot,
            c=rgba,
            s=point_size,
            marker="s",
            linewidths=0,
            rasterized=True,
        )

        # -- Transect outline (dashed polygon) --------------------------------
        transect_poly = MplPolygon(
            _TRANSECT_CORNERS, closed=True,
            linewidth=0.6, edgecolor="black", facecolor="none",
            linestyle=(0, (5, 3)), zorder=10,
        )
        ax.add_patch(transect_poly)

        # -- Panel title with LAI value ----------------------------------------
        n_trees = mdf["tree_id"].nunique()
        lai_str = f"{method_lai[method]:.2f}"
        ax.set_title(
            f"{method_labels.get(method, method)}\nn={n_trees}, LAI={lai_str}",
            fontsize=7, pad=4,
        )

        # -- Axis styling (clean plan view) -----------------------------------
        ax.set_aspect("equal")
        ax.set_xlim(x_min_global, x_max_global)
        ax.set_ylim(y_min_global, y_max_global)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        pu.add_panel_label(ax, _PANEL_LABELS[idx], cfg, x=-0.05, y=1.18)

    # -- Shared colourbar (compact, below the plots) ---------------------------
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig.subplots_adjust(wspace=0.05, top=0.72, bottom=0.05, right=0.92)

    # -- Figure title ----------------------------------------------------------
    fig.suptitle(
        "Spatial Comparison of LAI Integration Methods",
        fontsize=8, fontweight="bold", y=0.82,
    )

    # Vertical colourbar on right side, matched to plot height
    cbar_ax = fig.add_axes([0.935, 0.15, 0.012, 0.48])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="vertical")
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label(r"LAI (m$^{2}$ m$^{-2}$)", fontsize=7)

    filename = fig_cfg.get("filename", "fig_s_five_tier_comparison")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Supplementary figure (five-tier) complete.")
