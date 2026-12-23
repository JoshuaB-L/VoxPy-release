"""
Figure 5 (Extended Data Figure 2): Spatial Distribution of Per-Tree Metrics.

Multi-panel plan-view (x, y) heatmap of voxel positions, coloured by the
tree-level metric value for each voxel's tree_id.  An ambient-occlusion
effect darkens voxels at lower z values within each tree, creating depth
perception similar to a CloudCompare-style 3D point cloud viewed from above.

Each plan-view panel includes:
  - A dotted transect outline showing the calibration transect bounds
  - A diagonal section line (A-A') through the plot centre
  - A cross-section strip below showing vertical tree profiles for trees
    intersecting the section line

Default layout: 2 rows x 3 columns showing tree_height, lai, wai,
total_leaf_area, total_wood_area, and crown_base_height_rel.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

import data_loader as dl
import plot_utils as pu


# -- Metric display metadata -------------------------------------------------

_METRIC_META: Dict[str, Dict[str, str]] = {
    "tree_height":          {"label": "Tree Height",          "unit": "m",
                             "cmap": "viridis"},
    "lai":                  {"label": "LAI",                  "unit": "m\u00b2 m\u207b\u00b2",
                             "cmap": "viridis"},
    "wai":                  {"label": "WAI",                  "unit": "m\u00b2 m\u207b\u00b2",
                             "cmap": "viridis"},
    "pai":                  {"label": "PAI",                  "unit": "m\u00b2 m\u207b\u00b2",
                             "cmap": "viridis"},
    "total_leaf_area":      {"label": "Total Leaf Area",      "unit": "m\u00b2",
                             "cmap": "YlOrRd"},
    "total_wood_area":      {"label": "Total Wood Area",      "unit": "m\u00b2",
                             "cmap": "YlOrRd"},
    "crown_base_height_rel": {"label": "Crown Base Height",  "unit": "m (rel.)",
                              "cmap": "RdYlGn_r"},
    "crown_base_height_abs": {"label": "Crown Base Height",  "unit": "m",
                              "cmap": "RdYlGn_r"},
    "crown_diameter":       {"label": "Crown Diameter",       "unit": "m",
                             "cmap": "viridis"},
    "dbh":                  {"label": "DBH",                  "unit": "m",
                             "cmap": "viridis"},
}

_PANEL_LABELS = "abcdefghijklmnopqrstuvwxyz"

# -- Transect outline (oriented bounding rectangle from LAS point cloud) ------
# Corners derived from minimum bounding rectangle of
# britz_oak_plot_litter_traps_transect.las convex hull.
_TRANSECT_CORNERS = [
    (4.434, 21.585),
    (15.487, 28.844),
    (7.844, 40.482),
    (-3.209, 33.223),
]

# -- Section line configuration -----------------------------------------------
_SECTION_BUFFER_M = 1.0  # metres either side of section line to capture trees


# -- Helper: compute distance from point to line segment ----------------------

def _point_to_line_distance(
    px: np.ndarray, py: np.ndarray,
    x0: float, y0: float, x1: float, y1: float,
) -> np.ndarray:
    """Perpendicular distance from points (px, py) to line (x0,y0)-(x1,y1)."""
    dx = x1 - x0
    dy = y1 - y0
    length = np.sqrt(dx * dx + dy * dy)
    if length < 1e-9:
        return np.sqrt((px - x0) ** 2 + (py - y0) ** 2)
    # Signed distance using cross product, return absolute
    return np.abs(dy * px - dx * py + x1 * y0 - y1 * x0) / length


def _project_onto_line(
    px: np.ndarray, py: np.ndarray,
    x0: float, y0: float, x1: float, y1: float,
) -> np.ndarray:
    """Project points onto the line (x0,y0)-(x1,y1), return parameter t.

    t=0 corresponds to (x0,y0), t=1 to (x1,y1). Values can exceed [0,1]
    for points that project outside the segment.
    """
    dx = x1 - x0
    dy = y1 - y0
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-9:
        return np.zeros_like(px)
    return ((px - x0) * dx + (py - y0) * dy) / length_sq


# -- Main entry point --------------------------------------------------------

def generate(cfg: Dict[str, Any]) -> None:
    """Generate Figure 5 (spatial tree metrics) and save in all configured formats.

    Reads the whole-plot combined density CSV, maps each voxel to its
    tree-level metric value, and renders plan-view scatter panels with
    ambient occlusion shading, transect outline, section line, and
    vertical cross-sections.

    Args:
        cfg: Full configuration dictionary.
    """
    fig5_cfg = cfg.get("figure5", {})
    if not fig5_cfg.get("enabled", True):
        print("Figure 5 (spatial) disabled in config -- skipping.")
        return

    print("\n-- Figure 5: Spatial Tree Metrics --")

    pu.setup_typography(cfg)

    # -- Configuration --------------------------------------------------------
    metrics: List[str] = fig5_cfg.get(
        "metrics",
        ["tree_height", "lai", "wai",
         "total_leaf_area", "total_wood_area", "crown_base_height_rel"],
    )
    point_size: float = fig5_cfg.get("point_size", 0.4)
    ao_strength: float = fig5_cfg.get("ao_strength", 0.6)
    figsize_mm = fig5_cfg.get("figsize_mm", [190, 220])

    n_panels = len(metrics)
    ncols = min(n_panels, 3)
    nrows = int(np.ceil(n_panels / ncols))

    # -- Load data ------------------------------------------------------------
    data_cfg = cfg["data"]
    whole_plot_dir = data_cfg["whole_plot_dir"]
    df = dl.load_combined_density(whole_plot_dir)
    print(f"  Loaded {len(df)} voxel rows, "
          f"{df['tree_id'].nunique()} unique trees")

    # Build a per-tree metric lookup from the first occurrence of each
    # tree_id (metrics are replicated across all voxel rows for a tree).
    tree_metric_cols = [
        "tree_id", "tree_height", "lai", "wai", "pai",
        "total_leaf_area", "total_wood_area",
        "crown_base_height_rel", "crown_base_height_abs",
        "crown_diameter", "dbh",
    ]
    available_cols = [c for c in tree_metric_cols if c in df.columns]
    tree_metrics = df.groupby("tree_id")[available_cols].first().reset_index(
        drop=True
    )
    metric_lookup = tree_metrics.set_index("tree_id")

    # Compute per-tree z range for ambient occlusion
    tree_z_stats = df.groupby("tree_id")["z"].agg(["min", "max"])
    tree_z_stats.columns = ["z_min", "z_max"]

    # -- Prepare voxel coordinates --------------------------------------------
    vx = df["x"].values
    vy = df["y"].values
    vz = df["z"].values
    v_tree_id = df["tree_id"].values

    # Map each voxel to its tree's z range for AO computation
    z_min_per_voxel = tree_z_stats.loc[v_tree_id, "z_min"].values
    z_max_per_voxel = tree_z_stats.loc[v_tree_id, "z_max"].values

    # Normalised z position within tree (0 = bottom, 1 = top)
    z_range = z_max_per_voxel - z_min_per_voxel
    z_range[z_range < 1e-6] = 1.0  # avoid division by zero
    z_norm = (vz - z_min_per_voxel) / z_range
    z_norm = np.clip(z_norm, 0.0, 1.0)

    # AO factor: points near the base are darkened
    ao_factor = (1.0 - ao_strength) + ao_strength * z_norm

    # -- Section line geometry ------------------------------------------------
    # Diagonal line through the plot centre, running bottom-left to top-right
    x_min_plot, x_max_plot = vx.min(), vx.max()
    y_min_plot, y_max_plot = vy.min(), vy.max()
    cx = (x_min_plot + x_max_plot) / 2.0
    cy = (y_min_plot + y_max_plot) / 2.0

    # Section line endpoints: 45-degree diagonal through centre,
    # extending to the plot bounding box
    half_diag = max(x_max_plot - x_min_plot, y_max_plot - y_min_plot) / 2.0
    sec_x0 = cx - half_diag * 0.7
    sec_y0 = cy - half_diag * 0.7
    sec_x1 = cx + half_diag * 0.7
    sec_y1 = cy + half_diag * 0.7

    # Compute tree centroids and find trees intersecting the section line
    tree_centroids = df.groupby("tree_id").agg(
        x_mean=("x", "mean"), y_mean=("y", "mean"),
        x_min=("x", "min"), x_max=("x", "max"),
        z_min=("z", "min"), z_max=("z", "max"),
    )

    # Section tree selection from config
    section_buffer = fig5_cfg.get("section_buffer_m", _SECTION_BUFFER_M)
    touch_only = fig5_cfg.get("section_touch_only", False)

    if touch_only:
        # Select trees that have at least one voxel within buffer of section line
        voxel_dist = _point_to_line_distance(vx, vy, sec_x0, sec_y0, sec_x1, sec_y1)
        touching_mask = voxel_dist <= section_buffer
        section_tree_ids = list(np.unique(v_tree_id[touching_mask]))
    else:
        # Select trees whose centroid is within buffer of section line
        centroid_dist = _point_to_line_distance(
            tree_centroids["x_mean"].values, tree_centroids["y_mean"].values,
            sec_x0, sec_y0, sec_x1, sec_y1,
        )
        section_tree_ids = tree_centroids.index[centroid_dist <= section_buffer].tolist()

    # Project tree centroids onto the section line to get their position
    # along the cross-section axis
    tree_t = _project_onto_line(
        tree_centroids.loc[section_tree_ids, "x_mean"].values,
        tree_centroids.loc[section_tree_ids, "y_mean"].values,
        sec_x0, sec_y0, sec_x1, sec_y1,
    )

    # Section line length for converting t to metres
    sec_length = np.sqrt((sec_x1 - sec_x0) ** 2 + (sec_y1 - sec_y0) ** 2)

    # Select ALL voxels of trees whose centroid is within the section buffer,
    # then project each voxel onto the section line for x positioning.
    section_mask = np.isin(v_tree_id, section_tree_ids)
    sec_vx = vx[section_mask]
    sec_vy = vy[section_mask]
    sec_vz = vz[section_mask]
    sec_tree_id = v_tree_id[section_mask]
    sec_ao = ao_factor[section_mask]

    # Project each voxel onto the section line for x position
    sec_t = _project_onto_line(sec_vx, sec_vy, sec_x0, sec_y0, sec_x1, sec_y1)
    sec_d_along = sec_t * sec_length

    print(f"  Section line: {len(section_tree_ids)} trees intersect")

    # -- Create figure with gridspec ------------------------------------------
    # Layout: for each of nrows metric rows, we have a plan-view row
    # (height_ratio ~5) and a cross-section row (height_ratio ~1.5)
    fig_w = pu.mm_to_inches(figsize_mm[0])
    fig_h = pu.mm_to_inches(figsize_mm[1])
    fig = plt.figure(figsize=(fig_w, fig_h))

    # Outer GridSpec: nrows x ncols, one cell per metric. Tight hspace for a
    # compact layout; top-row cross-section x-tick labels are suppressed below
    # (since both rows share the same x-axis) so they do not collide with the
    # next row's panel titles.
    outer_gs = gridspec.GridSpec(
        nrows, ncols, figure=fig,
        hspace=0.15, wspace=0.30,
        top=0.93, bottom=0.04, left=0.04, right=0.96,
    )

    # Figure title (larger than default for readability at publication size)
    fig.suptitle(
        "Spatial Distribution of Per-Tree Metrics",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    for idx, metric in enumerate(metrics):
        row = idx // ncols
        col = idx % ncols

        # Inner GridSpec within each metric cell: plan-view on top, cross-section
        # directly below with near-zero spacing so they read as a single panel.
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer_gs[row, col],
            height_ratios=[5, 2], hspace=0.02,
        )
        ax_plan = fig.add_subplot(inner_gs[0])
        ax_xsec = fig.add_subplot(inner_gs[1])

        meta = _METRIC_META.get(metric, {"label": metric, "unit": "",
                                          "cmap": "viridis"})

        if metric not in metric_lookup.columns:
            ax_plan.text(
                0.5, 0.5, f"{meta['label']}\nnot available",
                transform=ax_plan.transAxes, ha="center", va="center",
                fontsize=7, color="0.5",
            )
            ax_plan.set_aspect("equal", adjustable="datalim")
            ax_plan.set_xticks([])
            ax_plan.set_yticks([])
            ax_xsec.set_visible(False)
            # Larger panel labels for readability at publication size
            ax_plan.text(
                -0.08, 1.05, _PANEL_LABELS[idx],
                transform=ax_plan.transAxes,
                fontsize=14, fontweight="bold",
                va="bottom", ha="right",
            )
            continue

        # Map metric value to each voxel via its tree_id
        metric_vals = metric_lookup.loc[v_tree_id, metric].values

        # Mask out NaN / Inf metric values
        valid = np.isfinite(metric_vals)
        x_plot = vx[valid]
        y_plot = vy[valid]
        m_plot = metric_vals[valid]
        ao_plot = ao_factor[valid]

        # Colour normalisation
        vmin = np.nanpercentile(m_plot, 1)
        vmax = np.nanpercentile(m_plot, 99)
        if vmin == vmax:
            vmin -= 0.5
            vmax += 0.5
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        # Get RGBA colours from the colormap, then modulate brightness
        # by the AO factor.
        cmap = plt.get_cmap(meta["cmap"])
        rgba = cmap(norm(m_plot))              # shape (N, 4)
        rgba[:, :3] *= ao_plot[:, np.newaxis]  # darken RGB channels
        rgba[:, :3] = np.clip(rgba[:, :3], 0.0, 1.0)

        # Sort by z ascending so that higher (brighter) points are drawn
        # on top, reinforcing the depth effect.
        z_order = np.argsort(vz[valid])
        x_plot = x_plot[z_order]
        y_plot = y_plot[z_order]
        rgba = rgba[z_order]

        ax_plan.scatter(
            x_plot, y_plot,
            c=rgba,
            s=point_size,
            marker="s",
            linewidths=0,
            rasterized=True,
        )

        # -- Transect outline (rotated polygon from LAS bounds) ----------------
        from matplotlib.patches import Polygon as MplPolygon
        transect_poly = MplPolygon(
            _TRANSECT_CORNERS, closed=True,
            linewidth=0.5, edgecolor="black", facecolor="none",
            linestyle=(0, (5, 3)), zorder=10,
        )
        ax_plan.add_patch(transect_poly)

        # -- Section line (solid with labels) ---------------------------------
        ax_plan.plot(
            [sec_x0, sec_x1], [sec_y0, sec_y1],
            color="red", linewidth=0.7, linestyle="-", zorder=11, alpha=0.8,
        )
        # A and B labels at endpoints
        ax_plan.text(
            sec_x0 - 1.5, sec_y0 - 1.5, "A",
            fontsize=9, fontweight="bold", color="red",
            ha="center", va="center", zorder=12,
        )
        ax_plan.text(
            sec_x1 + 1.5, sec_y1 + 1.5, "B",
            fontsize=9, fontweight="bold", color="red",
            ha="center", va="center", zorder=12,
        )

        # Colourbar (mapped to the un-AO'd metric values for legibility)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax_plan, fraction=0.046, pad=0.04,
                            aspect=20)
        cbar.ax.tick_params(labelsize=8)
        unit_str = f" ({meta['unit']})" if meta["unit"] else ""
        cbar.set_label(f"{meta['label']}{unit_str}", fontsize=9)

        # Panel title above plan view
        unit_str_title = f" ({meta['unit']})" if meta["unit"] else ""
        ax_plan.set_title(f"{meta['label']}{unit_str_title}", fontsize=10, pad=6, fontweight="bold")

        # Axis styling for plan view
        ax_plan.set_aspect("equal", adjustable="datalim")
        ax_plan.set_xticks([])
        ax_plan.set_yticks([])
        for spine in ax_plan.spines.values():
            spine.set_visible(False)

        # Larger panel labels for readability at publication size
        ax_plan.text(
            -0.08, 1.05, _PANEL_LABELS[idx],
            transform=ax_plan.transAxes,
            fontsize=14, fontweight="bold",
            va="bottom", ha="right",
        )

        # Legend on first panel only
        if idx == 0:
            from matplotlib.lines import Line2D
            legend_handles = [
                Line2D([0], [0], color="black", linewidth=0.5,
                       linestyle=(0, (5, 3)), label="Litter-trap subplot"),
                Line2D([0], [0], color="red", linewidth=0.7,
                       linestyle="-", alpha=0.8, label="Section line (A\u2013B)"),
            ]
            ax_plan.legend(handles=legend_handles, loc="upper left",
                           fontsize=8, framealpha=0.85, edgecolor="0.7")

        # -- Cross-section strip (voxel scatter, same approach as plan view) ---
        _draw_cross_section(
            ax_xsec, sec_d_along, sec_vz, sec_tree_id, sec_ao,
            metric_lookup, metric, meta, cmap, norm, sec_length,
            sec_x0, sec_y0, sec_x1, sec_y1, point_size,
            tree_outlines=fig5_cfg.get("section_tree_outlines", False),
            outline_colour=fig5_cfg.get("section_outline_colour", "0.4"),
            outline_width=fig5_cfg.get("section_outline_width", 0.25),
            fill_mode=fig5_cfg.get("section_fill_mode", "voxels"),
        )

        # On non-final rows, suppress cross-section x-tick labels and the A/B
        # endpoint labels -- they are identical to the bottom row and would
        # otherwise collide with the next row's panel titles at tight hspace.
        if row < nrows - 1:
            ax_xsec.tick_params(axis="x", labelbottom=False)
            # Remove the coloured A/B text tuples placed by _draw_cross_section
            for t in list(ax_xsec.texts):
                if t.get_text() in ("A", "B"):
                    t.remove()

    # Hide any unused axes slots
    for idx in range(n_panels, nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        fig.add_subplot(gs[row * 2, col]).set_visible(False)
        fig.add_subplot(gs[row * 2 + 1, col]).set_visible(False)

    filename = fig5_cfg.get("filename", "fig5_spatial_tree_metrics")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Figure 5 complete.")


# -- Cross-section rendering -------------------------------------------------

def _draw_cross_section(
    ax: matplotlib.axes.Axes,
    sec_d_along: np.ndarray,
    sec_vz: np.ndarray,
    sec_tree_id: np.ndarray,
    sec_ao: np.ndarray,
    metric_lookup: pd.DataFrame,
    metric: str,
    meta: Dict[str, str],
    cmap: matplotlib.colors.Colormap,
    norm: mcolors.Normalize,
    sec_length: float,
    sec_x0: float, sec_y0: float,
    sec_x1: float, sec_y1: float,
    point_size: float = 0.4,
    tree_outlines: bool = False,
    outline_colour: str = "0.4",
    outline_width: float = 0.25,
    fill_mode: str = "voxels",
) -> None:
    """Draw vertical cross-section as a voxel scatter (same as plan view).

    Each voxel belonging to a section tree is plotted at its projected
    distance along the section line (x) and height z (y), coloured by
    the tree-level metric with ambient occlusion depth shading.
    """
    if len(sec_d_along) == 0:
        ax.set_visible(False)
        return

    # Map metric value to each voxel via tree_id
    if metric in metric_lookup.columns:
        metric_vals = metric_lookup.reindex(sec_tree_id)[metric].values
    else:
        metric_vals = np.full(len(sec_tree_id), np.nan)

    valid = np.isfinite(metric_vals)
    d_plot = sec_d_along[valid]
    z_plot = sec_vz[valid]
    m_plot = metric_vals[valid]
    ao_plot = sec_ao[valid]

    # Colour with AO
    rgba = cmap(norm(m_plot))
    rgba[:, :3] *= ao_plot[:, np.newaxis]
    rgba[:, :3] = np.clip(rgba[:, :3], 0.0, 1.0)

    # Normalise z so minimum starts at 0
    z_offset = z_plot.min()
    z_plot = z_plot - z_offset

    # Sort by z so higher (brighter) voxels draw on top
    z_order = np.argsort(z_plot)
    d_plot = d_plot[z_order]
    z_plot = z_plot[z_order]
    rgba = rgba[z_order]

    # Axis limits
    ax.set_xlim(0, sec_length)
    z_pad = z_plot.max() * 0.08 if z_plot.max() > 0 else 1.0
    ax.set_ylim(-z_pad, z_plot.max() + z_pad)
    from scipy.spatial import ConvexHull
    tree_id_valid = sec_tree_id[valid][z_order]

    if fill_mode == "hull":
        # ── Hull mode: filled convex hull per tree, coloured by metric ──
        for tid in np.unique(tree_id_valid):
            tmask = tree_id_valid == tid
            td = d_plot[tmask]
            tz_t = z_plot[tmask]
            if len(td) < 3:
                continue
            pts = np.column_stack([td, tz_t])
            try:
                hull = ConvexHull(pts)
                hull_verts = np.append(hull.vertices, hull.vertices[0])
                # Get metric colour for this tree
                if metric in metric_lookup.columns and tid in metric_lookup.index:
                    mval = metric_lookup.loc[tid, metric]
                    fc = cmap(norm(mval)) if np.isfinite(mval) else (0.7, 0.7, 0.7, 1)
                else:
                    fc = (0.7, 0.7, 0.7, 1)
                ax.fill(pts[hull_verts, 0], pts[hull_verts, 1],
                        facecolor=fc, edgecolor=outline_colour,
                        linewidth=outline_width, alpha=0.85, zorder=5)
            except Exception:
                pass
    else:
        # ── Voxel mode: pcolormesh grid ──
        voxel_size = 0.25
        d_edges = np.arange(0, sec_length + voxel_size, voxel_size)
        z_min_grid = 0.0
        z_max_grid = np.ceil(z_plot.max() / voxel_size) * voxel_size
        z_edges = np.arange(z_min_grid, z_max_grid + voxel_size, voxel_size)

        nd, nz = len(d_edges) - 1, len(z_edges) - 1
        grid_rgba = np.full((nz, nd, 4), np.nan)

        d_idx = np.clip(np.searchsorted(d_edges, d_plot, side="right") - 1, 0, nd - 1)
        z_idx = np.clip(np.searchsorted(z_edges, z_plot, side="right") - 1, 0, nz - 1)

        for i in range(len(d_plot)):
            grid_rgba[z_idx[i], d_idx[i]] = rgba[i]

        mask = np.isnan(grid_rgba[:, :, 0])
        grid_rgba[mask] = [1, 1, 1, 0]

        ax.pcolormesh(
            d_edges, z_edges, grid_rgba[:, :, :3],
            rasterized=True,
        )
        ax.pcolormesh(
            d_edges, z_edges, np.where(mask, 1.0, np.nan),
            cmap="Greys_r", vmin=0, vmax=1,
            rasterized=True, zorder=-1,
        )

        # Convex hull outline per tree (optional, voxel mode only)
        if tree_outlines:
            for tid in np.unique(tree_id_valid):
                tmask = tree_id_valid == tid
                td = d_plot[tmask]
                tz_t = z_plot[tmask]
                if len(td) < 3:
                    continue
                pts = np.column_stack([td, tz_t])
                try:
                    hull = ConvexHull(pts)
                    hull_verts = np.append(hull.vertices, hull.vertices[0])
                    ax.plot(pts[hull_verts, 0], pts[hull_verts, 1],
                            color=outline_colour, linewidth=outline_width,
                            zorder=6, alpha=0.7)
                except Exception:
                    pass

    ax.set_aspect(1.5)  # z exaggerated ~1.5x relative to d
    ax.set_ylabel("z (m)", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.set_xlabel("", fontsize=8)

    # Transect extent on cross-section: project transect corners onto
    # the section line and draw vertical dashed lines at min/max d.
    corner_d = []
    for cx, cy in _TRANSECT_CORNERS:
        t = ((cx - sec_x0) * (sec_x1 - sec_x0) +
             (cy - sec_y0) * (sec_y1 - sec_y0)) / (sec_length ** 2)
        corner_d.append(t * sec_length)
    tr_d_min, tr_d_max = min(corner_d), max(corner_d)
    ylims = ax.get_ylim()
    ax.vlines([tr_d_min, tr_d_max], ylims[0], ylims[1],
              colors="black", linewidths=0.5, linestyles=(0, (5, 3)),
              zorder=10, alpha=0.9)

    # Section labels
    ax.text(0.0, -0.15, "A", transform=ax.transAxes, fontsize=9,
            fontweight="bold", color="red", ha="center", va="top")
    ax.text(1.0, -0.15, "B", transform=ax.transAxes, fontsize=9,
            fontweight="bold", color="red", ha="center", va="top")

    # Thin border
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
