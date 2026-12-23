"""
Supplementary Figure S3: Sentinel-2 SNAP LAI Analysis.

Four-panel figure comparing LAI derived from the ESA SNAP S2 Biophysical
Processor using centroid-based and touching pixel masking strategies:

  (a) Regional LAI raster context (1000 m span)
  (b) Study-area LAI raster (200 m span)
  (c) Seasonal variation time series (centroid vs touching)
  (d) LAI variance comparison by method and date

Panels (a) and (b) require GeoTIFF raster data from the Google Drive data
directory.  If the raster data is unavailable, only panels (c) and (d) are
drawn from the pre-computed CSV results in snap/results/.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import matplotlib.patheffects
import numpy as np
import pandas as pd

import plot_utils as pu

# Suppress non-critical warnings during spatial I/O
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_SNAP_DIR = Path(__file__).parent / "snap"
_RESULTS_DIR = _SNAP_DIR / "results"


def _resolve_snap_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a dict of resolved paths from the figure config section."""
    scfg = cfg.get("figure_s_snap_lai", {})
    return {
        "data_dir":       Path(scfg.get("data_directory", "")),
        "shapefile":      Path(scfg.get("shapefile_path", "")),
        "geopackage":     Path(scfg.get("geopackage_path", "")),
        "las_file":       Path(scfg.get("las_file", "")),
        "centroid_csv":   Path(scfg.get("centroid_csv", str(_RESULTS_DIR / "lai_analysis_results_centroid.csv"))),
        "touching_csv":   Path(scfg.get("touching_csv", str(_RESULTS_DIR / "lai_analysis_results_touching.csv"))),
        "comparison_csv": Path(scfg.get("comparison_csv", str(_RESULTS_DIR / "lai_analysis_comparison.csv"))),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_csv_results(paths: Dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-computed centroid, touching, and comparison CSV files."""
    centroid_df = pd.read_csv(paths["centroid_csv"], parse_dates=["date"])
    touching_df = pd.read_csv(paths["touching_csv"], parse_dates=["date"])
    comparison_df = pd.read_csv(paths["comparison_csv"], parse_dates=["date"])
    return centroid_df, touching_df, comparison_df


def _try_load_raster_data(paths: Dict[str, Any]):
    """
    Attempt to load GeoTIFF raster and vector data for panels a/b.

    Returns (raster_data, transform, boundary_gdf, gpkg_gdf, transect_hull)
    or None if any required file is missing.
    """
    try:
        import glob as _glob
        import rasterio
        import geopandas as gpd

        data_dir = paths["data_dir"]
        shp_path = paths["shapefile"]

        if not data_dir.exists() or not shp_path.exists():
            return None

        # Find first raster to use as the representative LAI layer
        pattern = str(data_dir / "*_epsg_25833.tif")
        tiff_files = sorted(_glob.glob(pattern))
        if not tiff_files:
            return None

        # Compute per-pixel mean LAI across all dates
        arrays = []
        with rasterio.open(tiff_files[0]) as src0:
            transform = src0.transform
            crs = src0.crs
            profile = src0.profile
            bounds = src0.bounds

        # Rasters may have slightly different shapes/extents.
        # Compute the common overlapping extent, then crop each to that
        # grid so they can be stacked and averaged.
        all_bounds = []
        all_res = []
        for tf in tiff_files:
            with rasterio.open(tf) as src:
                all_bounds.append(src.bounds)
                all_res.append(src.res)

        # Common overlapping extent (intersection of all bounds)
        from rasterio.transform import from_bounds
        common_left = max(b.left for b in all_bounds)
        common_bottom = max(b.bottom for b in all_bounds)
        common_right = min(b.right for b in all_bounds)
        common_top = min(b.top for b in all_bounds)
        res_x, res_y = all_res[0]  # all same resolution (20m)

        # Grid dimensions for common extent
        ncols = int(np.round((common_right - common_left) / res_x))
        nrows = int(np.round((common_top - common_bottom) / res_y))
        common_transform = from_bounds(
            common_left, common_bottom, common_right, common_top,
            ncols, nrows,
        )

        # Update bounds/profile to reflect common extent
        bounds = type(all_bounds[0])(
            common_left, common_bottom, common_right, common_top,
        )
        profile["transform"] = common_transform
        profile["width"] = ncols
        profile["height"] = nrows

        for tf in tiff_files:
            with rasterio.open(tf) as src:
                from rasterio.windows import from_bounds as win_from_bounds
                win = win_from_bounds(
                    common_left, common_bottom, common_right, common_top,
                    transform=src.transform,
                )
                arr = src.read(1, window=win).astype(np.float64)
                # Pad or trim to exact common shape
                if arr.shape != (nrows, ncols):
                    padded = np.full((nrows, ncols), np.nan)
                    h = min(arr.shape[0], nrows)
                    w = min(arr.shape[1], ncols)
                    padded[:h, :w] = arr[:h, :w]
                    arr = padded
                arr[(arr < 0) | (arr > 10)] = np.nan
                arrays.append(arr)

        mean_lai = np.nanmean(np.stack(arrays, axis=0), axis=0)

        # Oak boundary shapefile (already in EPSG:25833, skip CRS transform
        # to avoid PROJ database version conflicts)
        boundary_gdf = gpd.read_file(shp_path)

        # GeoPackage plot boundaries (reproject from EPSG:4326 to EPSG:25833)
        gpkg_gdf = None
        gpkg_path = paths["geopackage"]
        if gpkg_path.exists():
            from pyproj import Transformer
            from shapely.ops import transform as shp_transform

            gpkg_raw = gpd.read_file(gpkg_path)
            transformer = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True)
            gpkg_gdf = gpkg_raw.copy()
            gpkg_gdf["geometry"] = gpkg_raw.geometry.apply(
                lambda geom: shp_transform(transformer.transform, geom)
            )

        # Transect convex hull from LAS (optional)
        transect_hull = None
        las_path = paths["las_file"]
        if las_path.exists():
            try:
                import laspy
                from shapely.geometry import MultiPoint

                las = laspy.read(str(las_path))
                xy = np.column_stack([las.x, las.y])
                hull = MultiPoint(xy).convex_hull
                transect_hull = hull
            except Exception:
                pass

        # Build coordinate arrays for pcolormesh
        nrows, ncols = mean_lai.shape
        x0, y0 = transform * (0, 0)
        x1, y1 = transform * (ncols, nrows)
        xs = np.linspace(x0, x1, ncols + 1)
        ys = np.linspace(y0, y1, nrows + 1)

        centroid = boundary_gdf.geometry.unary_union.centroid

        return {
            "mean_lai": mean_lai,
            "xs": xs,
            "ys": ys,
            "bounds": bounds,
            "centroid": centroid,
            "boundary_gdf": boundary_gdf,
            "gpkg_gdf": gpkg_gdf,
            "transect_hull": transect_hull,
        }
    except Exception as exc:
        print(f"  Note: Could not load raster data ({exc}); panels a/b will be placeholders.")
        return None


# ---------------------------------------------------------------------------
# Panel drawing functions
# ---------------------------------------------------------------------------


def _add_scale_bar(ax, length_m: float, typo: Dict) -> None:
    """Add a scale bar to the lower-right corner of an axes."""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    # If limits not yet set, defer (will be called before set_xlim in practice
    # but the bar is drawn after limits are applied via zorder)
    x_range = xlim[1] - xlim[0]
    y_range = ylim[1] - ylim[0]
    # Position: lower-right, 5% from edges
    x0 = xlim[1] - x_range * 0.05 - length_m
    y0 = ylim[0] + y_range * 0.05
    ax.plot([x0, x0 + length_m], [y0, y0], color="white", linewidth=2.0, zorder=15)
    ax.plot([x0, x0], [y0 - y_range * 0.01, y0 + y_range * 0.01],
            color="white", linewidth=1.5, zorder=15)
    ax.plot([x0 + length_m, x0 + length_m],
            [y0 - y_range * 0.01, y0 + y_range * 0.01],
            color="white", linewidth=1.5, zorder=15)
    ax.text(x0 + length_m / 2, y0 + y_range * 0.025, f"{int(length_m)} m",
            color="white", ha="center", va="bottom",
            fontsize=typo.get("tick_size", 7), fontweight="bold",
            path_effects=[matplotlib.patheffects.withStroke(linewidth=1.5, foreground="black")],
            zorder=15)


def _draw_raster_panel(
    ax: matplotlib.axes.Axes,
    raster: Dict[str, Any],
    span_m: float,
    title: str,
    cfg: Dict[str, Any],
    show_gpkg_labels: bool = False,
    fit_gpkg: bool = False,
) -> None:
    """Draw an LAI raster pcolormesh panel centred on the study area."""
    typo = cfg.get("typography", {})
    cx, cy = raster["centroid"].x, raster["centroid"].y

    im = ax.pcolormesh(
        raster["xs"], raster["ys"], raster["mean_lai"],
        cmap="viridis", shading="flat",
        vmin=0, vmax=5,
    )
    cb = plt.colorbar(im, ax=ax, shrink=0.8, aspect=20, pad=0.02)
    cb.set_label("LAI", fontsize=typo.get("label_size", 7))
    cb.ax.tick_params(labelsize=typo.get("tick_size", 7))

    # Species-based colour map for plot boundaries
    _SPECIES_COLOURS = {
        "oak": "#FF4444",       # red — highlighted
        "beech": "#66CCFF",     # light blue
        "pine": "#AADDAA",      # light green
        "douglas fir": "#FFB366",  # orange
        "larch": "#CC99FF",     # purple
        "open area": "#CCCCCC", # grey
    }

    def _species_colour(label_str: str) -> str:
        ll = label_str.lower()
        for key, col in _SPECIES_COLOURS.items():
            if key in ll:
                return col
        return "#FFFFFF"

    # GeoPackage plot boundaries with species colours and labels
    from matplotlib.lines import Line2D
    legend_handles = []
    legend_species_added = set()

    if raster["gpkg_gdf"] is not None:
        gdf = raster["gpkg_gdf"]
        label_fontsize = 7.5 if show_gpkg_labels else 7
        for _, row in gdf.iterrows():
            geom = row.geometry
            label = row.get("engl", "")
            is_oak = "oak" in str(label).lower() and "pine" not in str(label).lower()
            col = _species_colour(str(label))
            lw = 2.0 if is_oak else 0.8
            ls = "-" if is_oak else "--"
            alpha = 0.95 if is_oak else 0.7

            if geom.geom_type in ("Polygon", "MultiPolygon"):
                polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
                for poly in polys:
                    xs, ys = poly.exterior.xy
                    ax.plot(xs, ys, color=col, linewidth=lw, linestyle=ls, alpha=alpha)

                # Legend entry (one per species)
                species_key = _species_colour(str(label))
                if show_gpkg_labels and species_key not in legend_species_added:
                    # Derive species name for legend
                    for sname in _SPECIES_COLOURS:
                        if sname in str(label).lower():
                            legend_handles.append(
                                Line2D([0], [0], color=col, linewidth=lw,
                                       linestyle=ls, label=sname.title()))
                            legend_species_added.add(species_key)
                            break

                if show_gpkg_labels and label:
                    # Offset oak label above centroid to avoid centroid marker
                    xytext = None
                    if is_oak:
                        xytext = (geom.centroid.x, geom.centroid.y + 15)
                    ax.annotate(
                        label.title(),
                        xy=(geom.centroid.x, geom.centroid.y),
                        xytext=xytext,
                        fontsize=label_fontsize,
                        color="white", ha="center", va="center",
                        fontweight="bold" if is_oak else "normal",
                        path_effects=[
                            matplotlib.patheffects.withStroke(linewidth=2.0, foreground="black"),
                        ],
                        alpha=0.9,
                    )

    # Centroid marker
    ax.plot(cx, cy, "r+", markersize=8, markeredgewidth=1.5, zorder=10)

    # Transect outline (from LAS convex hull)
    if raster["transect_hull"] is not None:
        hull = raster["transect_hull"]
        if hull.geom_type == "Polygon":
            hx, hy = hull.exterior.xy
            ax.plot(hx, hy, color="white", linewidth=1.0,
                    linestyle=(0, (5, 3)), alpha=0.9, zorder=9)

    # Legend (on labelled panels only)
    if show_gpkg_labels and legend_handles:
        # Add transect and centroid to legend
        legend_handles.append(
            Line2D([0], [0], color="white", linewidth=1.0,
                   linestyle=(0, (5, 3)), label="Litter-trap subplot"))
        legend_handles.append(
            Line2D([0], [0], color="red", marker="+", markersize=5,
                   linestyle="none", markeredgewidth=1.2, label="Study area centroid"))
        ax.legend(handles=legend_handles, loc="lower left", fontsize=7,
                  framealpha=0.7, edgecolor="0.5", handlelength=1.5)

    if fit_gpkg and raster["gpkg_gdf"] is not None:
        # Fit view to GeoPackage extent with reduced padding (tighter zoom)
        gpkg_bounds = raster["gpkg_gdf"].total_bounds
        gw = gpkg_bounds[2] - gpkg_bounds[0]
        gh = gpkg_bounds[3] - gpkg_bounds[1]
        pad = max(gw, gh) * 0.08
        ax.set_xlim(gpkg_bounds[0] - pad, gpkg_bounds[2] + pad)
        ax.set_ylim(gpkg_bounds[1] - pad, gpkg_bounds[3] + pad)
    else:
        half = span_m / 2
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
    ax.set_xlabel("Easting (m)", fontsize=typo.get("label_size", 7))
    ax.set_ylabel("Northing (m)", fontsize=typo.get("label_size", 7))
    ax.set_title(title, fontsize=typo.get("title_size", 8))
    ax.set_aspect("equal")
    ax.tick_params(labelsize=typo.get("tick_size", 7))
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))

    # Scale bar (after limits are set)
    if fit_gpkg:
        _add_scale_bar(ax, 50, typo)
    else:
        _add_scale_bar(ax, 200, typo)


def _draw_placeholder(ax: matplotlib.axes.Axes, title: str, cfg: Dict[str, Any]) -> None:
    """Draw a placeholder panel when raster data is unavailable."""
    typo = cfg.get("typography", {})
    ax.set_facecolor("#f0f0f0")
    ax.text(
        0.5, 0.5,
        "Raster data\nnot available",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=typo.get("label_size", 7), color="#888888",
    )
    ax.set_title(title, fontsize=typo.get("title_size", 8))
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_seasonal_timeseries(
    ax: matplotlib.axes.Axes,
    centroid_df: pd.DataFrame,
    touching_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> None:
    """Panel c: seasonal LAI variation with confidence bands."""
    typo = cfg.get("typography", {})
    pal = pu.get_palette(cfg)

    c_colour = pal.get("global_scaling", "#4878CF")     # blue-ish
    t_colour = pal.get("vertical_calibration", "#D65F5F")  # red-ish

    # Centroid method
    ax.plot(
        centroid_df["date"], centroid_df["mean_lai"],
        color=c_colour, linewidth=1.2, marker="o", markersize=4,
        label="Centroid (n=4 px)",
    )
    ax.fill_between(
        centroid_df["date"],
        centroid_df["mean_lai"] - centroid_df["std_lai"],
        centroid_df["mean_lai"] + centroid_df["std_lai"],
        color=c_colour, alpha=0.15,
    )

    # Touching method
    ax.plot(
        touching_df["date"], touching_df["mean_lai"],
        color=t_colour, linewidth=1.2, marker="s", markersize=4,
        linestyle="--",
        label="Touching (n=12 px)",
    )
    ax.fill_between(
        touching_df["date"],
        touching_df["mean_lai"] - touching_df["std_lai"],
        touching_df["mean_lai"] + touching_df["std_lai"],
        color=t_colour, alpha=0.15,
    )

    ax.set_xlabel("Date", fontsize=typo.get("label_size", 7))
    ax.set_ylabel("Mean LAI", fontsize=typo.get("label_size", 7))
    ax.set_title("Seasonal variation", fontsize=typo.get("title_size", 8))
    ax.legend(fontsize=typo.get("legend_size", 7), loc="lower right")
    ax.tick_params(labelsize=typo.get("tick_size", 7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


def _draw_variance_comparison(
    ax: matplotlib.axes.Axes,
    centroid_df: pd.DataFrame,
    touching_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> None:
    """Panel d: LAI variance grouped bar chart."""
    typo = cfg.get("typography", {})
    pal = pu.get_palette(cfg)

    c_colour = pal.get("global_scaling", "#4878CF")
    t_colour = pal.get("vertical_calibration", "#D65F5F")

    # Compute variance from std if var column not present
    if "var_lai" in centroid_df.columns:
        c_var = centroid_df["var_lai"].values
    else:
        c_var = centroid_df["std_lai"].values ** 2

    if "var_lai" in touching_df.columns:
        t_var = touching_df["var_lai"].values
    else:
        t_var = touching_df["std_lai"].values ** 2

    n = len(centroid_df)
    x = np.arange(n)
    width = 0.35

    ax.bar(x - width / 2, c_var, width, color=c_colour, alpha=0.8,
           label="Centroid")
    ax.bar(x + width / 2, t_var, width, color=t_colour, alpha=0.8,
           label="Touching")

    date_labels = centroid_df["date"].dt.strftime("%d %b").values
    ax.set_xticks(x)
    ax.set_xticklabels(date_labels, rotation=30, ha="right",
                       fontsize=typo.get("tick_size", 7))
    ax.set_xlabel("Date", fontsize=typo.get("label_size", 7))
    ax.set_ylabel("LAI variance", fontsize=typo.get("label_size", 7))
    ax.set_title("LAI variance by method", fontsize=typo.get("title_size", 8))
    ax.legend(fontsize=typo.get("legend_size", 7))
    ax.tick_params(labelsize=typo.get("tick_size", 7))


# ---------------------------------------------------------------------------
# Main generate function
# ---------------------------------------------------------------------------

def generate(cfg: Dict[str, Any]) -> None:
    """Generate Supplementary Figure S3: SNAP S2 LAI analysis."""
    scfg = cfg.get("figure_s_snap_lai", {})
    if not scfg.get("enabled", True):
        print("Supplementary Figure SNAP LAI disabled in config -- skipping.")
        return

    print("\n-- Supplementary Figure S3: SNAP S2 LAI --")

    pu.setup_typography(cfg)
    paths = _resolve_snap_paths(cfg)

    # ---- Load CSV data (always available) ---------------------------------
    centroid_df, touching_df, comparison_df = _load_csv_results(paths)
    print(f"  Loaded {len(centroid_df)} dates from centroid CSV")
    print(f"  Loaded {len(touching_df)} dates from touching CSV")

    # ---- Attempt raster data for spatial panels ---------------------------
    raster = _try_load_raster_data(paths)
    has_raster = raster is not None
    if has_raster:
        print("  Raster data loaded successfully for panels a/b.")
    else:
        print("  Raster data unavailable; panels a/b will show placeholders.")

    # ---- Build figure (2x2) -----------------------------------------------
    figsize_mm = scfg.get("figsize_mm", [190, 170])
    fig, axes = pu.create_figure(figsize_mm, nrows=2, ncols=2)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # Panel a: regional context (1000 m)
    if has_raster:
        _draw_raster_panel(ax_a, raster, span_m=1000,
                           title="Regional LAI context (1000 m)", cfg=cfg)
    else:
        _draw_placeholder(ax_a, "Regional LAI context (1000 m)", cfg)

    # Panel b: study area fitted to GeoPackage extent
    if has_raster:
        _draw_raster_panel(ax_b, raster, span_m=200,
                           title="Study area LAI", cfg=cfg,
                           show_gpkg_labels=True, fit_gpkg=True)
    else:
        _draw_placeholder(ax_b, "Study area LAI (200 m)", cfg)

    # Panel c: seasonal time series
    _draw_seasonal_timeseries(ax_c, centroid_df, touching_df, cfg)

    # Panel d: variance comparison
    _draw_variance_comparison(ax_d, centroid_df, touching_df, cfg)

    # ---- Panel labels (Nature style: lowercase bold) ----------------------
    for ax, label in zip([ax_a, ax_b, ax_c, ax_d], "abcd"):
        pu.add_panel_label(ax, label, cfg)

    fig.tight_layout()

    # ---- Save -------------------------------------------------------------
    filename = scfg.get("filename", "fig_s_snap_lai")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Done.")
