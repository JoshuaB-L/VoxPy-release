"""
Figure 6: Data Acquisition Board.

Panels:
  a -- Site orientation: satellite basemap, Berlin boundary, Britz inset, oak plot
  b -- Plot details: drone orthomosaic, species boundary overlay, dimensions
  c -- TLS scan positions & overlap: whole plot plan view + coloured scans
  d -- ALS flight path: subsampled point cloud with height colouring and
       trajectory overlay
  e -- Tree defoliation: 3D voxel renders (PAD/WAD/LAD) for tree 519
  f -- Hemiphoto diagram: pre-rendered PNG insertion

Data requirements:
  - z13 satellite GeoTIFF (~378 MB, EPSG:3857)
  - z18 satellite GeoTIFF (~10 MB, EPSG:4326)
  - de.json GeoJSON (German state boundaries)
  - Drone orthomosaic (~2.1 GB, ETRS89/UTM33N)
  - britz_overview.gpkg (species stand boundaries, EPSG:4326)
  - Whole plot ASC (~7.9 GB, local project coords)
  - VoxLAD scan ASC files for scans 42, 43, 53
  - Scan positions CSV (89 positions, local project coords)
  - ALS LAZ (~3.3 GB, ETRS89/UTM33N)
  - ALS trajectory TXT (GPS time + UTM coordinates)
  - Combined density CSV (tree 519 voxels for PAD/WAD/LAD)
  - Hemiphoto PNG (transparent background)
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3D projection
from pyproj import Transformer
from shapely.geometry import box

import plot_utils as pu

# ── Constants ─────────────────────────────────────────────────────────

_ACCENT = "#FF1493"  # Deep pink for boundaries and labels

_SPECIES_COLOURS = {
    "oak":           "#D4A017",
    "beech 1":       "#228B22",
    "beech 2":       "#2E8B57",
    "larch/beech":   "#6B8E23",
    "pine/beech":    "#556B2F",
    "pine/oak":      "#8B7355",
    "pine":          "#2F4F4F",
    "pine SW":       "#3B6B3B",
    "pine NE":       "#4A7A4A",
    "douglas fir 1": "#8FBC8F",
    "douglas fir 2": "#66CDAA",
    "open area":     "#D2B48C",
}

_OUTLINE = [pe.withStroke(linewidth=2.5, foreground="white")]

# Scan colours for highlighted TLS scans
_SCAN_COLOURS = {
    42: "#00CED1",  # Dark turquoise (cyan-ish)
    43: "#FF00FF",  # Magenta
    53: "#FFD700",  # Gold (yellow-ish)
}


# ── Caching Utilities ─────────────────────────────────────────────────

def _cache_path(cache_dir: Path, key: str) -> Path:
    """Return the path to a cached .npy file for the given key."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}.npy"


def _cache_meta_path(cache_dir: Path, key: str) -> Path:
    """Return the path to a cache metadata file (stores source mtime)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}.meta.npy"


def _cache_valid(cache_dir: Path, key: str, source_path: str) -> bool:
    """Check if cached data exists and the source file has not changed."""
    cp = _cache_path(cache_dir, key)
    mp = _cache_meta_path(cache_dir, key)
    if not cp.exists() or not mp.exists():
        return False
    try:
        stored_mtime = float(np.load(mp))
        source_mtime = os.path.getmtime(source_path)
        return abs(stored_mtime - source_mtime) < 1.0
    except (ValueError, OSError):
        return False


def _cache_save(cache_dir: Path, key: str, data: np.ndarray,
                source_path: str) -> None:
    """Save subsampled data and source mtime to cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(_cache_path(cache_dir, key), data)
    np.save(_cache_meta_path(cache_dir, key),
            np.array(os.path.getmtime(source_path)))


def _cache_load(cache_dir: Path, key: str) -> np.ndarray:
    """Load cached subsampled data."""
    return np.load(_cache_path(cache_dir, key))


# ── Data Loading Utilities ───────────────────────────────────────────

def _subsample_asc_whole_plot(
    asc_path: str, target_points: int, cache_dir: Path
) -> np.ndarray:
    """Load and subsample the whole-plot ASC file (8 columns: X Y Z R G B TreeID Class).

    Returns array of shape (N, 3) with columns [X, Y, Z].
    """
    key = "whole_plot_xyz"
    if _cache_valid(cache_dir, key, asc_path):
        print("    Cache hit: whole_plot_xyz")
        return _cache_load(cache_dir, key)

    print(f"    Reading whole plot ASC: {asc_path}")
    t0 = time.time()

    # Count total lines (minus 1 header) to compute skip factor
    # For large files, estimate from file size
    file_size = os.path.getsize(asc_path)
    # Typical line ~70 bytes for 8-column ASC
    est_lines = file_size // 70
    skip_n = max(1, est_lines // target_points)

    print(f"    Estimated {est_lines:,} lines, reading every {skip_n}th line")

    # Read with numpy, skipping header and subsampling
    # Use pandas for robust handling of the header comment line
    chunks = []
    chunk_size = 500_000
    reader = pd.read_csv(
        asc_path,
        sep=r"\s+",
        header=None,
        comment="/",
        usecols=[0, 1, 2],
        names=["x", "y", "z"],
        dtype=np.float32,
        chunksize=chunk_size,
        on_bad_lines="skip",
    )
    row_idx = 0
    for chunk in reader:
        # Select every skip_n-th row within the global index
        start = (skip_n - (row_idx % skip_n)) % skip_n
        selected = chunk.iloc[start::skip_n]
        if len(selected) > 0:
            chunks.append(selected[["x", "y", "z"]].values)
        row_idx += len(chunk)

    data = np.vstack(chunks).astype(np.float32)
    elapsed = time.time() - t0
    print(f"    Loaded {len(data):,} points in {elapsed:.1f}s")

    _cache_save(cache_dir, key, data, asc_path)
    return data


def _load_voxlad_scan(
    asc_path: str, target_points: int, cache_dir: Path, scan_id: int
) -> np.ndarray:
    """Load and subsample a VoxLAD scan ASC file.

    VoxLAD ASC format:
      Line 1: scanpos_x scanpos_y scanpos_z
      Line 2: xmin ymin (or similar bounds)
      Line 3: xmax ymax (or similar bounds)
      Line 4: r voxel_size
      Line 5: point_count
      Lines 6+: X Y Z value (4 columns, space-delimited)

    Returns array of shape (N, 3) with columns [X, Y, Z].
    """
    key = f"voxlad_scan_{scan_id}_xyz"
    if _cache_valid(cache_dir, key, asc_path):
        print(f"    Cache hit: {key}")
        return _cache_load(cache_dir, key)

    print(f"    Reading VoxLAD scan {scan_id}: {asc_path}")
    t0 = time.time()

    # Read the point count from line 5 (0-indexed line 4)
    with open(asc_path, "r") as f:
        for i in range(5):
            line = f.readline().strip()
        point_count = int(line)

    skip_n = max(1, point_count // target_points)
    print(f"    {point_count:,} points, reading every {skip_n}th")

    # Read data starting from line 6 (skiprows=5), 4 columns, keep first 3
    chunks = []
    chunk_size = 500_000
    reader = pd.read_csv(
        asc_path,
        sep=r"\s+",
        header=None,
        skiprows=5,
        usecols=[0, 1, 2],
        names=["x", "y", "z"],
        dtype=np.float32,
        chunksize=chunk_size,
        on_bad_lines="skip",
    )
    row_idx = 0
    for chunk in reader:
        start = (skip_n - (row_idx % skip_n)) % skip_n
        selected = chunk.iloc[start::skip_n]
        if len(selected) > 0:
            chunks.append(selected[["x", "y", "z"]].values)
        row_idx += len(chunk)

    data = np.vstack(chunks).astype(np.float32) if chunks else np.empty((0, 3))
    elapsed = time.time() - t0
    print(f"    Loaded {len(data):,} scan-{scan_id} points in {elapsed:.1f}s")

    _cache_save(cache_dir, key, data, asc_path)
    return data


def _subsample_laz(
    laz_path: str, target_points: int, cache_dir: Path
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and subsample an ALS LAZ file using laspy chunked reading.

    Returns (xyz array shape (N,3), z array shape (N,)) both float32.
    """
    import laspy

    key = "als_xyz"
    key_z = "als_z_for_colour"
    if _cache_valid(cache_dir, key, laz_path):
        print("    Cache hit: als_xyz")
        xyz = _cache_load(cache_dir, key)
        return xyz, xyz[:, 2]

    print(f"    Reading ALS LAZ: {laz_path}")
    t0 = time.time()

    with laspy.open(laz_path) as lf:
        total = lf.header.point_count
        skip_n = max(1, total // target_points)
        print(f"    {total:,} points, reading every {skip_n}th")

        chunks = []
        global_idx = 0
        for chunk in lf.chunk_iterator(500_000):
            x = chunk.x.scaled_array().astype(np.float32)
            y = chunk.y.scaled_array().astype(np.float32)
            z = chunk.z.scaled_array().astype(np.float32)
            start = (skip_n - (global_idx % skip_n)) % skip_n
            idx = np.arange(start, len(x), skip_n)
            if len(idx) > 0:
                chunks.append(np.column_stack([x[idx], y[idx], z[idx]]))
            global_idx += len(x)

    xyz = np.vstack(chunks).astype(np.float32)
    elapsed = time.time() - t0
    print(f"    Loaded {len(xyz):,} ALS points in {elapsed:.1f}s")

    _cache_save(cache_dir, key, xyz, laz_path)
    return xyz, xyz[:, 2]


def _load_trajectory(traj_path: str) -> np.ndarray:
    """Load ALS trajectory file.

    Format: Time X Y Z Roll Pitch Heading sdX sdY sdZ sdRoll sdPitch sdHeading
    Returns array of shape (N, 4) with columns [Time, X, Y, Z].
    Subsampled to ~2000 points for rendering the flight line.
    """
    df = pd.read_csv(traj_path, sep=r"\s+", usecols=[0, 1, 2, 3],
                     names=["time", "x", "y", "z"], skiprows=1,
                     dtype=np.float64)
    # Subsample trajectory to ~2000 points for smooth line
    skip_n = max(1, len(df) // 2000)
    return df.iloc[::skip_n][["time", "x", "y", "z"]].values


def _apply_ao(z: np.ndarray, ao_strength: float) -> np.ndarray:
    """Compute ambient occlusion factor from z values.

    Returns array of shape (N,) with values in [(1-ao_strength), 1.0].
    Lower z -> darker (lower factor).
    """
    z_min, z_max = z.min(), z.max()
    z_range = z_max - z_min
    if z_range < 1e-6:
        return np.ones_like(z)
    z_norm = (z - z_min) / z_range
    z_norm = np.clip(z_norm, 0.0, 1.0)
    return (1.0 - ao_strength) + ao_strength * z_norm


# ── Helpers ───────────────────────────────────────────────────────────

def _read_decimated(path, max_dim=2000):
    """Read raster at reduced resolution via out_shape (no overviews needed).

    Returns (data[C,H,W], bounds, crs).
    """
    with rasterio.open(path) as src:
        ratio = min(max_dim / src.width, max_dim / src.height)
        out_w = max(1, int(src.width * ratio))
        out_h = max(1, int(src.height * ratio))
        n_bands = min(src.count, 3)
        data = src.read(
            list(range(1, n_bands + 1)),
            out_shape=(n_bands, out_h, out_w),
        )
        return data, src.bounds, src.crs


def _to_rgb(data, percentile_stretch=False):
    """Convert [C,H,W] raster to [H,W,3] float RGB in [0,1]."""
    arr = np.moveaxis(data[:3], 0, -1).astype(np.float64)
    if arr.max() == 0:
        return arr
    if percentile_stretch:
        valid = arr[arr > 0]
        if len(valid) > 100:
            p2, p98 = np.percentile(valid, [2, 98])
            arr = (arr - p2) / max(p98 - p2, 1.0)
        else:
            arr /= arr.max()
    else:
        arr /= arr.max()
    return np.clip(arr, 0, 1)


# ── Panel a: Site orientation ─────────────────────────────────────────

def _panel_a(ax, cfg, plots_dir):
    """Site orientation: satellite basemap + Berlin boundary + Britz inset."""
    f6 = cfg["figure6"]
    typo = cfg.get("typography", {})
    label_sz = typo.get("label_size", 7)
    annot_sz = typo.get("annotation_size", 7)
    opacity = f6.get("basemap_opacity", 0.65)

    # ── z13 satellite background (EPSG:3857) ──
    z13_path = plots_dir / f6["satellite_z13"]
    z13_data, z13_bnd, _ = _read_decimated(z13_path, 1500)
    z13_rgb = _to_rgb(z13_data)
    faded = z13_rgb * opacity + (1 - opacity)  # Blend toward white

    ext = [z13_bnd.left, z13_bnd.right, z13_bnd.bottom, z13_bnd.top]
    ax.imshow(faded, extent=ext, origin="upper", aspect="equal", zorder=1)

    # ── Berlin boundary (reproject 4326 -> 3857) ──
    states = gpd.read_file(str(plots_dir / f6["geojson_states"]))
    berlin = states[states["name"] == "Berlin"].to_crs(epsg=3857)
    berlin.boundary.plot(ax=ax, color=_ACCENT, linewidth=1.8, zorder=3)

    # Label at visible Berlin centroid (intersect with tile extent)
    tile_geom = box(z13_bnd.left, z13_bnd.bottom, z13_bnd.right, z13_bnd.top)
    berlin_geom = berlin.geometry.iloc[0]
    visible = berlin_geom.intersection(tile_geom)
    if not visible.is_empty:
        bc = visible.centroid
    else:
        bc = berlin_geom.centroid
    ax.text(
        bc.x, bc.y, "Berlin",
        fontsize=label_sz, fontweight="bold", ha="center", va="center",
        color=_ACCENT, path_effects=_OUTLINE, zorder=6,
    )

    # ── Britz zoom rectangle (z18 extent -> EPSG:3857) ──
    z18_path = plots_dir / f6["satellite_z18"]
    with rasterio.open(z18_path) as src:
        z18_native = src.bounds
        z18_crs = src.crs

    tr = Transformer.from_crs(z18_crs, "EPSG:3857", always_xy=True)
    z18_l, z18_b = tr.transform(z18_native.left, z18_native.bottom)
    z18_r, z18_t = tr.transform(z18_native.right, z18_native.top)

    rect = mpatches.Rectangle(
        (z18_l, z18_b), z18_r - z18_l, z18_t - z18_b,
        linewidth=1.5, edgecolor=_ACCENT, facecolor="none",
        linestyle="--", zorder=4,
    )
    ax.add_patch(rect)

    ax.text(
        (z18_l + z18_r) / 2, z18_t + (z18_t - z18_b) * 0.3,
        "Britz", fontsize=label_sz, fontweight="bold",
        ha="center", va="bottom", color=_ACCENT,
        path_effects=_OUTLINE, zorder=6,
    )

    # ── Dotted arrow Berlin -> Britz ──
    ax.annotate(
        "",
        xy=((z18_l + z18_r) / 2, z18_b),
        xytext=(bc.x, bc.y + abs(z18_b - bc.y) * 0.08),
        arrowprops=dict(
            arrowstyle="->", color=_ACCENT, lw=1.2,
            linestyle=":", connectionstyle="arc3,rad=0.15",
        ),
        zorder=5,
    )

    # ── z18 inset (native EPSG:4326 coordinates) ──
    inset = inset_axes(ax, width="40%", height="40%", loc="lower right",
                       borderpad=1.0)
    z18_data, z18_bnd_full, _ = _read_decimated(z18_path, 800)
    z18_rgb = _to_rgb(z18_data)
    z18_ext = [z18_bnd_full.left, z18_bnd_full.right,
               z18_bnd_full.bottom, z18_bnd_full.top]
    inset.imshow(z18_rgb, extent=z18_ext, origin="upper", aspect="equal")

    # Species boundaries on inset (native 4326)
    plots_gdf = gpd.read_file(str(plots_dir / f6["geopackage"]))
    plots_gdf.boundary.plot(ax=inset, color="white", linewidth=0.5,
                            alpha=0.6, zorder=3)
    oak = plots_gdf[plots_gdf["engl"] == "oak"]
    oak.boundary.plot(ax=inset, color=_ACCENT, linewidth=2.0, zorder=4)

    # Project to UTM for accurate centroid, then back to 4326
    oak_utm = oak.to_crs(epsg=25833)
    c_utm = oak_utm.geometry.centroid.iloc[0]
    tr_back = Transformer.from_crs("EPSG:25833", "EPSG:4326", always_xy=True)
    oak_cx, oak_cy = tr_back.transform(c_utm.x, c_utm.y)
    inset.text(
        oak_cx, oak_cy, "Oak\nPlot",
        fontsize=annot_sz, fontweight="bold", ha="center", va="center",
        color=_ACCENT, path_effects=_OUTLINE, zorder=6,
    )

    inset.set_xlim(z18_bnd_full.left, z18_bnd_full.right)
    inset.set_ylim(z18_bnd_full.bottom, z18_bnd_full.top)
    inset.set_xticks([])
    inset.set_yticks([])
    for sp in inset.spines.values():
        sp.set_edgecolor(_ACCENT)
        sp.set_linewidth(1.5)
        sp.set_visible(True)

    # Clean up main axes
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


# ── Panel b: Plot details ────────────────────────────────────────────

def _panel_b(ax, cfg, plots_dir):
    """Plot details: orthomosaic + species boundary overlay + dimensions."""
    f6 = cfg["figure6"]
    typo = cfg.get("typography", {})
    annot_sz = typo.get("annotation_size", 7)

    ortho_path = Path(f6["orthomosaic"])
    gpkg_path = plots_dir / f6["geopackage"]

    if not ortho_path.exists():
        ax.text(
            0.5, 0.5, "Orthomosaic\nnot available",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color="grey",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    # ── Orthomosaic (uint16, ETRS89/UTM33N) ──
    ortho_data, ortho_bnd, ortho_crs = _read_decimated(ortho_path, 2000)
    ortho_rgb = _to_rgb(ortho_data, percentile_stretch=True)

    # Mask no-data (black) pixels as transparent so white background shows
    no_data = np.all(ortho_rgb < 0.01, axis=2)
    alpha = np.where(no_data, 0.0, 1.0)[..., np.newaxis]
    ortho_rgba = np.concatenate([ortho_rgb, alpha], axis=2)

    ext = [ortho_bnd.left, ortho_bnd.right, ortho_bnd.bottom, ortho_bnd.top]
    ax.imshow(ortho_rgba, extent=ext, origin="upper", aspect="equal", zorder=1)

    # ── Species boundaries (reproject 4326 -> orthomosaic CRS) ──
    plots_gdf = gpd.read_file(str(gpkg_path)).to_crs(ortho_crs)

    for _, row in plots_gdf.iterrows():
        species = row["engl"]
        colour = _SPECIES_COLOURS.get(species, "#AAAAAA")
        is_oak = species == "oak"
        lw = 2.5 if is_oak else 1.0
        fill_alpha = 0.20 if is_oak else 0.12

        geom = row.geometry
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            xs, ys = poly.exterior.xy
            ax.fill(xs, ys, color=colour, alpha=fill_alpha, zorder=2)
            ax.plot(xs, ys, color=colour, linewidth=lw, zorder=3)

        # Species label
        c = geom.centroid
        ax.text(
            c.x, c.y, species.title(),
            fontsize=annot_sz - 0.5, fontweight="bold" if is_oak else "normal",
            ha="center", va="center", color=colour,
            path_effects=_OUTLINE, zorder=5,
        )

    # ── Dimension annotations for oak plot (50 m x 36 m) ──
    oak = plots_gdf[plots_gdf["engl"] == "oak"]
    if not oak.empty:
        ob = oak.total_bounds  # [minx, miny, maxx, maxy]
        pad = 4  # metres

        # Horizontal bar (50 m)
        y_h = ob[1] - pad
        ax.annotate(
            "", xy=(ob[2], y_h), xytext=(ob[0], y_h),
            arrowprops=dict(arrowstyle="<->",
                            color=_SPECIES_COLOURS["oak"], lw=0.8),
            zorder=6,
        )
        ax.text(
            (ob[0] + ob[2]) / 2, y_h - pad * 0.6, "50 m",
            fontsize=annot_sz, ha="center", va="top",
            color=_SPECIES_COLOURS["oak"], fontweight="bold",
            path_effects=_OUTLINE, zorder=6,
        )

        # Vertical bar (36 m)
        x_v = ob[2] + pad
        ax.annotate(
            "", xy=(x_v, ob[3]), xytext=(x_v, ob[1]),
            arrowprops=dict(arrowstyle="<->",
                            color=_SPECIES_COLOURS["oak"], lw=0.8),
            zorder=6,
        )
        ax.text(
            x_v + pad * 0.6, (ob[1] + ob[3]) / 2, "36 m",
            fontsize=annot_sz, ha="left", va="center",
            color=_SPECIES_COLOURS["oak"], fontweight="bold",
            rotation=90, path_effects=_OUTLINE, zorder=6,
        )

    # Crop to species plots extent (reduce black no-data areas)
    plot_bounds = plots_gdf.total_bounds
    pad_x = (plot_bounds[2] - plot_bounds[0]) * 0.08
    pad_y = (plot_bounds[3] - plot_bounds[1]) * 0.08
    ax.set_xlim(plot_bounds[0] - pad_x, plot_bounds[2] + pad_x)
    ax.set_ylim(plot_bounds[1] - pad_y, plot_bounds[3] + pad_y)
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


# ── Panel c: TLS scan positions & overlap ─────────────────────────────

def _panel_c(ax, cfg, plots_dir):
    """TLS scan overlap: whole plot plan view with scan positions and
    three highlighted scans.

    Renders a three-part composite within a single axes:
      - Main: whole plot plan view (white/grey with AO) + scan positions
      - Coloured scans 42, 43, 53 overlaid
      - Inset: zoomed transect view with scan labels
    """
    f6 = cfg["figure6"]
    typo = cfg.get("typography", {})
    annot_sz = typo.get("annotation_size", 7)
    ao_strength = f6.get("ao_strength", 0.6)
    target = f6.get("subsample_target", 500_000)
    cache_dir = plots_dir / f6.get("cache_dir", "data/fig_6/cache")

    # ── Load whole plot point cloud ──
    whole_plot_path = f6["whole_plot_asc"]
    if not Path(whole_plot_path).exists():
        ax.text(
            0.5, 0.5, "Whole plot ASC\nnot available",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color="grey",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    print("  Panel c: TLS scan overlap")
    xyz = _subsample_asc_whole_plot(whole_plot_path, target, cache_dir)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    # ── AO for whole plot (greyscale) ──
    ao = _apply_ao(z, ao_strength)
    # Sort by z ascending for correct layering
    z_order = np.argsort(z)
    x_sorted = x[z_order]
    y_sorted = y[z_order]
    ao_sorted = ao[z_order]

    # Grey base colour modulated by AO
    grey_rgba = np.zeros((len(x_sorted), 4), dtype=np.float32)
    grey_rgba[:, 0] = 0.7 * ao_sorted  # R
    grey_rgba[:, 1] = 0.7 * ao_sorted  # G
    grey_rgba[:, 2] = 0.7 * ao_sorted  # B
    grey_rgba[:, 3] = 1.0              # A

    ax.scatter(
        x_sorted, y_sorted,
        c=grey_rgba,
        s=0.3,
        marker="s",
        linewidths=0,
        rasterized=True,
        zorder=1,
    )

    # ── Load and overlay coloured VoxLAD scans ──
    scan_paths = {
        42: f6.get("voxlad_scan_42", ""),
        43: f6.get("voxlad_scan_43", ""),
        53: f6.get("voxlad_scan_53", ""),
    }
    # Use fewer points per scan so they stand out but don't overwhelm
    scan_target = target // 3

    for scan_id, scan_path in scan_paths.items():
        if not scan_path or not Path(scan_path).exists():
            print(f"    Scan {scan_id} not available, skipping")
            continue

        scan_xyz = _load_voxlad_scan(scan_path, scan_target, cache_dir, scan_id)
        if len(scan_xyz) == 0:
            continue

        sx, sy, sz = scan_xyz[:, 0], scan_xyz[:, 1], scan_xyz[:, 2]
        s_ao = _apply_ao(sz, ao_strength)
        s_order = np.argsort(sz)

        # Parse hex colour to RGB
        hex_col = _SCAN_COLOURS[scan_id]
        r_c = int(hex_col[1:3], 16) / 255.0
        g_c = int(hex_col[3:5], 16) / 255.0
        b_c = int(hex_col[5:7], 16) / 255.0

        scan_rgba = np.zeros((len(sx), 4), dtype=np.float32)
        scan_rgba[:, 0] = r_c * s_ao
        scan_rgba[:, 1] = g_c * s_ao
        scan_rgba[:, 2] = b_c * s_ao
        scan_rgba[:, 3] = 0.7
        scan_rgba = scan_rgba[s_order]

        ax.scatter(
            sx[s_order], sy[s_order],
            c=scan_rgba,
            s=0.4,
            marker="s",
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    # ── Scan positions overlay ──
    scan_csv_path = plots_dir / f6["scan_positions_csv"]
    scan_df = pd.read_csv(scan_csv_path)
    # Exclude origin row (0,0,0) which is a placeholder
    scan_df = scan_df[
        (scan_df["X"].abs() > 0.01) | (scan_df["Y"].abs() > 0.01)
    ]
    sp_x = scan_df["X"].values
    sp_y = scan_df["Y"].values

    # All scan positions as black dots connected by dotted pink line
    ax.plot(
        sp_x, sp_y,
        color=_ACCENT, linewidth=0.4, linestyle=":",
        alpha=0.5, zorder=3,
    )
    ax.scatter(
        sp_x, sp_y,
        s=4, c="black", marker="o",
        linewidths=0, zorder=4,
    )

    # Label highlighted scans
    for scan_id, colour in _SCAN_COLOURS.items():
        scan_name = f"ScanPos{scan_id:03d}"
        row = scan_df[scan_df["Name"] == scan_name]
        if row.empty:
            continue
        sx_pos = row["X"].values[0]
        sy_pos = row["Y"].values[0]
        ax.scatter(
            [sx_pos], [sy_pos],
            s=25, c=colour, edgecolors="black",
            linewidths=0.5, marker="o", zorder=5,
        )
        ax.annotate(
            str(scan_id),
            xy=(sx_pos, sy_pos),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=annot_sz,
            fontweight="bold",
            color=colour,
            path_effects=_OUTLINE,
            zorder=6,
        )

    # ── Axis styling ──
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)

    # Add scale bar (bottom-left)
    x_range = x.max() - x.min()
    bar_len = 10  # 10 metres
    bar_x0 = x.min() + x_range * 0.05
    bar_y0 = y.min() + (y.max() - y.min()) * 0.03
    ax.plot(
        [bar_x0, bar_x0 + bar_len], [bar_y0, bar_y0],
        color="black", linewidth=1.5, zorder=7,
    )
    ax.text(
        bar_x0 + bar_len / 2, bar_y0 - (y.max() - y.min()) * 0.02,
        "10 m", fontsize=annot_sz, ha="center", va="top",
        fontweight="bold", path_effects=_OUTLINE, zorder=7,
    )

    # Legend for scan colours
    legend_handles = []
    for scan_id, colour in _SCAN_COLOURS.items():
        legend_handles.append(
            mpatches.Patch(color=colour, label=f"Scan {scan_id}")
        )
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=annot_sz,
        frameon=True,
        framealpha=0.8,
        edgecolor="grey",
        handlelength=1.0,
        handletextpad=0.4,
    )


# ── Panel d: ALS flight path & point cloud ──────────────────────────

def _panel_d(ax, cfg, plots_dir):
    """ALS point cloud with height colouring, AO shading, and trajectory overlay."""
    f6 = cfg["figure6"]
    typo = cfg.get("typography", {})
    annot_sz = typo.get("annotation_size", 7)
    ao_strength = f6.get("ao_strength", 0.6)
    target = f6.get("subsample_target", 500_000)
    cache_dir = plots_dir / f6.get("cache_dir", "data/fig_6/cache")

    laz_path = f6.get("als_laz", "")
    traj_path = f6.get("als_trajectory", "")

    if not laz_path or not Path(laz_path).exists():
        ax.text(
            0.5, 0.5, "ALS LAZ\nnot available",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color="grey",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    print("  Panel d: ALS flight path")
    xyz, z_vals = _subsample_laz(laz_path, target, cache_dir)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    # ── Height colouring with AO ──
    ao = _apply_ao(z, ao_strength)

    # Colour by height using viridis colourmap
    z_min_p = np.percentile(z, 1)
    z_max_p = np.percentile(z, 99)
    if z_max_p <= z_min_p:
        z_max_p = z_min_p + 1.0
    norm = mcolors.Normalize(vmin=z_min_p, vmax=z_max_p)
    cmap = plt.get_cmap("viridis")
    rgba = cmap(norm(z))
    rgba[:, :3] *= ao[:, np.newaxis]
    rgba[:, :3] = np.clip(rgba[:, :3], 0.0, 1.0)

    # Sort by z ascending for correct layering
    z_order = np.argsort(z)
    x_sorted = x[z_order]
    y_sorted = y[z_order]
    rgba_sorted = rgba[z_order]

    ax.scatter(
        x_sorted, y_sorted,
        c=rgba_sorted,
        s=0.3,
        marker="s",
        linewidths=0,
        rasterized=True,
        zorder=1,
    )

    # ── Trajectory overlay ──
    if traj_path and Path(traj_path).exists():
        traj = _load_trajectory(traj_path)
        traj_x = traj[:, 1]
        traj_y = traj[:, 2]
        ax.plot(
            traj_x, traj_y,
            color="white", linewidth=0.8, linestyle=":",
            alpha=0.7, zorder=3,
        )
        ax.plot(
            traj_x, traj_y,
            color=_ACCENT, linewidth=0.4, linestyle=":",
            alpha=0.9, zorder=4,
        )
        # Start/end markers
        ax.scatter(
            [traj_x[0]], [traj_y[0]],
            s=20, c="white", edgecolors=_ACCENT,
            linewidths=0.8, marker="o", zorder=5,
        )
        ax.scatter(
            [traj_x[-1]], [traj_y[-1]],
            s=20, c=_ACCENT, edgecolors="white",
            linewidths=0.8, marker="s", zorder=5,
        )

    # ── Colourbar for height ──
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, aspect=20,
                        shrink=0.8)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("Height (m a.s.l.)", fontsize=annot_sz)

    # ── Axis styling ──
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)

    # Scale bar
    x_range = x.max() - x.min()
    bar_len = 50  # 50 metres (ALS covers larger area)
    bar_x0 = x.min() + x_range * 0.05
    bar_y0 = y.min() + (y.max() - y.min()) * 0.03
    ax.plot(
        [bar_x0, bar_x0 + bar_len], [bar_y0, bar_y0],
        color="white", linewidth=2.5, zorder=6,
    )
    ax.plot(
        [bar_x0, bar_x0 + bar_len], [bar_y0, bar_y0],
        color="black", linewidth=1.2, zorder=7,
    )
    ax.text(
        bar_x0 + bar_len / 2, bar_y0 - (y.max() - y.min()) * 0.02,
        "50 m", fontsize=annot_sz, ha="center", va="top",
        fontweight="bold", color="black",
        path_effects=_OUTLINE, zorder=7,
    )


# ── Panel e: Tree defoliation (3D voxel renders) ────────────────────

# Colours for tree voxel renders
_LEAF_COLOUR = np.array([0.298, 0.686, 0.314])   # #4CAF50 green
_WOOD_COLOUR = np.array([0.553, 0.431, 0.388])   # #8D6E63 brown


def _render_tree_3d(ax, x, y, z, base_rgb, ao_strength, point_size=8):
    """Render a 3D voxel scatter with simulated AO and ortho projection.

    Parameters
    ----------
    ax : Axes3D
        3D matplotlib axes.
    x, y, z : ndarray
        Voxel centre coordinates.
    base_rgb : ndarray of shape (3,)
        Base colour for the voxels (before AO darkening).
    ao_strength : float
        Ambient occlusion strength (0=none, 1=full).
    point_size : float
        Marker size.
    """
    if len(x) == 0:
        return

    # Sort by z ascending for correct layering (low z drawn first)
    order = np.argsort(z)
    x_s, y_s, z_s = x[order], y[order], z[order]

    # AO factor
    ao = _apply_ao(z_s, ao_strength)

    # Build RGBA array
    rgba = np.zeros((len(x_s), 4), dtype=np.float64)
    rgba[:, 0] = base_rgb[0] * ao
    rgba[:, 1] = base_rgb[1] * ao
    rgba[:, 2] = base_rgb[2] * ao
    rgba[:, 3] = 1.0
    rgba[:, :3] = np.clip(rgba[:, :3], 0, 1)

    ax.scatter(
        x_s, y_s, z_s,
        c=rgba, s=point_size, marker="s",
        linewidths=0, depthshade=False,
        rasterized=True,
    )

    # Orthographic projection
    ax.set_proj_type("ortho")

    # Clean styling
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("none")
    ax.yaxis.pane.set_edgecolor("none")
    ax.zaxis.pane.set_edgecolor("none")
    ax.grid(False)


def _panel_e(axes_list, cfg, plots_dir):
    """Tree defoliation: three 3D voxel renders (PAD, WAD, LAD) for the
    configured tree.

    Parameters
    ----------
    axes_list : list of Axes3D
        Three 3D axes for PAD, WAD, LAD sub-renders.
    cfg : dict
        Full configuration dictionary.
    plots_dir : Path
        Base directory for relative data paths.
    """
    f6 = cfg["figure6"]
    typo = cfg.get("typography", {})
    annot_sz = typo.get("annotation_size", 7)
    ao_strength = f6.get("ao_strength", 0.6)
    tree_id = f6.get("tree_id_defoliation", 519)

    # Load combined density CSV
    data_cfg = cfg.get("data", {})
    whole_plot_dir = data_cfg.get("whole_plot_dir", "")
    csv_path = Path(whole_plot_dir) / "all_trees_combined_density.csv"

    if not csv_path.exists():
        for ax_3d in axes_list:
            ax_3d.text2D(
                0.5, 0.5, f"Density CSV\nnot found",
                transform=ax_3d.transAxes, ha="center", va="center",
                fontsize=8, color="grey",
            )
        return

    print(f"  Panel e: Tree {tree_id} defoliation renders")
    df = pd.read_csv(csv_path)
    tree_df = df[df["tree_id"] == tree_id].copy()

    if tree_df.empty:
        for ax_3d in axes_list:
            ax_3d.text2D(
                0.5, 0.5, f"Tree {tree_id}\nnot found",
                transform=ax_3d.transAxes, ha="center", va="center",
                fontsize=8, color="grey",
            )
        return

    # Sub-panel definitions: (density_type, components, colours, title)
    renders = [
        ("PAD", ["LAD", "WAD"], {"LAD": _LEAF_COLOUR, "WAD": _WOOD_COLOUR}, "PAD"),
        ("WAD", ["WAD"], {"WAD": _WOOD_COLOUR}, "WAD"),
        ("LAD", ["LAD"], {"LAD": _LEAF_COLOUR}, "LAD"),
    ]

    # Compute shared axis limits across all density types for consistent framing
    x_all = tree_df["x"].values
    y_all = tree_df["y"].values
    z_all = tree_df["z"].values
    pad_frac = 0.05
    x_range = x_all.max() - x_all.min()
    y_range = y_all.max() - y_all.min()
    z_range = z_all.max() - z_all.min()
    xlim = (x_all.min() - pad_frac * x_range, x_all.max() + pad_frac * x_range)
    ylim = (y_all.min() - pad_frac * y_range, y_all.max() + pad_frac * y_range)
    zlim = (z_all.min() - pad_frac * z_range, z_all.max() + pad_frac * z_range)

    for ax_3d, (label, components, colour_map, title) in zip(axes_list, renders):
        for comp in components:
            comp_df = tree_df[tree_df["density_type"] == comp]
            if comp_df.empty:
                continue
            base_rgb = colour_map[comp]
            _render_tree_3d(
                ax_3d,
                comp_df["x"].values,
                comp_df["y"].values,
                comp_df["z"].values,
                base_rgb,
                ao_strength,
                point_size=6,
            )

        # Set consistent view for all renders
        ax_3d.set_xlim(*xlim)
        ax_3d.set_ylim(*ylim)
        ax_3d.set_zlim(*zlim)
        ax_3d.view_init(elev=15, azim=-60)

        # Title below the sub-panel
        ax_3d.set_title(title, fontsize=annot_sz + 1, fontweight="bold", pad=-5)

    # Add z-axis label to leftmost render only
    axes_list[0].set_zlabel("Height (m)", fontsize=annot_sz, labelpad=-10)


# ── Panel f: Hemiphoto diagram ───────────────────────────────────────

def _panel_f(ax, cfg, plots_dir):
    """Hemiphoto diagram: insert pre-rendered PNG with transparent background.

    Parameters
    ----------
    ax : Axes
        2D matplotlib axes.
    cfg : dict
        Full configuration dictionary.
    plots_dir : Path
        Base directory for relative data paths.
    """
    f6 = cfg["figure6"]
    hemi_path = plots_dir / f6.get("hemiphoto_png", "")

    if not hemi_path.exists():
        ax.text(
            0.5, 0.5, "Hemiphoto PNG\nnot available",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color="grey",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    print("  Panel f: Hemiphoto diagram")
    img = plt.imread(str(hemi_path))

    # Composite transparent PNG over white background
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4]
        rgb = img[:, :, :3]
        # If float [0,1] already fine; if uint8 convert
        if img.dtype == np.uint8:
            rgb = rgb.astype(np.float32) / 255.0
            alpha = alpha.astype(np.float32) / 255.0
        white = np.ones_like(rgb)
        composited = rgb * alpha + white * (1.0 - alpha)
        img = composited

    ax.imshow(img, aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


# ── Main generator ────────────────────────────────────────────────────

def generate(cfg):
    """Generate Figure 6: Data Acquisition Board (panels a-f).

    Layout is 3 rows x 2 columns:
      Row 1: (a) site orientation,          (b) plot details
      Row 2: (c) TLS scan overlap,          (d) ALS flight path
      Row 3: (e) tree defoliation (3 subs), (f) hemiphoto diagram
    """
    f6 = cfg.get("figure6", {})
    if not f6.get("enabled", True):
        print("  Figure 6: disabled, skipping.")
        return

    print("\n── Figure 6: Data Acquisition Board ──")
    plots_dir = Path(__file__).parent

    figsize_mm = f6.get("figsize_mm", [190, 250])
    w_mm = figsize_mm[0]
    h_mm = figsize_mm[1]
    w_in = pu.mm_to_inches(w_mm)
    h_in = pu.mm_to_inches(h_mm)

    fig = plt.figure(figsize=(w_in, h_in))

    # Use GridSpec for the 3-row layout.
    # Row 3 has a special structure: panel e occupies ~60% width with 3 sub-axes
    # (3D), panel f occupies ~40% width (2D).
    gs_outer = gridspec.GridSpec(
        3, 2, figure=fig,
        height_ratios=[1, 1, 1],
        width_ratios=[1, 1],
        left=0.02, right=0.98, bottom=0.02, top=0.95,
        wspace=0.08, hspace=0.10,
    )

    # Row 1: panels a and b
    ax_a = fig.add_subplot(gs_outer[0, 0])
    ax_b = fig.add_subplot(gs_outer[0, 1])

    # Row 2: panels c and d
    ax_c = fig.add_subplot(gs_outer[1, 0])
    ax_d = fig.add_subplot(gs_outer[1, 1])

    # Row 3: panel e (left, subdivided into 3 sub-panels for PAD/WAD/LAD)
    # and panel f (right)
    gs_row3 = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[2, :],
        width_ratios=[0.6, 0.4], wspace=0.05,
    )

    # Panel e: 3 side-by-side 3D renders within the left cell
    gs_e = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_row3[0, 0], wspace=0.02,
    )
    ax_e_pad = fig.add_subplot(gs_e[0, 0], projection="3d")
    ax_e_wad = fig.add_subplot(gs_e[0, 1], projection="3d")
    ax_e_lad = fig.add_subplot(gs_e[0, 2], projection="3d")

    # Panel f: hemiphoto (2D)
    ax_f = fig.add_subplot(gs_row3[0, 1])

    # Render panels a-d
    _panel_a(ax_a, cfg, plots_dir)
    _panel_b(ax_b, cfg, plots_dir)
    _panel_c(ax_c, cfg, plots_dir)
    _panel_d(ax_d, cfg, plots_dir)

    # Render panel e (tree defoliation)
    _panel_e([ax_e_pad, ax_e_wad, ax_e_lad], cfg, plots_dir)

    # Render panel f (hemiphoto)
    _panel_f(ax_f, cfg, plots_dir)

    # Panel labels
    pu.add_panel_label(ax_a, "a", cfg)
    pu.add_panel_label(ax_b, "b", cfg)
    pu.add_panel_label(ax_c, "c", cfg)
    pu.add_panel_label(ax_d, "d", cfg)
    # For 3D axes, panel label placement is via text2D
    typo = cfg.get("typography", {})
    ax_e_pad.text2D(
        -0.08, 1.05, "e",
        transform=ax_e_pad.transAxes,
        fontsize=typo.get("panel_label_size", 8),
        fontweight=typo.get("panel_label_weight", "bold"),
        va="bottom", ha="right",
    )
    pu.add_panel_label(ax_f, "f", cfg)

    filename = f6.get("filename", "fig6_data_acquisition")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Figure 6 complete (all 6 panels).")
