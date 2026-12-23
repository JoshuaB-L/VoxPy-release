"""
Figure 1: Crown Layer Comparison -- WAD, PAD, LAD density boards.

Panel a: Crown Layer Comparison - Wood Area (WAD)
    4 columns (AmapVox_TLS, AmapVox_ALS, VoxLAD_TLS, VoxPy_TLS)
    2 rows per column (Whole Crown XY, Vertical Slice ZX)

Panel b: Crown Layer Comparison - Plant Area (PAD) -- same layout

Panel c: Crown Layer Comparison - Leaf Area (LAD)
    2 columns (VoxLAD_TLS, VoxPy_TLS -- only models with LAD)

SSIM vertical profile is now Extended Data Figure 1 (fig_ed1_ssim.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim

import plot_utils as pu


def _fp(size: float) -> Dict[str, Any]:
    """Return font kwargs dict with the given size.

    Typography is configured globally via plot_utils.setup_typography(),
    so this helper simply passes the fontsize parameter.
    """
    return {"fontsize": size}


# ── Voxel size constants ─────────────────────────────────────────────
VOXEL_SIZE = 0.25
VOXEL_VOLUME = VOXEL_SIZE ** 3
CELL_AREA = VOXEL_SIZE ** 2


# ── Data Loading ─────────────────────────────────────────────────────

def _load_amapvox_csv(path: str | Path, density_col: str) -> pd.DataFrame:
    """Load AmapVox CSV (x, y, z, density_col).

    Returns DataFrame with columns [x, y, z, density].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"AmapVox file not found: {path}")
    df = pd.read_csv(path)
    df = df.rename(columns={density_col: "density"})
    return df[["x", "y", "z", "density"]].copy()


def _load_voxlad_file(path: str | Path) -> pd.DataFrame:
    """Load VoxLAD space-delimited file.

    Format: x y z lad_1 pct_1 lad_2 pct_2 lad_3 pct_3 best_scan
    Density is taken from the best_scan column.
    Coordinates are shifted by +half_voxel to convert from bottom-edge
    to voxel-centre.

    Returns DataFrame with columns [x, y, z, density].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"VoxLAD file not found: {path}")

    data = np.loadtxt(path)
    x = data[:, 0].copy()
    y = data[:, 1].copy()
    z = data[:, 2].copy()
    best_scan = data[:, 9].astype(int)

    # Extract density from the best scan column
    density = np.zeros(len(data))
    for bs in [1, 2, 3]:
        mask = best_scan == bs
        col_idx = 3 + (bs - 1) * 2  # lad_1=3, lad_2=5, lad_3=7
        density[mask] = data[mask, col_idx]

    # Shift coordinates from bottom-edge to voxel centre
    half = VOXEL_SIZE / 2.0
    x += half
    y += half
    z += half

    return pd.DataFrame({"x": x, "y": y, "z": z, "density": density})


def _load_voxpy_density(path: str | Path, density_type: str) -> pd.DataFrame:
    """Load VoxPy combined density CSV, filtered by density_type.

    Returns DataFrame with columns [x, y, z, density].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"VoxPy file not found: {path}")
    df = pd.read_csv(path)
    sub = df[df["density_type"] == density_type].copy()
    sub = sub.rename(columns={"density_value": "density"})
    return sub[["x", "y", "z", "density"]].copy()


# ── Coordinate Normalisation ─────────────────────────────────────────

def _detect_grid_origin(df: pd.DataFrame) -> Tuple[float, float, float]:
    """Detect the grid origin of a model's coordinate system.

    Each model has its coordinates on a regular 0.25m grid, but the
    grid may be offset (e.g. VoxPy at centres: -3.125, -2.875, ...
    vs VoxLAD at edges: -3.00, -2.75, ...).  We find the fractional
    offset within one voxel so we can snap correctly.

    Returns (x_origin, y_origin, z_origin) — the lowest grid-aligned
    coordinate for each axis.
    """
    if len(df) == 0:
        return 0.0, 0.0, 0.0

    def _axis_origin(vals: np.ndarray) -> float:
        unique = np.sort(np.unique(vals))
        if len(unique) < 2:
            return float(unique[0]) if len(unique) == 1 else 0.0
        # The grid spacing should be VOXEL_SIZE; the origin is
        # the minimum value snapped to the model's own grid
        return float(unique[0])

    return _axis_origin(df["x"].values), _axis_origin(df["y"].values), _axis_origin(df["z"].values)


def _shift_to_local(df: pd.DataFrame) -> Tuple[pd.DataFrame, float, float, float]:
    """Shift model coordinates so the spatial extent starts near 0.

    Uses the model's own grid origin (NOT rounded to 0.25m) so that
    voxel centres remain on their native grid and don't collapse
    when two adjacent voxels round to the same 0.25m boundary.

    Returns (shifted_df, x_offset, y_offset, z_offset).
    """
    df = df.copy()
    if len(df) == 0:
        return df, 0.0, 0.0, 0.0

    x_min = float(df["x"].min())
    y_min = float(df["y"].min())
    z_min = float(df["z"].min())
    df["x"] = df["x"] - x_min
    df["y"] = df["y"] - y_min
    df["z"] = df["z"] - z_min
    return df, x_min, y_min, z_min


def _compute_shared_local_bounds(
    models: List[Tuple[str, pd.DataFrame]],
    z_percentile: float = 99.5,
) -> Tuple[float, float, float, float, float, float]:
    """Compute shared x/y/z max bounds from locally-shifted models.

    All models should already be shifted to local coordinates (min~0).
    Uses percentile-based z_max to exclude outlier voxels that would
    stretch the vertical axis (e.g. a single AMAPVox voxel at 10m
    when the canopy ends at 7.5m).

    Returns (0, x_max, 0, y_max, 0, z_max).
    """
    x_maxs, y_maxs = [], []
    all_z = []
    for _name, df in models:
        if len(df) > 0:
            x_maxs.append(float(df["x"].max()))
            y_maxs.append(float(df["y"].max()))
            all_z.append(df["z"].values)

    if not x_maxs:
        return 0.0, 1.0, 0.0, 1.0, 0.0, 1.0

    z_combined = np.concatenate(all_z) if all_z else np.array([1.0])
    z_max = float(np.percentile(z_combined, z_percentile))
    # Round up to nearest voxel boundary
    z_max = np.ceil(z_max / VOXEL_SIZE) * VOXEL_SIZE

    return (
        0.0, float(max(x_maxs)),
        0.0, float(max(y_maxs)),
        0.0, float(z_max),
    )


# ── Crown Layer Processing ───────────────────────────────────────────

def _compute_whole_crown_xy(
    df: pd.DataFrame,
    crown_base_z: float,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    grid_step: float = VOXEL_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute whole-crown XY horizontal projection (area index per column).

    Filter to z > crown_base_z, sum density over z, convert to area index
    (m²/m²) per ground cell.  Uses the model's own grid positions (not
    re-snapped to a fixed 0.25m grid) to avoid collapsing adjacent voxels
    when the model's grid is offset (e.g. VoxPy voxel centres).

    Returns (x_vals, y_vals, area_index_grid).
    """
    sub = df[df["z"] > crown_base_z].copy()
    if len(sub) == 0:
        return np.array([]), np.array([]), np.array([[]])

    # Use the model's OWN unique grid positions (preserves native grid)
    x_vals = np.sort(sub["x"].unique())
    y_vals = np.sort(sub["y"].unique())

    # Sum density across all z for each (x, y) column
    grouped = sub.groupby(["x", "y"])["density"].sum().reset_index()

    # Convert density sum to area index: AI = sum(density) * voxel_size
    # This gives m²/m² (area per unit ground area) per column
    grouped["area_index"] = grouped["density"] * grid_step

    area_grid = np.full((len(y_vals), len(x_vals)), np.nan)

    # Fast assignment using searchsorted
    xg = grouped["x"].values
    yg = grouped["y"].values
    xi = np.searchsorted(x_vals, xg)
    yi = np.searchsorted(y_vals, yg)
    xi = np.clip(xi, 0, len(x_vals) - 1)
    yi = np.clip(yi, 0, len(y_vals) - 1)
    tol = grid_step / 2.0
    valid = (np.abs(x_vals[xi] - xg) < tol) & (np.abs(y_vals[yi] - yg) < tol)
    area_grid[yi[valid], xi[valid]] = grouped["area_index"].values[valid]

    return x_vals, y_vals, area_grid


def _compute_vertical_slice(
    df: pd.DataFrame,
    y_centre: float,
    x_range: Tuple[float, float],
    z_range: Tuple[float, float],
    y_width: float = 0.5,
    grid_step: float = VOXEL_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vertical slice (ZX cross-section) at given y_centre.

    Filter voxels where |y - y_centre| < y_width, then compute mean
    density for each (z, x) cell.  Converts density to area index
    (m²/m²) for consistent units with XY slices.

    Returns (x_vals, z_vals, area_index_grid).
    """
    sub = df[np.abs(df["y"] - y_centre) < y_width].copy()
    if len(sub) == 0:
        return np.array([]), np.array([]), np.array([[]])

    # Use model's own unique grid positions
    x_vals = np.sort(sub["x"].unique())
    z_vals = np.sort(sub["z"].unique())

    # Mean density per (z, x) cell, then convert to area index
    grouped = sub.groupby(["z", "x"])["density"].mean().reset_index()
    grouped["area_index"] = grouped["density"] * grid_step

    ai_grid = np.full((len(z_vals), len(x_vals)), np.nan)

    xg = grouped["x"].values
    zg = grouped["z"].values
    xi = np.searchsorted(x_vals, xg)
    zi = np.searchsorted(z_vals, zg)
    xi = np.clip(xi, 0, len(x_vals) - 1)
    zi = np.clip(zi, 0, len(z_vals) - 1)
    tol = grid_step / 2.0
    valid = (np.abs(x_vals[xi] - xg) < tol) & (np.abs(z_vals[zi] - zg) < tol)
    ai_grid[zi[valid], xi[valid]] = grouped["area_index"].values[valid]

    return x_vals, z_vals, ai_grid


# ── SSIM Computation ─────────────────────────────────────────────────

def _build_3d_grid(
    df: pd.DataFrame,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    z_vals: np.ndarray,
    grid_step: float = VOXEL_SIZE,
) -> np.ndarray:
    """Build a 3D density grid from voxel data on a shared coordinate grid.

    Uses vectorized nearest-index lookup for speed.

    Returns 3D array with shape (nz, ny, nx).
    """
    grid = np.zeros((len(z_vals), len(y_vals), len(x_vals)))

    xr = np.round(df["x"].values / grid_step) * grid_step
    yr = np.round(df["y"].values / grid_step) * grid_step
    zr = np.round(df["z"].values / grid_step) * grid_step
    densities = df["density"].values

    xi = np.searchsorted(x_vals, xr, side="left")
    yi = np.searchsorted(y_vals, yr, side="left")
    zi = np.searchsorted(z_vals, zr, side="left")

    xi = np.clip(xi, 0, len(x_vals) - 1)
    yi = np.clip(yi, 0, len(y_vals) - 1)
    zi = np.clip(zi, 0, len(z_vals) - 1)

    tol = grid_step / 2.0
    valid = (
        (np.abs(x_vals[xi] - xr) < tol)
        & (np.abs(y_vals[yi] - yr) < tol)
        & (np.abs(z_vals[zi] - zr) < tol)
    )

    grid[zi[valid], yi[valid], xi[valid]] = densities[valid]

    return grid


def _compute_ssim_profile(
    grid_a: np.ndarray,
    grid_b: np.ndarray,
    z_vals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float,
           np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-slice 2D SSIM with component decomposition.

    Normalises both grids to [0, 1] before computation so that SSIM
    measures structural similarity rather than absolute magnitude match.
    Also computes the three SSIM components per slice:
      L (luminance) — mean intensity agreement
      C (contrast)  — standard deviation agreement
      S (structure) — normalised cross-correlation

    Returns:
        (z_valid, ssim_per_slice, ssim_3d, mean_ssim,
         luminance, contrast, structure)
    """
    # Normalise both grids to [0, 1] range — removes magnitude bias
    global_max = max(grid_a.max(), grid_b.max())
    if global_max > 1e-10:
        ga = grid_a / global_max
        gb = grid_b / global_max
    else:
        ga = grid_a.copy()
        gb = grid_b.copy()

    nz = ga.shape[0]
    ssim_vals = []
    lum_vals = []
    con_vals = []
    str_vals = []
    z_valid = []

    # Wang et al. (2004) constants
    c1 = (0.01 * 1.0) ** 2   # data_range = 1.0 after normalisation
    c2 = (0.03 * 1.0) ** 2
    c3 = c2 / 2.0

    for zi in range(nz):
        sa = ga[zi]
        sb = gb[zi]
        # Only compute where at least one model has data
        if sa.max() > 0 or sb.max() > 0:
            min_dim = min(sa.shape)
            win = min(7, min_dim)
            if win < 3:
                win = 3
            if win % 2 == 0:
                win -= 1
            if min_dim < win:
                py = max(0, win - sa.shape[0])
                px = max(0, win - sa.shape[1])
                sa = np.pad(sa, ((0, py), (0, px)))
                sb = np.pad(sb, ((0, py), (0, px)))
            try:
                s = ssim(sa, sb, data_range=1.0, win_size=win)
                ssim_vals.append(s)
                z_valid.append(z_vals[zi])

                # Component decomposition (slice-level)
                mu_a = sa.mean()
                mu_b = sb.mean()
                sig_a = sa.std()
                sig_b = sb.std()
                sig_ab = np.mean((sa - mu_a) * (sb - mu_b))
                L = (2 * mu_a * mu_b + c1) / (mu_a**2 + mu_b**2 + c1)
                C = (2 * sig_a * sig_b + c2) / (sig_a**2 + sig_b**2 + c2)
                S = (sig_ab + c3) / (sig_a * sig_b + c3) if (sig_a * sig_b) > 1e-12 else 1.0
                lum_vals.append(L)
                con_vals.append(C)
                str_vals.append(S)
            except Exception:
                pass

    z_valid = np.array(z_valid)
    ssim_vals = np.array(ssim_vals)
    lum_vals = np.array(lum_vals)
    con_vals = np.array(con_vals)
    str_vals = np.array(str_vals)

    # 3D SSIM (also normalised)
    min_dim_3d = min(ga.shape)
    win_3d = min(7, min_dim_3d)
    if win_3d < 3:
        win_3d = 3
    if win_3d % 2 == 0:
        win_3d -= 1
    try:
        ssim_3d = ssim(ga, gb, data_range=1.0,
                       win_size=win_3d, channel_axis=None)
    except Exception:
        ssim_3d = np.nan

    mean_ssim = float(np.nanmean(ssim_vals)) if len(ssim_vals) > 0 else np.nan

    return z_valid, ssim_vals, ssim_3d, mean_ssim, lum_vals, con_vals, str_vals


# ── Plotting Helpers ─────────────────────────────────────────────────

def _plot_xy_panel(
    ax: matplotlib.axes.Axes,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    area_grid: np.ndarray,
    y_slice: float,
    vmin: float,
    vmax: float,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    title: str = "",
    show_ylabel: bool = False,
    cmap: str = "plasma",
) -> Optional[matplotlib.image.AxesImage]:
    """Plot whole-crown XY projection with slice indicator line."""
    if len(x_vals) == 0 or len(y_vals) == 0:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", **_fp(7))
        ax.set_title(title, **_fp(7))
        return None

    half = VOXEL_SIZE / 2.0
    im = ax.imshow(
        area_grid,
        extent=[x_vals[0] - half, x_vals[-1] + half,
                y_vals[0] - half, y_vals[-1] + half],
        origin="lower",
        aspect="equal",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    # Vertical slice indicator line — bold, visible against plasma colormap
    ax.axhline(y=y_slice, color="white", linestyle="--", linewidth=1.4,
               alpha=0.9, zorder=10)
    ax.axhline(y=y_slice, color="#2C3E50", linestyle="--", linewidth=0.7,
               alpha=0.8, zorder=11)

    # Enforce shared limits
    ax.set_xlim(xlim[0] - half, xlim[1] + half)
    ax.set_ylim(ylim[0] - half, ylim[1] + half)

    ax.set_title(title, **_fp(7), pad=3)
    ax.tick_params(labelsize=7, length=3, width=0.5)
    # Ticks at integer intervals for cleaner display
    import matplotlib.ticker as mticker
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=5))

    return im


def _plot_zx_panel(
    ax: matplotlib.axes.Axes,
    x_vals: np.ndarray,
    z_vals: np.ndarray,
    density_grid: np.ndarray,
    vmin: float,
    vmax: float,
    xlim: Tuple[float, float],
    zlim: Tuple[float, float],
    show_ylabel: bool = False,
    cmap: str = "plasma",
) -> Optional[matplotlib.image.AxesImage]:
    """Plot vertical slice (ZX cross-section) with square voxels."""
    if len(x_vals) == 0 or len(z_vals) == 0:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", **_fp(7))
        return None

    half = VOXEL_SIZE / 2.0
    im = ax.imshow(
        density_grid,
        extent=[x_vals[0] - half, x_vals[-1] + half,
                z_vals[0] - half, z_vals[-1] + half],
        origin="lower",
        aspect="equal",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    # Enforce shared limits
    ax.set_xlim(xlim[0] - half, xlim[1] + half)
    ax.set_ylim(zlim[0] - half, zlim[1] + half)

    ax.set_xlabel("x (m)", **_fp(7))
    if show_ylabel:
        ax.set_ylabel("z (m)", **_fp(7))
    # More height tick increments (every 1-2m)
    import matplotlib.ticker as mticker
    ax.tick_params(labelsize=7, length=3, width=0.5)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=5))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2.0))

    return im


def _plot_density_panel(
    fig: plt.Figure,
    gs: gridspec.SubplotSpec,
    models_xy: list,
    models_zx: list,
    ncols: int,
    xy_vmin: float,
    xy_vmax: float,
    zx_vmin: float,
    zx_vmax: float,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    zlim: Tuple[float, float],
    panel_label: str,
    panel_title: str,
    density_type_short: str,
    cfg: Dict[str, Any],
    cmap: str = "plasma",
) -> None:
    """Plot a full density panel (XY + vertical slice rows) with colorbars."""
    # Compute height ratio so vertical slices have correct proportions
    # XY has y-extent, ZX has z-extent
    y_extent = ylim[1] - ylim[0]
    z_extent = zlim[1] - zlim[0]
    if y_extent < 0.01:
        y_extent = 1.0
    if z_extent < 0.01:
        z_extent = 1.0

    inner_gs = gridspec.GridSpecFromSubplotSpec(
        2, ncols + 1,  # +1 for colorbar column
        subplot_spec=gs,
        width_ratios=[1] * ncols + [0.06],
        height_ratios=[y_extent, z_extent],
        hspace=0.65,
        wspace=0.30,
    )

    axes_xy = []
    axes_zx = []
    last_im_xy = None
    last_im_zx = None

    for col_i in range(ncols):
        name_xy, x_v, y_v, area_g, y_sl, tot_area = models_xy[col_i]
        name_zx, x_s, z_s, dens_g = models_zx[col_i]

        # Build title with area index + total area
        ai_abbr = {"WAD": "WAI", "PAD": "PAI", "LAD": "LAI"}.get(
            density_type_short, "AI"
        )
        ta_abbr = {"WAD": "WA", "PAD": "PA", "LAD": "LA"}.get(
            density_type_short, "A"
        )
        # Compute mean area index from the grid
        valid = area_g[np.isfinite(area_g)]
        mean_ai = float(np.mean(valid)) if len(valid) > 0 else 0.0
        xy_title = (
            f"{name_xy}\n"
            f"{ai_abbr}: {mean_ai:.2f}  |  "
            f"{ta_abbr}: {tot_area:.1f} m\u00b2"
        )

        # Whole Crown (XY)
        ax_xy = fig.add_subplot(inner_gs[0, col_i])
        axes_xy.append(ax_xy)
        im = _plot_xy_panel(
            ax_xy, x_v, y_v, area_g, y_sl,
            xy_vmin, xy_vmax,
            xlim=xlim, ylim=ylim,
            title=xy_title,
            show_ylabel=(col_i == 0),
            cmap=cmap,
        )
        if im is not None:
            last_im_xy = im

        # Remove x-axis label and tick labels from XY row (only on ZX below)
        ax_xy.set_xlabel("")
        ax_xy.tick_params(axis="x", labelbottom=False)

        if col_i == 0:
            ax_xy.set_ylabel("y (m)", **_fp(7))
            ax_xy.annotate(
                "Whole Crown", xy=(-0.55, 0.5),
                xycoords="axes fraction",
                **_fp(7), ha="center", va="center", rotation=90,
                fontstyle="italic",
            )

        # Vertical Slice (ZX)
        ax_zx = fig.add_subplot(inner_gs[1, col_i])
        axes_zx.append(ax_zx)
        im_zx = _plot_zx_panel(
            ax_zx, x_s, z_s, dens_g,
            zx_vmin, zx_vmax,
            xlim=xlim, zlim=zlim,
            show_ylabel=(col_i == 0),
            cmap=cmap,
        )
        if im_zx is not None:
            last_im_zx = im_zx

        if col_i == 0:
            ax_zx.annotate(
                "Vertical Slice", xy=(-0.55, 0.5),
                xycoords="axes fraction",
                **_fp(7), ha="center", va="center", rotation=90,
                fontstyle="italic",
            )

    # Two separate colorbars: one for XY (Area), one for ZX (Density)
    # Split the colorbar column into two sub-axes
    cbar_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=inner_gs[:, ncols],
        height_ratios=[y_extent, z_extent],
        hspace=0.55,
    )

    if last_im_xy is not None:
        cbar_ax_xy = fig.add_subplot(cbar_gs[0])
        cbar_xy = fig.colorbar(last_im_xy, cax=cbar_ax_xy)
        cbar_xy.set_label("Area Index\n(m\u00b2/m\u00b2)", **_fp(7))
        cbar_xy.ax.tick_params(labelsize=7)

    if last_im_zx is not None:
        cbar_ax_zx = fig.add_subplot(cbar_gs[1])
        cbar_zx = fig.colorbar(last_im_zx, cax=cbar_ax_zx)
        cbar_zx.set_label("Area Index\n(m\u00b2/m\u00b2)", **_fp(7))
        cbar_zx.ax.tick_params(labelsize=7)

    # Panel label (bold lowercase letter)
    pu.add_panel_label(
        axes_xy[0], panel_label,
        cfg, x=-0.6, y=1.15,
    )

    # Panel supertitle
    pos_first = axes_xy[0].get_position()
    pos_last = axes_xy[-1].get_position()
    mid_x = (pos_first.x0 + pos_last.x1) / 2
    fig.text(
        mid_x, pos_first.y1 + 0.02,
        panel_title,
        **_fp(9), ha="center", va="bottom", fontweight="bold",
    )


# ── Main Generate Function ───────────────────────────────────────────

def generate(cfg: Dict[str, Any]) -> None:
    """Generate Figure 1: Crown Layer Comparison and save."""
    fig1_cfg = cfg.get("figure1_crown", cfg.get("figure1", {}))
    if not fig1_cfg.get("enabled", True):
        print("Figure 1 Crown Layers disabled in config -- skipping.")
        return

    print("\n-- Figure 1: Crown Layer Comparison --")

    pu.setup_typography(cfg)

    crown_base_offset = fig1_cfg.get("crown_base_height", 0.7)
    cmap = fig1_cfg.get("density_cmap", "plasma")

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

    # ── Load all datasets ─────────────────────────────────────────────
    print("  Loading data...")

    # AmapVox TLS
    amapvox_tls_pad = _load_amapvox_csv(
        cal_dir / "amapvox" / "amapvox_tls_merged_pad_unfiltered_transect.csv",
        "pad",
    )
    amapvox_tls_wad = _load_amapvox_csv(
        cal_dir / "amapvox" / "amapvox_tls_merged_wad_unfiltered_transect.csv",
        "wad",
    )

    # AmapVox ALS
    amapvox_als_pad = _load_amapvox_csv(
        cal_dir / "amapvox" / "amapvox_pad_uls_transect.csv",
        "pad",
    )
    amapvox_als_wad = _load_amapvox_csv(
        cal_dir / "amapvox" / "amapvox_uls_britz_oak_leaf_off_000.csv",
        "wad",
    )

    # VoxLAD TLS
    voxlad_tls_pad = _load_voxlad_file(
        cal_dir / "voxlad"
        / "voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_pad_transect.txt",
    )
    voxlad_tls_wad = _load_voxlad_file(
        cal_dir / "voxlad"
        / "voxlad_tls_britz_oak_leaf_off_wad_g_erecto_transect.txt",
    )
    voxlad_tls_lad = _load_voxlad_file(
        cal_dir / "voxlad"
        / "voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_lad_transect.txt",
    )

    # VoxPy TLS -- from NEW calibrated data (Issue 6)
    voxpy_tls_pad = _load_voxpy_density(voxpy_path, "PAD")
    voxpy_tls_wad = _load_voxpy_density(voxpy_path, "WAD")
    voxpy_tls_lad = _load_voxpy_density(voxpy_path, "LAD")

    # Filter out zero, negative, and NaN densities
    all_dfs = [
        amapvox_tls_pad, amapvox_tls_wad, amapvox_als_pad,
        amapvox_als_wad, voxlad_tls_pad, voxlad_tls_wad,
        voxlad_tls_lad, voxpy_tls_pad, voxpy_tls_wad, voxpy_tls_lad,
    ]
    for df in all_dfs:
        bad = df["density"].isna() | (df["density"] <= 0)
        df.drop(df[bad].index, inplace=True)

    print(f"    AmapVox TLS PAD: {len(amapvox_tls_pad)} voxels")
    print(f"    AmapVox TLS WAD: {len(amapvox_tls_wad)} voxels")
    print(f"    AmapVox ALS PAD: {len(amapvox_als_pad)} voxels")
    print(f"    AmapVox ALS WAD: {len(amapvox_als_wad)} voxels")
    print(f"    VoxLAD TLS PAD:  {len(voxlad_tls_pad)} voxels")
    print(f"    VoxLAD TLS WAD:  {len(voxlad_tls_wad)} voxels")
    print(f"    VoxLAD TLS LAD:  {len(voxlad_tls_lad)} voxels")
    print(f"    VoxPy TLS PAD:   {len(voxpy_tls_pad)} voxels")
    print(f"    VoxPy TLS WAD:   {len(voxpy_tls_wad)} voxels")
    print(f"    VoxPy TLS LAD:   {len(voxpy_tls_lad)} voxels")

    # ── Shift each model to local coordinates ─────────────────────────
    # Issue 2: AMAPVox WAD is in a different coordinate system than
    # PAD/LAD data.  By shifting each model to local coordinates
    # (x_min, y_min, z_min = 0), all models become comparable regardless
    # of their original coordinate system.

    amapvox_tls_wad, *_ = _shift_to_local(amapvox_tls_wad)
    amapvox_als_wad, *_ = _shift_to_local(amapvox_als_wad)
    voxlad_tls_wad, *_ = _shift_to_local(voxlad_tls_wad)
    voxpy_tls_wad, *_ = _shift_to_local(voxpy_tls_wad)

    amapvox_tls_pad, *_ = _shift_to_local(amapvox_tls_pad)
    amapvox_als_pad, *_ = _shift_to_local(amapvox_als_pad)
    voxlad_tls_pad, *_ = _shift_to_local(voxlad_tls_pad)
    voxpy_tls_pad, *_ = _shift_to_local(voxpy_tls_pad)

    # LAD: keep VoxLAD and VoxPy in their original coords for SSIM,
    # but also create shifted copies for the display panel
    voxlad_tls_lad_orig = voxlad_tls_lad.copy()
    voxpy_tls_lad_orig = voxpy_tls_lad.copy()
    voxlad_tls_lad, *_ = _shift_to_local(voxlad_tls_lad)
    voxpy_tls_lad, *_ = _shift_to_local(voxpy_tls_lad)

    # ── Define model groups per panel ─────────────────────────────────
    wad_models = [
        ("AmapVox TLS", amapvox_tls_wad),
        ("AmapVox ALS", amapvox_als_wad),
        ("VoxLAD TLS", voxlad_tls_wad),
        ("VoxPy TLS", voxpy_tls_wad),
    ]
    pad_models = [
        ("AmapVox TLS", amapvox_tls_pad),
        ("AmapVox ALS", amapvox_als_pad),
        ("VoxLAD TLS", voxlad_tls_pad),
        ("VoxPy TLS", voxpy_tls_pad),
    ]
    lad_models = [
        ("VoxLAD TLS", voxlad_tls_lad),
        ("VoxPy TLS", voxpy_tls_lad),
    ]

    # ── Compute shared bounds per panel ───────────────────────────────
    print("  Computing bounds and crown layers...")

    wad_bounds = _compute_shared_local_bounds(wad_models)
    pad_bounds = _compute_shared_local_bounds(pad_models)
    lad_bounds = _compute_shared_local_bounds(lad_models)

    # Use a GLOBAL z_max across all panels so vertical heights match
    global_z_max = max(wad_bounds[5], pad_bounds[5], lad_bounds[5])
    wad_bounds = (*wad_bounds[:4], wad_bounds[4], global_z_max)
    pad_bounds = (*pad_bounds[:4], pad_bounds[4], global_z_max)
    lad_bounds = (*lad_bounds[:4], lad_bounds[4], global_z_max)

    print(f"    WAD bounds: x=[{wad_bounds[0]:.2f}, {wad_bounds[1]:.2f}], "
          f"y=[{wad_bounds[2]:.2f}, {wad_bounds[3]:.2f}], "
          f"z=[{wad_bounds[4]:.2f}, {wad_bounds[5]:.2f}]")
    print(f"    PAD bounds: x=[{pad_bounds[0]:.2f}, {pad_bounds[1]:.2f}], "
          f"y=[{pad_bounds[2]:.2f}, {pad_bounds[3]:.2f}], "
          f"z=[{pad_bounds[4]:.2f}, {pad_bounds[5]:.2f}]")
    print(f"    LAD bounds: x=[{lad_bounds[0]:.2f}, {lad_bounds[1]:.2f}], "
          f"y=[{lad_bounds[2]:.2f}, {lad_bounds[3]:.2f}], "
          f"z=[{lad_bounds[4]:.2f}, {lad_bounds[5]:.2f}]")
    print(f"    Global z_max: {global_z_max:.2f} m")

    # ── Compute crown layers for all models ───────────────────────────

    def _process_model_group(
        models: List[Tuple[str, pd.DataFrame]],
        bounds: Tuple[float, float, float, float, float, float],
        crown_base_offset: float,
    ):
        """Process models: compute XY and ZX data, shared colour limits."""
        x_range = (bounds[0], bounds[1])
        y_range = (bounds[2], bounds[3])
        z_range = (bounds[4], bounds[5])

        xy_results = []
        zx_results = []
        all_areas = []
        all_densities = []

        # Crown base from local z (z starts at 0)
        crown_base_z = crown_base_offset

        # y_mid from shared bounds
        y_mid = (y_range[0] + y_range[1]) / 2.0

        for name, df in models:
            if len(df) == 0:
                xy_results.append(
                    (name, np.array([]), np.array([]),
                     np.array([[]]), y_mid, 0.0)
                )
                zx_results.append(
                    (name, np.array([]), np.array([]),
                     np.array([[]]))
                )
                continue

            # Whole crown XY with shared grid
            x_vals, y_vals, area_grid = _compute_whole_crown_xy(
                df, crown_base_z, x_range, y_range
            )

            if len(x_vals) > 0:
                valid_areas = area_grid[np.isfinite(area_grid)]
                if len(valid_areas) > 0:
                    all_areas.append(valid_areas)
                total_area = float(np.nansum(area_grid) * CELL_AREA)
            else:
                total_area = 0.0

            xy_results.append(
                (name, x_vals, y_vals, area_grid, y_mid, total_area)
            )

            # Vertical slice with shared grid
            x_s, z_s, dens_grid = _compute_vertical_slice(
                df, y_mid, x_range, z_range
            )
            if len(x_s) > 0:
                valid_dens = dens_grid[np.isfinite(dens_grid)]
                if len(valid_dens) > 0:
                    all_densities.append(valid_dens)

            zx_results.append((name, x_s, z_s, dens_grid))

        # Shared colour limits using 95th percentile (Issue 3)
        if all_areas:
            combined = np.concatenate(all_areas)
            xy_vmax = float(np.nanpercentile(combined, 95))
        else:
            xy_vmax = 1.0

        if all_densities:
            combined = np.concatenate(all_densities)
            zx_vmax = float(np.nanpercentile(combined, 95))
        else:
            zx_vmax = 1.0

        return xy_results, zx_results, 0.0, xy_vmax, 0.0, zx_vmax

    wad_xy, wad_zx, wad_xy_vmin, wad_xy_vmax, wad_zx_vmin, wad_zx_vmax = (
        _process_model_group(wad_models, wad_bounds, crown_base_offset)
    )
    pad_xy, pad_zx, pad_xy_vmin, pad_xy_vmax, pad_zx_vmin, pad_zx_vmax = (
        _process_model_group(pad_models, pad_bounds, crown_base_offset)
    )
    lad_xy, lad_zx, lad_xy_vmin, lad_xy_vmax, lad_zx_vmin, lad_zx_vmax = (
        _process_model_group(lad_models, lad_bounds, crown_base_offset)
    )

    # ── SSIM computation ──────────────────────────────────────────────
    print("  Computing SSIM (VoxLAD vs VoxPy LAD)...")

    # Use ORIGINAL (un-shifted) LAD data for SSIM so the spatial
    # correspondence is preserved between VoxLAD and VoxPy
    all_x = np.concatenate([voxlad_tls_lad_orig["x"].values,
                            voxpy_tls_lad_orig["x"].values])
    all_y = np.concatenate([voxlad_tls_lad_orig["y"].values,
                            voxpy_tls_lad_orig["y"].values])
    all_z = np.concatenate([voxlad_tls_lad_orig["z"].values,
                            voxpy_tls_lad_orig["z"].values])

    x_grid = np.sort(np.unique(
        np.round(all_x / VOXEL_SIZE) * VOXEL_SIZE
    ))
    y_grid = np.sort(np.unique(
        np.round(all_y / VOXEL_SIZE) * VOXEL_SIZE
    ))
    z_grid = np.sort(np.unique(
        np.round(all_z / VOXEL_SIZE) * VOXEL_SIZE
    ))

    grid_voxlad = _build_3d_grid(voxlad_tls_lad_orig, x_grid, y_grid, z_grid)
    grid_voxpy = _build_3d_grid(voxpy_tls_lad_orig, x_grid, y_grid, z_grid)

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

    figsize_mm = fig1_cfg.get("figsize_mm", [190, 300])
    fig_w = pu.mm_to_inches(figsize_mm[0])
    fig_h = pu.mm_to_inches(figsize_mm[1])
    fig = plt.figure(figsize=(fig_w, fig_h))

    # Outer gridspec: 3 rows with extra spacing for titles
    outer_gs = gridspec.GridSpec(
        3, 1,
        figure=fig,
        height_ratios=[1, 1, 1],
        hspace=0.55,
    )

    # Shared local-coordinate xlim, ylim, zlim per panel
    wad_xlim = (wad_bounds[0], wad_bounds[1])
    wad_ylim = (wad_bounds[2], wad_bounds[3])
    wad_zlim = (wad_bounds[4], wad_bounds[5])

    pad_xlim = (pad_bounds[0], pad_bounds[1])
    pad_ylim = (pad_bounds[2], pad_bounds[3])
    pad_zlim = (pad_bounds[4], pad_bounds[5])

    lad_xlim = (lad_bounds[0], lad_bounds[1])
    lad_ylim = (lad_bounds[2], lad_bounds[3])
    lad_zlim = (lad_bounds[4], lad_bounds[5])

    # ── Panel (a): WAD ────────────────────────────────────────────────
    _plot_density_panel(
        fig, outer_gs[0],
        wad_xy, wad_zx, ncols=4,
        xy_vmin=wad_xy_vmin, xy_vmax=wad_xy_vmax,
        zx_vmin=wad_zx_vmin, zx_vmax=wad_zx_vmax,
        xlim=wad_xlim, ylim=wad_ylim, zlim=wad_zlim,
        panel_label="a",
        panel_title="Crown Layer Comparison - Wood Area",
        density_type_short="WAD",
        cfg=cfg,
        cmap=cmap,
    )

    # ── Panel (b): PAD ────────────────────────────────────────────────
    _plot_density_panel(
        fig, outer_gs[1],
        pad_xy, pad_zx, ncols=4,
        xy_vmin=pad_xy_vmin, xy_vmax=pad_xy_vmax,
        zx_vmin=pad_zx_vmin, zx_vmax=pad_zx_vmax,
        xlim=pad_xlim, ylim=pad_ylim, zlim=pad_zlim,
        panel_label="b",
        panel_title="Crown Layer Comparison - Plant Area",
        density_type_short="PAD",
        cfg=cfg,
        cmap=cmap,
    )

    # ── Panel (c): LAD (full width of bottom row) ─────────────────────
    _plot_density_panel(
        fig, outer_gs[2],
        lad_xy, lad_zx, ncols=2,
        xy_vmin=lad_xy_vmin, xy_vmax=lad_xy_vmax,
        zx_vmin=lad_zx_vmin, zx_vmax=lad_zx_vmax,
        xlim=lad_xlim, ylim=lad_ylim, zlim=lad_zlim,
        panel_label="c",
        panel_title="Crown Layer Comparison - Leaf Area",
        density_type_short="LAD",
        cfg=cfg,
        cmap=cmap,
    )

    # ── Save ──────────────────────────────────────────────────────────
    filename = fig1_cfg.get("filename", "fig1_crown_layers")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Figure 1 Crown Layers complete.")


# ── Standalone execution ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    config_path = Path(__file__).parent / "config.yaml"
    cfg = pu.load_config(config_path)
    generate(cfg)
