"""
Computed Statistics Exporter for Manuscript Injection.

Exports key computed values from the plots pipeline as small .tex files
for injection into the manuscript via Jinja2 templates.  Each file
contains a single numeric value (no trailing newline) so that
``\\input{computed/lai_transect.tex}`` drops the number inline.

All computations reuse the same functions that drive the figures,
ensuring a single source of truth.

Values exported:
  - Transect / whole-plot / per-tree area indices (LAI, WAI, PAI)
  - Five-tier spatial comparison table values
  - SSIM values (3D, mean, per-component L/C/S)
  - Tree count and height statistics
  - Table 1 values (summary statistics)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

import data_loader as dl


# ── Output Directory ──────────────────────────────────────────────────

def _computed_dir(cfg: Dict[str, Any]) -> Path:
    """Resolve and create the manuscript/computed/ output directory.

    Uses a path relative to the plots/ directory: ../manuscript/computed/
    """
    plots_dir = Path(__file__).parent
    out = plots_dir.parent / "manuscript" / "computed"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_value(directory: Path, name: str, value: str) -> None:
    """Write a single value to a .tex file (no trailing newline)."""
    path = directory / f"{name}.tex"
    path.write_text(value)


# ── Integrated Area Index Computation (reused from fig3_dashboard) ────

def _compute_integrated_indices(
    df: pd.DataFrame,
    voxel_size: float = 0.25,
) -> Dict[str, float]:
    """Compute plot-integrated area indices.

    Sum of (density * voxel_vol) across ALL trees, divided by the
    ground area covered by unique (x, y) voxel columns.
    """
    voxel_vol = voxel_size ** 3
    cell_area = voxel_size ** 2
    result = {}
    for dtype, ai_name in [("LAD", "LAI"), ("WAD", "WAI"), ("PAD", "PAI")]:
        sub = df[df["density_type"] == dtype]
        if len(sub) == 0:
            result[ai_name] = 0.0
            continue
        total_density_vol = sub["density_value"].sum() * voxel_vol
        unique_columns = sub.groupby(["x", "y"]).ngroups
        ground_area = unique_columns * cell_area
        result[ai_name] = total_density_vol / ground_area if ground_area > 0 else 0.0
    return result


def _compute_spatial_subset_indices(
    df: pd.DataFrame,
    voxel_size: float = 0.25,
) -> Dict[str, float]:
    """Compute integrated area indices from a voxel-level DataFrame subset."""
    voxel_vol = voxel_size ** 3
    cell_area = voxel_size ** 2
    result = {}
    for dtype, ai_name in [("LAD", "LAI"), ("WAD", "WAI"), ("PAD", "PAI")]:
        sub = df[df["density_type"] == dtype]
        if len(sub) == 0:
            result[ai_name] = 0.0
            continue
        total_vol = sub["density_value"].sum() * voxel_vol
        ground = sub.groupby(["x", "y"]).ngroups * cell_area
        result[ai_name] = total_vol / ground if ground > 0 else 0.0
    return result


def _tree_means(df_sub: pd.DataFrame) -> Dict[str, float]:
    """Compute per-tree mean area indices."""
    trees = dl.aggregate_tree_metrics(df_sub)
    trees = trees[trees["lai"] > 0.01]
    return {
        "LAI": float(trees["lai"].mean()) if len(trees) else 0.0,
        "WAI": float(trees["wai"].mean()) if len(trees) else 0.0,
        "PAI": float(trees["pai"].mean()) if len(trees) else 0.0,
    }


# ── SSIM Computation (reused from fig1_crown_layers) ─────────────────

VOXEL_SIZE = 0.25


def _load_voxlad_file(path: Path) -> pd.DataFrame:
    """Load VoxLAD space-delimited file with best_scan density."""
    data = np.loadtxt(path)
    x = data[:, 0].copy()
    y = data[:, 1].copy()
    z = data[:, 2].copy()
    best_scan = data[:, 9].astype(int)

    density = np.zeros(len(data))
    for bs in [1, 2, 3]:
        mask = best_scan == bs
        col_idx = 3 + (bs - 1) * 2
        density[mask] = data[mask, col_idx]

    half = VOXEL_SIZE / 2.0
    x += half
    y += half
    z += half

    return pd.DataFrame({"x": x, "y": y, "z": z, "density": density})


def _load_voxpy_density(path: Path, density_type: str) -> pd.DataFrame:
    """Load VoxPy combined density CSV, filtered by density_type."""
    df = pd.read_csv(path)
    sub = df[df["density_type"] == density_type].copy()
    sub = sub.rename(columns={"density_value": "density"})
    return sub[["x", "y", "z", "density"]].copy()


def _build_3d_grid(
    df: pd.DataFrame,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    z_vals: np.ndarray,
    grid_step: float = VOXEL_SIZE,
) -> np.ndarray:
    """Build a 3D density grid from voxel data on a shared coordinate grid."""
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


def _compute_ssim_values(
    grid_a: np.ndarray,
    grid_b: np.ndarray,
    z_vals: np.ndarray,
) -> Dict[str, float]:
    """Compute SSIM and component values between two 3D grids.

    Returns dict with keys: ssim_3d, ssim_mean, luminance_mean,
    contrast_mean, structure_mean.
    """
    from skimage.metrics import structural_similarity as ssim

    # Normalise both grids to [0, 1]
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

    c1 = (0.01 * 1.0) ** 2
    c2 = (0.03 * 1.0) ** 2
    c3 = c2 / 2.0

    for zi in range(nz):
        sa = ga[zi]
        sb = gb[zi]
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

    # 3D SSIM
    min_dim_3d = min(ga.shape)
    win_3d = min(7, min_dim_3d)
    if win_3d < 3:
        win_3d = 3
    if win_3d % 2 == 0:
        win_3d -= 1
    try:
        ssim_3d = float(ssim(ga, gb, data_range=1.0,
                              win_size=win_3d, channel_axis=None))
    except Exception:
        ssim_3d = float("nan")

    mean_ssim = float(np.nanmean(ssim_vals)) if ssim_vals else float("nan")
    mean_lum = float(np.nanmean(lum_vals)) if lum_vals else float("nan")
    mean_con = float(np.nanmean(con_vals)) if con_vals else float("nan")
    mean_str = float(np.nanmean(str_vals)) if str_vals else float("nan")

    return {
        "ssim_3d": ssim_3d,
        "ssim_mean": mean_ssim,
        "luminance_mean": mean_lum,
        "contrast_mean": mean_con,
        "structure_mean": mean_str,
    }


# ── Main Export Function ──────────────────────────────────────────────

def export_computed_values(cfg: Dict[str, Any]) -> None:
    """Export all computed statistics to manuscript/computed/ as .tex files.

    Args:
        cfg: Full configuration dictionary (same as used by figure scripts).
    """
    print("\n-- Computed Statistics Export --")

    out = _computed_dir(cfg)
    data_cfg = cfg["data"]

    # ── Load data ─────────────────────────────────────────────────────
    print("  Loading transect and whole-plot data...")
    df_tr = dl.load_combined_density(data_cfg["transect_dir"])
    df_wp = dl.load_combined_density(data_cfg["whole_plot_dir"])

    trees_wp = dl.aggregate_tree_metrics(df_wp)
    trees_wp = trees_wp[trees_wp["lai"] > 0.01].copy()
    n_trees_wp = len(trees_wp)

    trees_tr = dl.aggregate_tree_metrics(df_tr)
    trees_tr = trees_tr[trees_tr["lai"] > 0.01].copy()
    n_trees_tr = len(trees_tr)

    # ── Integrated area indices ───────────────────────────────────────
    print("  Computing integrated area indices...")
    idx_tr = _compute_integrated_indices(df_tr)
    idx_wp = _compute_integrated_indices(df_wp)

    for ai in ["LAI", "WAI", "PAI"]:
        _write_value(out, f"{ai.lower()}_transect_integrated", f"{idx_tr[ai]:.2f}")
        _write_value(out, f"{ai.lower()}_wholeplot_integrated", f"{idx_wp[ai]:.2f}")

    # ── Per-tree mean area indices ────────────────────────────────────
    mean_tr = _tree_means(df_tr)
    mean_wp = _tree_means(df_wp)

    for ai in ["LAI", "WAI", "PAI"]:
        _write_value(out, f"{ai.lower()}_transect_tree_mean", f"{mean_tr[ai]:.2f}")
        _write_value(out, f"{ai.lower()}_wholeplot_tree_mean", f"{mean_wp[ai]:.2f}")

    # ── Five-tier spatial comparison ──────────────────────────────────
    print("  Computing five-tier spatial comparison...")
    tr_lad = df_tr[df_tr["density_type"] == "LAD"]
    tr_xmin, tr_xmax = tr_lad["x"].min(), tr_lad["x"].max()
    tr_ymin, tr_ymax = tr_lad["y"].min(), tr_lad["y"].max()
    tr_tree_ids = set(tr_lad["tree_id"].unique())

    # A. Transect (hard-cut boundary) -- already computed as idx_tr
    _write_value(out, "n_trees_transect", str(n_trees_tr))

    # B. Transect tree IDs from whole-plot (full crowns)
    df_b = df_wp[df_wp["tree_id"].isin(tr_tree_ids)]
    idx_b = _compute_spatial_subset_indices(df_b)
    n_b = df_b[df_b["density_type"] == "LAD"]["tree_id"].nunique()
    for ai in ["LAI", "WAI", "PAI"]:
        _write_value(out, f"{ai.lower()}_transect_fullcrown", f"{idx_b[ai]:.3f}")
    _write_value(out, "n_trees_transect_fullcrown", str(n_b))

    # C. Whole-plot spatially clipped to transect XY bounds
    df_c = df_wp[
        (df_wp["x"] >= tr_xmin) & (df_wp["x"] <= tr_xmax) &
        (df_wp["y"] >= tr_ymin) & (df_wp["y"] <= tr_ymax)
    ]
    idx_c = _compute_spatial_subset_indices(df_c)
    n_c = df_c[df_c["density_type"] == "LAD"]["tree_id"].nunique()
    for ai in ["LAI", "WAI", "PAI"]:
        _write_value(out, f"{ai.lower()}_wp_clipped_transect", f"{idx_c[ai]:.3f}")
    _write_value(out, "n_trees_wp_clipped_transect", str(n_c))

    # D. Full whole-plot -- already computed as idx_wp
    _write_value(out, "n_trees_wholeplot", str(n_trees_wp))

    # E. Non-transect trees only
    df_e = df_wp[~df_wp["tree_id"].isin(tr_tree_ids)]
    idx_e = _compute_spatial_subset_indices(df_e)
    n_e = df_e[df_e["density_type"] == "LAD"]["tree_id"].nunique()
    for ai in ["LAI", "WAI", "PAI"]:
        _write_value(out, f"{ai.lower()}_non_transect", f"{idx_e[ai]:.3f}")
    _write_value(out, "n_trees_non_transect", str(n_e))

    # ── Tree height demographics ──────────────────────────────────────
    print("  Computing tree height demographics...")
    h_tr = trees_tr["tree_height"]
    h_wp = trees_wp["tree_height"]
    h_b = df_b[df_b["density_type"] == "LAD"].groupby("tree_id")["tree_height"].first()
    h_e = df_e[df_e["density_type"] == "LAD"].groupby("tree_id")["tree_height"].first()

    _write_value(out, "height_transect_mean", f"{h_tr.mean():.2f}")
    _write_value(out, "height_transect_sd", f"{h_tr.std():.2f}")
    _write_value(out, "height_wholeplot_mean", f"{h_wp.mean():.2f}")
    _write_value(out, "height_wholeplot_sd", f"{h_wp.std():.2f}")
    _write_value(out, "height_transect_fullcrown_mean", f"{h_b.mean():.2f}")
    _write_value(out, "height_transect_fullcrown_sd", f"{h_b.std():.2f}")
    _write_value(out, "height_non_transect_mean", f"{h_e.mean():.2f}")
    _write_value(out, "height_non_transect_sd", f"{h_e.std():.2f}")

    # ── Table 1 summary statistics (whole-plot) ───────────────────────
    print("  Computing Table 1 summary statistics...")
    metrics = {
        "lai": "lai", "wai": "wai", "pai": "pai",
        "height": "tree_height",
        "crown_diameter": "crown_diameter",
        "dbh": "dbh",
    }

    for name, col in metrics.items():
        if col not in trees_wp.columns:
            continue
        vals = trees_wp[col].dropna()
        if col == "dbh":
            vals = vals[vals > 0.001]

        _write_value(out, f"table1_{name}_n", str(len(vals)))
        _write_value(out, f"table1_{name}_mean", f"{vals.mean():.2f}")
        _write_value(out, f"table1_{name}_sd", f"{vals.std():.2f}")
        _write_value(out, f"table1_{name}_min", f"{vals.min():.2f}")
        _write_value(out, f"table1_{name}_max", f"{vals.max():.2f}")
        cv = (vals.std() / vals.mean() * 100) if vals.mean() != 0 else 0
        _write_value(out, f"table1_{name}_cv", f"{cv:.1f}")

    # Table 1 integrated values
    for ai in ["LAI", "WAI", "PAI"]:
        _write_value(out, f"table1_{ai.lower()}_integrated", f"{idx_wp[ai]:.2f}")

    # ── Whole-plot per-tree statistics for manuscript text ─────────────
    for metric, col in [("lai", "lai"), ("wai", "wai"), ("pai", "pai")]:
        vals = trees_wp[col].dropna()
        _write_value(out, f"{metric}_wholeplot_mean_pm_sd",
                     f"{vals.mean():.2f} \\pm {vals.std():.2f}")

    # Leaf:wood ratio
    if "leaf_wood_ratio" in trees_wp.columns:
        lwr = trees_wp["leaf_wood_ratio"].dropna()
        _write_value(out, "leaf_wood_ratio_mean", f"{lwr.mean():.1f}")

    # ── SSIM values (VoxLAD TLS vs VoxPy TLS, LAD) ───────────────────
    print("  Computing SSIM values...")
    ssim_vals = _compute_ssim_export(cfg)
    if ssim_vals is not None:
        _write_value(out, "ssim_3d", f"{ssim_vals['ssim_3d']:.3f}")
        _write_value(out, "ssim_mean", f"{ssim_vals['ssim_mean']:.3f}")
        _write_value(out, "ssim_luminance", f"{ssim_vals['luminance_mean']:.3f}")
        _write_value(out, "ssim_contrast", f"{ssim_vals['contrast_mean']:.3f}")
        _write_value(out, "ssim_structure", f"{ssim_vals['structure_mean']:.3f}")
        print(f"    3D SSIM: {ssim_vals['ssim_3d']:.3f}")
        print(f"    Mean SSIM: {ssim_vals['ssim_mean']:.3f}")
        print(f"    L={ssim_vals['luminance_mean']:.3f}, "
              f"C={ssim_vals['contrast_mean']:.3f}, "
              f"S={ssim_vals['structure_mean']:.3f}")
    else:
        print("    SSIM computation skipped (data not available)")

    # ── Correlation statistics (LAI vs tree height) ───────────────────
    print("  Computing correlation statistics...")
    from scipy import stats as sp_stats
    x = trees_wp["tree_height"].values
    y = trees_wp["lai"].values
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) > 5:
        slope, intercept, r_val, p_val, se = sp_stats.linregress(x, y)
        _write_value(out, "lai_height_r", f"{r_val:.2f}")
        _write_value(out, "lai_height_r2", f"{r_val**2:.2f}")
        _write_value(out, "lai_height_p", f"{p_val:.1e}")

    # LAI vs crown diameter
    if "crown_diameter" in trees_wp.columns:
        x2 = trees_wp["crown_diameter"].values
        y2 = trees_wp["lai"].values
        mask2 = np.isfinite(x2) & np.isfinite(y2)
        x2, y2 = x2[mask2], y2[mask2]
        if len(x2) > 5:
            _, _, r2, _, _ = sp_stats.linregress(x2, y2)
            _write_value(out, "lai_crown_diameter_r", f"{r2:.2f}")

    # LAI vs crown volume
    if "crown_volume" in trees_wp.columns:
        valid_cv = trees_wp[trees_wp["crown_volume"] > 0.01]
        x3 = valid_cv["crown_volume"].values
        y3 = valid_cv["lai"].values
        mask3 = np.isfinite(x3) & np.isfinite(y3)
        x3, y3 = x3[mask3], y3[mask3]
        if len(x3) > 5:
            _, _, r3, _, _ = sp_stats.linregress(x3, y3)
            _write_value(out, "lai_crown_volume_r", f"{r3:.2f}")

    # ── Count exported files ──────────────────────────────────────────
    n_files = len(list(out.glob("*.tex")))
    print(f"  Exported {n_files} computed value files to {out}")
    print("  Statistics export complete.")


def _compute_ssim_export(cfg: Dict[str, Any]) -> Dict[str, float] | None:
    """Compute SSIM values between VoxLAD TLS and VoxPy TLS (LAD).

    Returns dict with SSIM values, or None if data files are not found.
    """
    data_cfg = cfg.get("data", {})
    cal_models_dir = data_cfg.get("calibration_models_dir")
    transect_dir = data_cfg.get("transect_dir")

    if not cal_models_dir or not transect_dir:
        return None

    cal_dir = Path(cal_models_dir)
    voxlad_path = (
        cal_dir / "voxlad"
        / "voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_lad_transect.txt"
    )
    voxpy_path = Path(transect_dir) / "all_trees_combined_density.csv"

    if not voxlad_path.exists() or not voxpy_path.exists():
        return None

    try:
        voxlad_lad = _load_voxlad_file(voxlad_path)
        voxpy_lad = _load_voxpy_density(voxpy_path, "LAD")

        # Filter zero/negative/NaN
        voxlad_lad = voxlad_lad[
            voxlad_lad["density"].notna() & (voxlad_lad["density"] > 0)
        ]
        voxpy_lad = voxpy_lad[
            voxpy_lad["density"].notna() & (voxpy_lad["density"] > 0)
        ]

        # Build shared grid
        all_x = np.concatenate([voxlad_lad["x"].values, voxpy_lad["x"].values])
        all_y = np.concatenate([voxlad_lad["y"].values, voxpy_lad["y"].values])
        all_z = np.concatenate([voxlad_lad["z"].values, voxpy_lad["z"].values])

        x_grid = np.sort(np.unique(np.round(all_x / VOXEL_SIZE) * VOXEL_SIZE))
        y_grid = np.sort(np.unique(np.round(all_y / VOXEL_SIZE) * VOXEL_SIZE))
        z_grid = np.sort(np.unique(np.round(all_z / VOXEL_SIZE) * VOXEL_SIZE))

        grid_voxlad = _build_3d_grid(voxlad_lad, x_grid, y_grid, z_grid)
        grid_voxpy = _build_3d_grid(voxpy_lad, x_grid, y_grid, z_grid)

        return _compute_ssim_values(grid_voxlad, grid_voxpy, z_grid)

    except Exception as exc:
        print(f"    SSIM computation failed: {exc}")
        return None


# ── Standalone execution ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    import plot_utils as pu

    config_path = Path(__file__).parent / "config.yaml"
    cfg = pu.load_config(config_path)
    export_computed_values(cfg)
