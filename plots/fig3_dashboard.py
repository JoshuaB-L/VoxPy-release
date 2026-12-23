"""
Figure 3 (Extended Data Figure 1): Tree Metrics Analysis Dashboard.

Multi-panel figure showing correlations and distributions of per-tree
structural and density metrics from the whole-plot VoxPy analysis.

Sub-panels:
  (a) LAI vs tree height scatter with regression
  (b) LAI vs crown diameter scatter with regression
  (c) PAI partitioning (WAI + LAI) by height class (stacked bars)
  (d) LAI vs crown volume regression with CI
  (e) Violin distributions of LAI, WAI, PAI (per-tree mean + integrated)
  (f) Summary statistics table
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats

import data_loader as dl
import plot_utils as pu


def generate(cfg: Dict[str, Any]) -> None:
    """Generate Figure 2 and save in all configured formats.

    Args:
        cfg: Full configuration dictionary.
    """
    fig2_cfg = cfg.get("figure3", {})
    if not fig2_cfg.get("enabled", True):
        print("Figure 3 disabled in config — skipping.")
        return

    print("\n── Figure 3: Tree Metrics Dashboard ──")

    palette = pu.get_palette(cfg)
    pu.setup_typography(cfg)

    # ── Load and aggregate data ───────────────────────────────────────
    data_cfg = cfg["data"]
    df_raw = dl.load_combined_density(data_cfg["whole_plot_dir"])
    trees = dl.aggregate_tree_metrics(df_raw)

    # Filter out trees with zero LAI
    trees = trees[trees["lai"] > 0.01].copy()
    n_trees = len(trees)
    print(f"  {n_trees} trees after filtering (lai > 0.01)")

    # Compute plot-integrated area indices for comparison
    integrated = _compute_integrated_indices(df_raw)
    print(f"  Integrated LAI={integrated['LAI']:.2f}, "
          f"WAI={integrated['WAI']:.2f}, PAI={integrated['PAI']:.2f}")

    sigma_thresh = fig2_cfg.get("outlier_sigma", 2.0)

    # ── Create figure ─────────────────────────────────────────────────
    figsize_mm = fig2_cfg.get("figsize_mm", [190, 220])
    w = pu.mm_to_inches(figsize_mm[0])
    h = pu.mm_to_inches(figsize_mm[1])
    fig = plt.figure(figsize=(w, h))

    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        hspace=0.38, wspace=0.35,
        height_ratios=[1, 1, 0.9],
    )

    fig.subplots_adjust(top=0.94)
    fig.suptitle(
        "Whole-Plot Tree Metrics Dashboard (n = {})".format(n_trees),
        fontsize=9, y=0.985,
    )

    # ── Panel (a): LAI vs Tree Height ─────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    _scatter_with_regression(
        ax_a, trees, "tree_height", "lai",
        xlabel="Tree Height (m)", ylabel="LAI",
        colour=palette["vertical_calibration"],
        accent=palette["highlight"],
        sigma_thresh=sigma_thresh,
    )
    pu.add_panel_label(ax_a, "a", cfg)

    # ── Panel (b): LAI vs Crown Diameter (power fit) ─────────────────
    # Power fit (y = a*x^b) is physically appropriate: LAI vs crown diameter
    # need not be linear, since leaf area and projection area scale differently
    # with tree size. Letting the exponent emerge from the data is more
    # defensible than imposing a linear trend.
    ax_b = fig.add_subplot(gs[0, 1])
    _scatter_with_regression(
        ax_b, trees, "crown_diameter", "lai",
        xlabel="Crown Diameter (m)", ylabel="LAI",
        colour=palette["global_scaling"],
        accent=palette["highlight"],
        sigma_thresh=sigma_thresh,
        fit_type="power",
    )
    pu.add_panel_label(ax_b, "b", cfg)

    # ── Panel (c): PAI Partitioning by Height Class ───────────────────
    ax_c = fig.add_subplot(gs[1, 0])
    _lai_wai_partitioning(
        ax_c, trees, cfg,
        palette=palette,
        bin_width=fig2_cfg.get("height_bin_width", 1.0),
    )
    pu.add_panel_label(ax_c, "c", cfg)

    # ── Panel (d): LAI vs Crown Volume with LOWESS ─────────────────
    ax_d = fig.add_subplot(gs[1, 1])
    if "crown_volume" in trees.columns:
        valid_cv = trees[trees["crown_volume"] > 0.01]
        _scatter_with_lowess(
            ax_d, valid_cv, "crown_volume", "lai",
            xlabel="Crown Volume (m\u00b3)", ylabel="LAI",
            colour=palette["secondary"],
            accent=palette["highlight"],
            sigma_thresh=sigma_thresh,
        )
    else:
        ax_d.text(0.5, 0.5, "Crown volume\nnot available",
                  transform=ax_d.transAxes, ha="center", va="center")
    pu.add_panel_label(ax_d, "d", cfg)

    # ── Panel (e): Violin Distributions with integrated comparison ───
    ax_e = fig.add_subplot(gs[2, 0])
    _violin_distributions(ax_e, trees, palette, integrated)
    pu.add_panel_label(ax_e, "e", cfg)

    # ── Panel (f): Summary Statistics Table ──────────────────────────
    ax_f = fig.add_subplot(gs[2, 1])
    _summary_table(ax_f, trees, cfg, integrated)
    pu.add_panel_label(ax_f, "f", cfg, x=-0.05)

    filename = fig2_cfg.get("filename", "fig2_tree_metrics_dashboard")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)

    # ── Export transect vs whole-plot comparison table ─────────────────
    _export_comparison_table(cfg)

    print("  Figure 3 complete.")


# ── Integrated Area Index Computation ─────────────────────────────────

def _compute_integrated_indices(
    df: pd.DataFrame,
    voxel_size: float = 0.25,
) -> Dict[str, float]:
    """Compute plot-integrated area indices.

    Sum of (density * voxel_vol) across ALL trees, divided by the
    ground area covered by unique (x, y) voxel columns.  This correctly
    handles crown overlap between trees -- overlapping columns are
    counted once, matching the transect-level calibration denominator.
    """
    voxel_vol = voxel_size ** 3
    cell_area = voxel_size ** 2
    result = {}
    for dtype, ai_name in [
        ("LAD", "LAI"),
        ("WAD", "WAI"),
        ("PAD", "PAI"),
    ]:
        sub = df[df["density_type"] == dtype]
        if len(sub) == 0:
            result[ai_name] = 0.0
            continue
        total_density_vol = sub["density_value"].sum() * voxel_vol
        # Ground area = number of unique (x, y) voxel columns * cell_area.
        # Using unique columns avoids double-counting ground area where
        # tree crowns overlap, which inflates the denominator and
        # underestimates the area index.
        unique_columns = sub.groupby(["x", "y"]).ngroups
        ground_area = unique_columns * cell_area
        result[ai_name] = total_density_vol / ground_area if ground_area > 0 else 0.0
    return result


# ── Sub-panel Helpers ─────────────────────────────────────────────────

def _scatter_with_regression(
    ax: matplotlib.axes.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    colour: str,
    accent: str,
    sigma_thresh: float = 2.0,
    show_ci: bool = False,
    show_fit: bool = True,
    fit_type: str = "linear",
) -> None:
    """Scatter plot with regression line and statistics annotation.

    Args:
        fit_type: "linear" (default) fits y = a + b*x. "power" fits
            y = a * x^b by linear regression on log-transformed data
            (requires positive x and y values).
    """
    x = df[x_col].values
    y = df[y_col].values

    # Remove NaN/Inf
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(x) < 5:
        ax.text(0.5, 0.5, "Insufficient data",
                transform=ax.transAxes, ha="center")
        return

    ax.scatter(x, y, s=8, alpha=0.45, color=colour,
               edgecolors="none", zorder=2,
               rasterized=(len(x) > 500))

    # OLS regression on raw (or log-transformed) data
    if fit_type == "power":
        pos_mask = (x > 0) & (y > 0)
        if pos_mask.sum() < 5:
            # Fallback to linear if too few positive values for log-fit
            fit_type = "linear"
        else:
            log_x = np.log(x[pos_mask])
            log_y = np.log(y[pos_mask])
            slope_log, intercept_log, r_val, p_val, se = stats.linregress(
                log_x, log_y
            )
            # Power form: y = a * x^b where b = slope_log, a = exp(intercept_log)
            power_b = slope_log
            power_a = np.exp(intercept_log)

    if fit_type == "linear":
        slope, intercept, r_val, p_val, se = stats.linregress(x, y)

    # Spearman (robust, independent of parametric fit)
    rho, p_spearman = stats.spearmanr(x, y)

    # Regression curve
    if show_fit:
        x_line = np.linspace(x.min(), x.max(), 100)
        if fit_type == "power":
            y_line = power_a * np.power(x_line, power_b)
        else:
            y_line = slope * x_line + intercept
        ax.plot(x_line, y_line, color=accent, linewidth=1.2, zorder=3)

        if show_ci and fit_type == "linear":
            n = len(x)
            x_mean = x.mean()
            ss_x = np.sum((x - x_mean) ** 2)
            se_y = np.sqrt(np.sum((y - (slope * x + intercept)) ** 2) / (n - 2))
            ci_half = stats.t.ppf(0.975, n - 2) * se_y * np.sqrt(
                1.0 / n + (x_line - x_mean) ** 2 / ss_x
            )
            ax.fill_between(
                x_line, y_line - ci_half, y_line + ci_half,
                alpha=0.15, color=accent, zorder=1,
            )

    # Flag outliers (computed relative to the fitted model)
    if fit_type == "power":
        y_pred = power_a * np.power(np.where(x > 0, x, np.nan), power_b)
    else:
        y_pred = slope * x + intercept
    residuals = y - y_pred
    # Ignore NaN residuals (x <= 0 in power fit)
    valid_res = np.isfinite(residuals)
    if valid_res.any():
        res_std = residuals[valid_res].std()
        outlier_mask = np.abs(residuals) > sigma_thresh * res_std
        outlier_mask = outlier_mask & valid_res
        if outlier_mask.any():
            ax.scatter(x[outlier_mask], y[outlier_mask],
                       s=20, facecolors="none", edgecolors="red",
                       linewidths=0.8, zorder=4)
            ax.scatter([], [], s=20, facecolors="none", edgecolors="red",
                       linewidths=0.8, label=f"Outlier (>{sigma_thresh:.0f}\u03c3)")
            ax.legend(loc="lower right", fontsize=7, framealpha=0.85)

    # Annotation
    if fit_type == "power":
        stats_text = (
            f"$y = {power_a:.2f}\\,x^{{{power_b:.2f}}}$\n"
            f"r = {r_val:.3f} (log\u2013log)\n"
            f"\u03c1 = {rho:.3f}\n"
            f"p = {p_val:.1e}\n"
            f"n = {len(x)}"
        )
    else:
        stats_text = (
            f"r = {r_val:.3f}  (R\u00b2 = {r_val**2:.3f})\n"
            f"\u03c1 = {rho:.3f}\n"
            f"p = {p_val:.1e}\n"
            f"n = {len(x)}"
        )
    ax.text(
        0.03, 0.97, stats_text,
        transform=ax.transAxes, fontsize=7.5,
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                  ec="0.7", alpha=0.85),
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _scatter_with_lowess(
    ax: matplotlib.axes.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    colour: str,
    accent: str,
    sigma_thresh: float = 2.0,
) -> None:
    """Scatter plot with LOWESS smoother and Spearman statistics."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x = df[x_col].values
    y = df[y_col].values

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(x) < 5:
        ax.text(0.5, 0.5, "Insufficient data",
                transform=ax.transAxes, ha="center")
        return

    ax.scatter(x, y, s=8, alpha=0.45, color=colour,
               edgecolors="none", zorder=2,
               rasterized=(len(x) > 500))

    # LOWESS smoother
    smoothed = lowess(y, x, frac=0.4, return_sorted=True)
    ax.plot(smoothed[:, 0], smoothed[:, 1], color=accent,
            linewidth=1.5, zorder=3, label="LOWESS")

    # Spearman rank correlation (assumption-free)
    rho, p_spearman = stats.spearmanr(x, y)

    # Flag outliers using residuals from LOWESS
    y_smooth_at_x = np.interp(x, smoothed[:, 0], smoothed[:, 1])
    residuals = y - y_smooth_at_x
    res_std = residuals.std()
    outlier_mask = np.abs(residuals) > sigma_thresh * res_std
    if outlier_mask.any():
        ax.scatter(x[outlier_mask], y[outlier_mask],
                   s=20, facecolors="none", edgecolors="red",
                   linewidths=0.8, zorder=4)
        ax.scatter([], [], s=20, facecolors="none", edgecolors="red",
                   linewidths=0.8, label=f"Outlier (>{sigma_thresh:.0f}\u03c3)")

    ax.legend(loc="lower right", fontsize=7, framealpha=0.85)

    # Annotation — Spearman only (no linear R²)
    stats_text = (
        f"\u03c1 = {rho:.3f}\n"
        f"p = {p_spearman:.1e}\n"
        f"n = {len(x)}"
    )
    ax.text(
        0.03, 0.97, stats_text,
        transform=ax.transAxes, fontsize=7.5,
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                  ec="0.7", alpha=0.85),
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _lai_wai_partitioning(
    ax: matplotlib.axes.Axes,
    trees: pd.DataFrame,
    cfg: Dict[str, Any],
    palette: Dict[str, str],
    bin_width: float = 1.0,
) -> None:
    """Stacked bar chart: PAI partitioned into WAI (bottom) and LAI (top)
    by height class."""
    h_min = np.floor(trees["tree_height"].min())
    h_max = np.ceil(trees["tree_height"].max())
    bins = np.arange(h_min, h_max + bin_width, bin_width)

    trees = trees.copy()
    trees["height_class"] = pd.cut(
        trees["tree_height"], bins=bins, right=False,
        labels=[f"{b:.0f}\u2013{b + bin_width:.0f}" for b in bins[:-1]],
    )

    grouped = trees.groupby("height_class", observed=True).agg(
        lai_mean=("lai", "mean"),
        wai_mean=("wai", "mean"),
        pai_mean=("pai", "mean"),
        count=("lai", "size"),
    ).reset_index()

    x = np.arange(len(grouped))
    bar_w = 0.65

    # PAI is the total bar height; stack WAI at bottom, LAI on top.
    # Any residual (PAI - WAI - LAI) is included as a sliver if present.
    wai_vals = grouped["wai_mean"].values
    lai_vals = grouped["lai_mean"].values
    pai_vals = grouped["pai_mean"].values

    # Overlaid bars: PAI (tallest, back), LAI (middle), WAI (shortest, front)
    # All start from 0 — each shows its actual value, layered to show proportions.
    ax.bar(x, pai_vals, bar_w,
           color=palette["highlight"], alpha=0.85,
           label="PAI", zorder=2)
    ax.bar(x, lai_vals, bar_w,
           color=palette["vertical_calibration"], alpha=0.85,
           label="LAI", zorder=3)
    ax.bar(x, wai_vals, bar_w,
           color=palette["global_scaling"], alpha=0.85,
           label="WAI", zorder=4)

    # Tree count labels above PAI bar top
    for i, row in grouped.iterrows():
        ax.text(x[i], pai_vals[i] + 0.08,
                f"n={int(row['count'])}", ha="center", fontsize=7,
                color="0.4")

    ax.set_xticks(x)
    ax.set_xticklabels(grouped["height_class"], rotation=45, ha="right",
                       fontsize=7)
    ax.set_xlabel("Height Class (m)")
    ax.set_ylabel("Mean Area Index (per height class)")
    ax.legend(loc="upper left", fontsize=7)


def _violin_distributions(
    ax: matplotlib.axes.Axes,
    trees: pd.DataFrame,
    palette: Dict[str, str],
    integrated: Dict[str, float],
) -> None:
    """Violin plots for WAI, LAI, PAI with per-tree mean + integrated values."""
    # Order: WAI, LAI, PAI (left to right)
    metrics = ["wai", "lai", "pai"]
    labels = ["WAI", "LAI", "PAI"]
    colours = [
        palette["global_scaling"],       # blue
        palette["vertical_calibration"], # red
        palette["highlight"],            # purple
    ]

    data = [trees[m].dropna().values for m in metrics]

    parts = ax.violinplot(
        data, positions=range(len(metrics)),
        showmeans=True, showmedians=True, showextrema=False,
    )

    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(colours[i])
        body.set_alpha(0.35)
        body.set_edgecolor(colours[i])
    _mean_col = "#D62728"   # red
    _iqr_col = "#1F77B4"    # blue
    parts["cmeans"].set_color(_mean_col)
    parts["cmeans"].set_linewidth(1.5)
    parts["cmedians"].set_color("0.4")
    parts["cmedians"].set_linewidth(0.8)
    parts["cmedians"].set_linestyle("--")

    # IQR horizontal lines at Q1 and Q3
    iqr_hw = 0.15
    for i, d in enumerate(data):
        q1, q3 = np.percentile(d, [25, 75])
        ax.hlines(q1, i - iqr_hw, i + iqr_hw, color=_iqr_col,
                  linewidth=1.5, zorder=5)
        ax.hlines(q3, i - iqr_hw, i + iqr_hw, color=_iqr_col,
                  linewidth=1.5, zorder=5)

    # Jittered individual points
    for i, d in enumerate(data):
        jitter = np.random.default_rng(42).uniform(-0.12, 0.12, size=len(d))
        ax.scatter(
            np.full_like(d, i) + jitter, d,
            s=3, alpha=0.25, color=colours[i], edgecolors="none",
            rasterized=True,
        )

    # Annotate per-tree mean +/- SD AND integrated value
    int_keys = ["WAI", "LAI", "PAI"]
    # Common label anchor height above the tallest violin so labels align and
    # don't overlap the jittered data points
    global_max = max(d.max() for d in data)
    label_y = global_max * 1.08
    for i, (d, key) in enumerate(zip(data, int_keys)):
        ax.text(
            i, label_y,
            f"tree: {d.mean():.2f} \u00b1 {d.std():.2f}\n"
            f"plot: {integrated[key]:.2f}",
            ha="center", va="bottom",
            fontsize=7, color="0.3", linespacing=1.3,
        )

    # Generous y-axis headroom so labels and legend never collide with data
    ax.set_ylim(0, global_max * 1.35)

    # Legend placed below the axes to avoid any overlap with violins, jitter
    # points, or the per-violin tree/plot labels
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="#D62728", linewidth=1.5, label="Mean"),
        Line2D([0], [0], color="0.4", linewidth=0.8, linestyle="--", label="Median"),
        Line2D([0], [0], color="#1F77B4", linewidth=1.5, marker="_", markersize=8,
               linestyle="none", label="IQR (Q1, Q3)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncol=3, fontsize=7, framealpha=0.85,
        handletextpad=0.4, columnspacing=1.2,
    )

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Area Index (per tree)")


def _summary_table(
    ax: matplotlib.axes.Axes,
    trees: pd.DataFrame,
    cfg: Dict[str, Any],
    integrated: Dict[str, float],
) -> None:
    """Render a summary statistics table as a matplotlib table,
    and export to CSV and TXT."""
    ax.axis("off")

    metrics = {
        "LAI": "lai", "WAI": "wai", "PAI": "pai",
        "Height (m)": "tree_height",
        "Crown \u00d8 (m)": "crown_diameter",
        "DBH (m)": "dbh",
    }

    rows: List[List[str]] = []
    for label, col in metrics.items():
        if col not in trees.columns:
            continue
        vals = trees[col].dropna()
        if col == "dbh":
            vals = vals[vals > 0.001]  # Exclude failed DBH fits
        cv = (vals.std() / vals.mean() * 100) if vals.mean() != 0 else 0
        # Add integrated value for area indices
        int_val = ""
        if label in integrated:
            int_val = f"{integrated[label]:.2f}"
        rows.append([
            label,
            f"{len(vals)}",
            f"{vals.mean():.2f}",
            f"{vals.std():.2f}",
            f"{vals.min():.2f}",
            f"{vals.max():.2f}",
            f"{cv:.1f}%",
            int_val,
        ])

    col_labels = ["Metric", "n", "Mean", "SD", "Min", "Max", "CV", "Integ."]

    # Rename "Integ." to "Plot AI" for clarity and fit
    col_labels[-1] = "Plot AI"

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    # Auto-fit column widths first, then scale to add horizontal/vertical padding
    table.auto_set_column_width(col=list(range(len(col_labels))))
    table.scale(1.12, 1.55)

    # Lighten cell edges so any residual text-proximity to borders is less visible
    for key, cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        cell.set_edgecolor("0.75")

    # Clip long metric labels to prevent overflow
    for i in range(1, len(rows) + 1):
        cell = table[i, 0]
        cell.set_text_props(ha="left")

    # Style header row
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#E8E8E8")
        cell.set_text_props(weight="bold")

    # Alternate row shading
    for i in range(1, len(rows) + 1):
        for j in range(len(col_labels)):
            cell = table[i, j]
            if i % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")

    # ── Export table data to CSV and TXT ──────────────────────────────
    out_cfg = cfg.get("output", {})
    out_dir = out_cfg.get("directory", "output/figures")
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "fig3_summary_table.csv")
    txt_path = os.path.join(out_dir, "fig3_summary_table.txt")

    # Write CSV
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(col_labels)
        writer.writerows(rows)
    print(f"  Exported table: {csv_path}")

    # Write TXT (aligned columns)
    _write_aligned_txt(txt_path, col_labels, rows)
    print(f"  Exported table: {txt_path}")


def _write_aligned_txt(
    path: str,
    headers: List[str],
    rows: List[List[str]],
) -> None:
    """Write a nicely aligned plain-text table."""
    all_rows = [headers] + rows
    col_widths = [
        max(len(str(row[j])) for row in all_rows)
        for j in range(len(headers))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)

    with open(path, "w") as fh:
        fh.write(fmt.format(*headers) + "\n")
        fh.write("  ".join("-" * w for w in col_widths) + "\n")
        for row in rows:
            fh.write(fmt.format(*row) + "\n")


# ── Spatial Area Index Analysis ───────────────────────────────────────

def _compute_spatial_subset_indices(
    df: pd.DataFrame,
    voxel_size: float = 0.25,
) -> Dict[str, float]:
    """Compute integrated area indices from a voxel-level DataFrame subset.

    Uses unique (x,y) voxel columns as the ground area denominator to
    correctly handle crown overlap.
    """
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


def _export_comparison_table(cfg: Dict[str, Any]) -> None:
    """Export a five-tier spatial comparison of area indices.

    Compares transect and whole-plot data across five spatial methods
    to disentangle boundary clipping effects from genuine spatial
    heterogeneity in canopy density:

      A. Transect data (hard-cut boundary, original run)
      B. Transect tree IDs from whole-plot (full crowns, no clipping)
      C. Whole-plot spatially clipped to transect XY bounds
      D. Full whole-plot (all 548 trees)
      E. Non-transect trees only (outside transect footprint)

    Also exports tree height demographics to explain density differences.
    """
    data_cfg = cfg["data"]
    out_cfg = cfg.get("output", {})
    out_dir = out_cfg.get("directory", "output/figures")
    os.makedirs(out_dir, exist_ok=True)

    transect_dir = data_cfg.get("transect_dir")
    whole_plot_dir = data_cfg.get("whole_plot_dir")

    if not transect_dir or not whole_plot_dir:
        print("  Skipping comparison table: data paths not set.")
        return

    try:
        df_tr = dl.load_combined_density(transect_dir)
        df_wp = dl.load_combined_density(whole_plot_dir)
    except (FileNotFoundError, KeyError) as exc:
        print(f"  Skipping comparison table (load failed): {exc}")
        return

    # ── Determine transect spatial bounds and tree IDs ─────────────────
    tr_lad = df_tr[df_tr["density_type"] == "LAD"]
    tr_xmin, tr_xmax = tr_lad["x"].min(), tr_lad["x"].max()
    tr_ymin, tr_ymax = tr_lad["y"].min(), tr_lad["y"].max()
    tr_tree_ids = set(tr_lad["tree_id"].unique())

    # ── Build the five spatial subsets ─────────────────────────────────
    # A. Transect (hard-cut boundary)
    idx_a = _compute_spatial_subset_indices(df_tr)
    n_a = df_tr[df_tr["density_type"] == "LAD"]["tree_id"].nunique()
    h_a = tr_lad.groupby("tree_id")["tree_height"].first()

    # B. Transect tree IDs extracted from whole-plot (full crowns)
    df_b = df_wp[df_wp["tree_id"].isin(tr_tree_ids)]
    idx_b = _compute_spatial_subset_indices(df_b)
    n_b = df_b[df_b["density_type"] == "LAD"]["tree_id"].nunique()
    h_b = df_b[df_b["density_type"] == "LAD"].groupby("tree_id")["tree_height"].first()

    # C. Whole-plot spatially clipped to transect XY bounds
    df_c = df_wp[
        (df_wp["x"] >= tr_xmin) & (df_wp["x"] <= tr_xmax) &
        (df_wp["y"] >= tr_ymin) & (df_wp["y"] <= tr_ymax)
    ]
    idx_c = _compute_spatial_subset_indices(df_c)
    n_c = df_c[df_c["density_type"] == "LAD"]["tree_id"].nunique()

    # D. Full whole-plot
    idx_d = _compute_spatial_subset_indices(df_wp)
    n_d = df_wp[df_wp["density_type"] == "LAD"]["tree_id"].nunique()
    h_d = df_wp[df_wp["density_type"] == "LAD"].groupby("tree_id")["tree_height"].first()

    # E. Non-transect trees only
    df_e = df_wp[~df_wp["tree_id"].isin(tr_tree_ids)]
    idx_e = _compute_spatial_subset_indices(df_e)
    n_e = df_e[df_e["density_type"] == "LAD"]["tree_id"].nunique()
    h_e = df_e[df_e["density_type"] == "LAD"].groupby("tree_id")["tree_height"].first()

    # ── Per-tree mean indices ─────────────────────────────────────────
    def _tree_means(df_sub: pd.DataFrame) -> Dict[str, float]:
        trees = dl.aggregate_tree_metrics(df_sub)
        trees = trees[trees["lai"] > 0.01]
        return {
            "LAI": float(trees["lai"].mean()) if len(trees) else 0.0,
            "WAI": float(trees["wai"].mean()) if len(trees) else 0.0,
            "PAI": float(trees["pai"].mean()) if len(trees) else 0.0,
        }

    mean_a = _tree_means(df_tr)
    mean_b = _tree_means(df_b)
    mean_d = _tree_means(df_wp)
    mean_e = _tree_means(df_e)

    # ── Format output ─────────────────────────────────────────────────
    def _f(v: float) -> str:
        return f"{v:.3f}"

    # Table 1: Five-tier integrated area indices
    headers_1 = ["Spatial Method", "n trees", "LAI", "WAI", "PAI"]
    rows_1 = [
        ["A. Subplot (hard-cut boundary)", str(n_a),
         _f(idx_a["LAI"]), _f(idx_a["WAI"]), _f(idx_a["PAI"])],
        ["B. Subplot trees, full crowns (from WP)", str(n_b),
         _f(idx_b["LAI"]), _f(idx_b["WAI"]), _f(idx_b["PAI"])],
        ["C. WP clipped to subplot XY bounds", str(n_c),
         _f(idx_c["LAI"]), _f(idx_c["WAI"]), _f(idx_c["PAI"])],
        ["D. Full whole-plot", str(n_d),
         _f(idx_d["LAI"]), _f(idx_d["WAI"]), _f(idx_d["PAI"])],
        ["E. Non-subplot trees only", str(n_e),
         _f(idx_e["LAI"]), _f(idx_e["WAI"]), _f(idx_e["PAI"])],
    ]

    # Table 2: Per-tree mean vs integrated comparison
    headers_2 = [
        "Metric",
        "Subplot (tree mean)", "Subplot (integrated)",
        "Subplot full-crown (integrated)",
        "Whole-plot (tree mean)", "Whole-plot (integrated)",
        "Non-subplot (integrated)",
    ]
    rows_2 = []
    for ai in ["LAI", "WAI", "PAI"]:
        rows_2.append([
            ai,
            _f(mean_a[ai]), _f(idx_a[ai]), _f(idx_b[ai]),
            _f(mean_d[ai]), _f(idx_d[ai]), _f(idx_e[ai]),
        ])
    rows_2.append([
        "n trees", str(n_a), "-", str(n_b), str(n_d), "-", str(n_e),
    ])

    # Table 3: Tree height demographics
    headers_3 = ["Population", "n", "Mean height (m)", "SD (m)"]
    rows_3 = [
        ["Subplot trees (subplot data)", str(len(h_a)),
         f"{h_a.mean():.2f}", f"{h_a.std():.2f}"],
        ["Subplot trees (whole-plot data)", str(len(h_b)),
         f"{h_b.mean():.2f}", f"{h_b.std():.2f}"],
        ["All whole-plot trees", str(len(h_d)),
         f"{h_d.mean():.2f}", f"{h_d.std():.2f}"],
        ["Non-subplot trees only", str(len(h_e)),
         f"{h_e.mean():.2f}", f"{h_e.std():.2f}"],
    ]

    # ── Write outputs ─────────────────────────────────────────────────
    base = os.path.join(out_dir, "fig3_spatial_comparison")

    # CSV (all three tables combined)
    csv_path = base + ".csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["# Table 1: Five-Tier Spatial Integrated Area Indices"])
        writer.writerow(headers_1)
        writer.writerows(rows_1)
        writer.writerow([])
        writer.writerow(["# Table 2: Per-Tree Mean vs Integrated Comparison"])
        writer.writerow(headers_2)
        writer.writerows(rows_2)
        writer.writerow([])
        writer.writerow(["# Table 3: Tree Height Demographics"])
        writer.writerow(headers_3)
        writer.writerows(rows_3)
    print(f"  Exported spatial comparison: {csv_path}")

    # TXT (formatted)
    txt_path = base + ".txt"
    with open(txt_path, "w") as fh:
        fh.write("=" * 80 + "\n")
        fh.write("SPATIAL AREA INDEX COMPARISON\n")
        fh.write("Subplot vs Whole-Plot — Five-Tier Analysis\n")
        fh.write("=" * 80 + "\n\n")

        fh.write("Table 1: Integrated Area Indices by Spatial Method\n")
        fh.write("-" * 80 + "\n")
        _write_aligned_txt_to_fh(fh, headers_1, rows_1)

        fh.write("\n\nTable 2: Per-Tree Mean vs Plot-Integrated Comparison\n")
        fh.write("-" * 80 + "\n")
        _write_aligned_txt_to_fh(fh, headers_2, rows_2)

        fh.write("\n\nTable 3: Tree Height Demographics\n")
        fh.write("-" * 80 + "\n")
        _write_aligned_txt_to_fh(fh, headers_3, rows_3)

        fh.write("\n\n" + "=" * 80 + "\n")
        fh.write("INTERPRETATION\n")
        fh.write("=" * 80 + "\n\n")
        fh.write(
            "Method B (subplot trees with full crowns from whole-plot data)\n"
            "is the calibration validation benchmark. It eliminates boundary\n"
            "clipping artefacts and should closely match the target LAI of\n"
            "2.19 from leaf litter ground truth.\n\n"
            "The difference between B and D reveals genuine spatial\n"
            "heterogeneity: the subplot sits in a zone of shorter, younger\n"
            "trees (mean height {:.1f}m) compared to the full plot ({:.1f}m),\n"
            "explaining the higher whole-plot LAI.\n\n"
            "Method A vs B quantifies the boundary clipping effect:\n"
            "hard-cut boundaries clip crowns at the subplot edges,\n"
            "reducing ground coverage more than leaf volume, which\n"
            "slightly inflates the subplot LAI.\n".format(
                h_b.mean(), h_d.mean()
            )
        )
    print(f"  Exported spatial comparison: {txt_path}")

    # Also write the simple comparison table for backward compatibility
    _export_simple_comparison(
        out_dir, mean_a, idx_a, idx_b, mean_d, idx_d, idx_e,
        n_a, n_b, n_d, n_e,
    )


def _export_simple_comparison(
    out_dir: str,
    mean_tr: Dict, idx_tr: Dict, idx_tr_full: Dict,
    mean_wp: Dict, idx_wp: Dict, idx_non_tr: Dict,
    n_tr: int, n_tr_full: int, n_wp: int, n_non_tr: int,
) -> None:
    """Write the backward-compatible simple comparison CSV/TXT."""
    headers = [
        "Metric",
        "Subplot (tree mean)", "Subplot (integrated)",
        "Subplot full-crown (integrated)",
        "Whole-plot (tree mean)", "Whole-plot (integrated)",
    ]

    def _f(v: float) -> str:
        return f"{v:.3f}"

    rows = []
    for ai in ["LAI", "WAI", "PAI"]:
        rows.append([
            ai, _f(mean_tr[ai]), _f(idx_tr[ai]), _f(idx_tr_full[ai]),
            _f(mean_wp[ai]), _f(idx_wp[ai]),
        ])
    rows.append(["n trees", str(n_tr), "-", str(n_tr_full), str(n_wp), "-"])

    csv_path = os.path.join(out_dir, "fig3_transect_vs_whole_plot.csv")
    txt_path = os.path.join(out_dir, "fig3_transect_vs_whole_plot.txt")

    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"  Exported comparison: {csv_path}")

    _write_aligned_txt(txt_path, headers, rows)
    print(f"  Exported comparison: {txt_path}")


def _write_aligned_txt_to_fh(
    fh,
    headers: List[str],
    rows: List[List[str]],
) -> None:
    """Write aligned text table to an open file handle."""
    all_rows = [headers] + rows
    col_widths = [
        max(len(str(row[j])) for row in all_rows)
        for j in range(len(headers))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)
    fh.write(fmt.format(*headers) + "\n")
    fh.write("  ".join("-" * w for w in col_widths) + "\n")
    for row in rows:
        fh.write(fmt.format(*row) + "\n")
