"""
Extended Data Figure 2: Hemispherical Photography Clumping Factor Comparison.

Three-panel violin plot comparing WAI, LAI and PAI estimates from different
hemispherical photography methods against the litterfall ground truth.

Data source: subplot_measurements.csv from hemiPlot analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot_utils as pu


# ── Method display names and ordering ────────────────────────────────

METHOD_ORDER = ["HemispheR_LXG1", "HemispheR_LXG2", "HemispheR_app", "Solariscope"]
METHOD_LABELS = {
    "HemispheR_LXG1": "HemispheR LXG1",
    "HemispheR_LXG2": "HemispheR LXG2",
    "HemispheR_app":  "HemispheR App",
    "Solariscope":    "Solariscope",
}

# Metric display mapping (SAI -> WAI in display)
METRIC_MAP = {"SAI": "WAI", "LAI": "LAI", "PAI": "PAI"}
PANEL_ORDER = ["WAI", "LAI", "PAI"]


# ── Main Generate Function ──────────────────────────────────────────

def generate(cfg: Dict[str, Any]) -> None:
    """Generate Extended Data Figure 2: hemispherical photography comparison."""
    ed2_cfg = cfg.get("figure_ed2_hemiphoto", {})
    if not ed2_cfg.get("enabled", True):
        print("Extended Data Figure 2 (hemiphoto) disabled in config -- skipping.")
        return

    print("\n-- Extended Data Figure 2: Hemispherical Photography Comparison --")

    pu.setup_typography(cfg)
    palette = pu.get_palette(cfg)

    # ── Resolve data path ────────────────────────────────────────────
    data_path_str = ed2_cfg.get(
        "data_path",
        "../VoxPlot/hemiPlot/data/subplot_measurements.csv",
    )
    data_path = Path(__file__).parent / data_path_str
    if not data_path.exists():
        print(f"  [ERROR] Data file not found: {data_path}")
        return

    # ── Load data ────────────────────────────────────────────────────
    df = pd.read_csv(data_path)
    print(f"  Loaded {len(df)} rows from {data_path.name}")

    # Rename SAI -> WAI in metric column for display
    df["metric"] = df["metric"].map(lambda m: METRIC_MAP.get(m, m))

    # Exclude Ground Truth rows from violin data (we show it as reference lines)
    df_methods = df[df["method"] != "Ground Truth"].copy()

    # ── Ground truth values ──────────────────────────────────────────
    gt_lai = ed2_cfg.get("ground_truth_lai", 2.19)
    ratio = ed2_cfg.get("empirical_wai_pai_ratio", 0.257)
    gt_wai = gt_lai * ratio / (1.0 - ratio)
    gt_pai = gt_lai + gt_wai

    ground_truth = {
        "WAI": gt_wai,
        "LAI": gt_lai,
        "PAI": gt_pai,
    }
    print(f"  Ground truth -- LAI: {gt_lai:.2f}, WAI: {gt_wai:.2f}, PAI: {gt_pai:.2f}")

    # ── Panel base colours (matching fig3 panel e) ─────────────────
    panel_colours = {
        "WAI": palette["global_scaling"],        # blue
        "LAI": palette["vertical_calibration"],  # red
        "PAI": palette["highlight"],             # purple
    }

    # Transparency gradient per method (dark→light across the 4 methods)
    method_alphas = [0.50, 0.40, 0.30, 0.22]

    # ── Create figure ────────────────────────────────────────────────
    figsize_mm = ed2_cfg.get("figsize_mm", [190, 80])
    fig, axes = pu.create_figure(figsize_mm, nrows=1, ncols=3)

    _mean_col = "#D62728"   # red (mean line)
    _iqr_col = "#1F77B4"    # blue (IQR ticks)

    for panel_idx, metric in enumerate(PANEL_ORDER):
        ax = axes[panel_idx]
        colour = panel_colours[metric]

        # Extract data for this metric, ordered by METHOD_ORDER
        data_arrays = []
        positions = []
        tick_labels = []
        for i, method in enumerate(METHOD_ORDER):
            subset = df_methods[
                (df_methods["method"] == method) & (df_methods["metric"] == metric)
            ]
            vals = subset["value"].dropna().values
            if len(vals) > 0:
                data_arrays.append(vals)
                positions.append(i)
                tick_labels.append(METHOD_LABELS[method])

        if not data_arrays:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        # Violin plot
        parts = ax.violinplot(
            data_arrays, positions=positions,
            showmeans=True, showmedians=True, showextrema=False,
        )

        # Apply per-method transparency gradient
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor(colour)
            body.set_alpha(method_alphas[i] if i < len(method_alphas) else 0.3)
            body.set_edgecolor(colour)

        parts["cmeans"].set_color(_mean_col)
        parts["cmeans"].set_linewidth(1.5)
        parts["cmedians"].set_color("0.4")
        parts["cmedians"].set_linewidth(0.8)
        parts["cmedians"].set_linestyle("--")

        # IQR horizontal ticks at Q1 and Q3
        iqr_hw = 0.15
        for i, (d, pos) in enumerate(zip(data_arrays, positions)):
            q1, q3 = np.percentile(d, [25, 75])
            ax.hlines(q1, pos - iqr_hw, pos + iqr_hw, color=_iqr_col,
                      linewidth=1.5, zorder=5)
            ax.hlines(q3, pos - iqr_hw, pos + iqr_hw, color=_iqr_col,
                      linewidth=1.5, zorder=5)

        # Jittered individual data points (also graded alpha)
        rng = np.random.default_rng(42)
        for i, (d, pos) in enumerate(zip(data_arrays, positions)):
            jitter = rng.uniform(-0.12, 0.12, size=len(d))
            pt_alpha = method_alphas[i] + 0.15 if i < len(method_alphas) else 0.45
            ax.scatter(
                np.full_like(d, pos) + jitter, d,
                s=12, alpha=pt_alpha, color=colour, edgecolors="none",
                zorder=6,
            )

        # Mean value annotation above each violin
        for i, (d, pos) in enumerate(zip(data_arrays, positions)):
            mean_val = d.mean()
            y_top = d.max()
            ax.text(
                pos, y_top + 0.12,
                f"{mean_val:.2f}",
                ha="center", fontsize=7, color="0.3",
            )

        # Ground truth reference lines
        gt_val = ground_truth[metric]
        if metric == "LAI":
            # Direct measurement — solid-ish dotted line + diamond marker
            ax.axhline(
                y=gt_val, color="0.35", linestyle=":", linewidth=0.7,
                alpha=0.7, zorder=2,
            )
            ax.scatter(
                [positions[-1] + 0.6], [gt_val],
                marker="D", s=18, color="0.25", zorder=7,
                edgecolors="none",
            )
            ax.annotate(
                f"Litter fall\n({gt_val:.2f})",
                xy=(positions[-1] + 0.6, gt_val),
                xytext=(positions[-1] + 0.7, gt_val + 0.35),
                fontsize=7, color="0.3", ha="left",
                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.4),
            )
        else:
            # Derived from empirical ratio — lighter dashed line, no marker
            ax.axhline(
                y=gt_val, color="0.50", linestyle=(0, (4, 3)), linewidth=0.6,
                alpha=0.6, zorder=2,
            )
            ax.annotate(
                f"Derived ({gt_val:.2f})",
                xy=(positions[-1] + 0.4, gt_val),
                fontsize=7, color="0.45", ha="left", va="center",
            )

        # Axis formatting
        ax.set_xticks(positions)
        ax.set_xticklabels(tick_labels, fontsize=7,
                           rotation=35, ha="right")
        ax.set_ylabel(
            "Area Index (m$^2$/m$^2$)" if panel_idx == 0 else "",
            fontsize=7,
        )
        ax.set_title(metric, fontsize=8, fontweight="bold", pad=4)

        # Panel label
        pu.add_panel_label(ax, chr(ord("a") + panel_idx), cfg,
                           x=-0.05, y=1.05)

    # ── Shared legend (on the last panel, positioned to avoid data) ──
    legend_handles = [
        Line2D([0], [0], color=_mean_col, linewidth=1.5, label="Mean"),
        Line2D([0], [0], color="0.4", linewidth=0.8, linestyle="--",
               label="Median"),
        Line2D([0], [0], color=_iqr_col, linewidth=1.5, marker="_",
               markersize=8, linestyle="none", label="IQR (Q1, Q3)"),
        Line2D([0], [0], color="0.35", linewidth=0.7, linestyle=":",
               marker="D", markersize=4, markerfacecolor="0.25",
               markeredgecolor="none",
               label="Litterfall LAI (measured)"),
        Line2D([0], [0], color="0.50", linewidth=0.6,
               linestyle=(0, (4, 3)),
               label=r"Litterfall WAI/PAI (derived, $\alpha_e$=0.257)"),
    ]

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        fontsize=7, framealpha=0.85, handlelength=2.0,
        bbox_to_anchor=(0.5, 0.01),
    )

    # ── Save ─────────────────────────────────────────────────────────
    filename = ed2_cfg.get("filename", "ed_fig2_hemiphoto_comparison")
    pu.save_figure(fig, filename, cfg)
    plt.close(fig)
    print("  Extended Data Figure 2 (hemiphoto) complete.")


# ── Standalone execution ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    config_path = Path(__file__).parent / "config.yaml"
    cfg = pu.load_config(config_path)
    generate(cfg)
