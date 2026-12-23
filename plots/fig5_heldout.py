#!/usr/bin/env python3
"""Fig. 5, version 4 (22 Dec): square-root axes with a 25% band, trees with cut crowns ringed, K continued to 76, calibration size marked.
Reads heldout_crown_share_lad.csv and heldout_k_curve_lad_to76.csv (figures_src/heldout_partial_crowns.py).
usage: fig5_heldout_v4.py DATA_DIR OUT.png"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
INK, MUTED, SERIES, ALT, RING = "#1f2933", "#6b7280", "#2563a8", "#b45309", "#c2410c"
D = Path(sys.argv[1]); t = pd.read_csv(D / "heldout_crown_share_lad.csv"); c = pd.read_csv(D / "heldout_k_curve_lad_to76.csv")
cut = t.crown_share_inside < 0.9; med = lambda m: np.median(np.abs(t.loo_error_pct[m]))
def style(x):
    x.spines[["top", "right"]].set_visible(False); x.spines[["left", "bottom"]].set_color(MUTED)
    x.tick_params(colors=MUTED, labelsize=8); x.grid(True, color="#e5e7eb", linewidth=0.6); x.set_axisbelow(True)
fig, (a, b) = plt.subplots(1, 2, figsize=(190 / 25.4, 84 / 25.4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.4]})
r, p = t.reference_surface_m2, t.loo_surface_m2; hi = 27
a.set_xscale("function", functions=(np.sqrt, np.square)); a.set_yscale("function", functions=(np.sqrt, np.square))
g = np.linspace(0, hi, 300); a.fill_between(g, 0.75 * g, 1.25 * g, color=SERIES, alpha=0.10, linewidth=0, zorder=0, label="Within 25% of the reference")
a.plot(g, g, color=INK, linewidth=0.8, zorder=1, label="1:1 line")
a.scatter(r[~cut], p[~cut], s=17, color=SERIES, edgecolor="white", linewidth=0.4, zorder=3, label="Whole crown (n = %d)" % (~cut).sum())
a.scatter(r[cut], p[cut], s=9, color=SERIES, linewidth=0, zorder=3)
a.scatter(r[cut], p[cut], s=34, facecolor="none", edgecolor=RING, linewidth=0.9, zorder=4)
from matplotlib.lines import Line2D
class Ringed: pass
from matplotlib.legend_handler import HandlerTuple
h = (Line2D([], [], marker="o", ls="", ms=3, color=SERIES, mew=0), Line2D([], [], marker="o", ls="", ms=5.8, mfc="none", mec=RING, mew=0.9))
hs, ls = a.get_legend_handles_labels(); hs.append(h); ls.append("Crown cut by the subplot\nboundary (n = %d)" % cut.sum())
a.legend(hs, ls, frameon=False, fontsize=7, labelcolor=INK, loc="upper left", handler_map={tuple: HandlerTuple(ndivide=1)}, borderaxespad=0.1, handletextpad=0.4)
a.set_xlim(0, hi); a.set_ylim(0, hi); a.set_aspect("equal"); T = [0, 1, 2, 5, 10, 15, 20, 25]; a.set_xticks(T, [str(v) for v in T]); a.set_yticks(T, [str(v) for v in T])
a.set_xlabel("VoxLAD reference leaf area\nof the tree (m$^2$)", color=INK, fontsize=8.5); a.set_ylabel("VoxPy leaf area of the tree (m$^2$)", color=INK, fontsize=8.5)
a.text(0.98, 0.03, "median difference\nwhole %.1f%%, cut %.1f%%,\nall %.1f%%" % (med(~cut), med(cut), med(cut | True)), transform=a.transAxes, ha="right", va="bottom", fontsize=7, color=INK)
style(a); a.set_title("a", loc="left", fontsize=11, fontweight="bold", color=INK)
k = c.k
b.axvspan(20, 25, color="#fde68a", alpha=0.55, linewidth=0, zorder=0, label="Recommended: 20 to 25 trees")
b.fill_between(k, 100 * c.heldout_bias_p05, 100 * c.heldout_bias_p95, color=SERIES, alpha=0.12, linewidth=0, label="Withheld trees: 5th to 95th percentile")
b.fill_between(k, 100 * c.heldout_bias_q25, 100 * c.heldout_bias_q75, color=SERIES, alpha=0.30, linewidth=0, label="Withheld trees: interquartile range")
b.plot(k, 100 * c.heldout_bias_median, color=SERIES, linewidth=1.5, marker="o", markersize=2.8, label="Withheld trees: median")
b.plot(k, 100 * c.all_trees_bias_q25, color=ALT, linewidth=1.2, linestyle="--", label="All 77 trees: interquartile range"); b.plot(k, 100 * c.all_trees_bias_q75, color=ALT, linewidth=1.2, linestyle="--")
b.axhline(0, color=INK, linewidth=0.8); b.set_xlim(0, 77); b.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 76]); b.set_ylim(-60, 100)
b.set_xlabel("Number of calibration trees, K (of 77)", color=INK, fontsize=8.5); b.set_ylabel("Difference in total leaf area\nfrom the VoxLAD reference (%)", color=INK, fontsize=8.5)
style(b); b.legend(frameon=False, fontsize=7, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.52, 1.02)); b.set_title("b", loc="left", fontsize=11, fontweight="bold", color=INK)
fig.savefig(sys.argv[2], dpi=400, metadata={"Software": None}); print(med(~cut), med(cut), med(cut | True))
