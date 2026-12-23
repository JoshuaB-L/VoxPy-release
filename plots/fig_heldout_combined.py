#!/usr/bin/env python3
"""Place the two held-out figures side by side as one two-panel figure.

Reads the figures written by ``manuscript/analysis/heldout_tree_transfer.py``
(``manuscript/figures/heldout/heldout_tree_scatter.png`` and
``heldout_k_curve.png``) and writes ``heldout_combined.png`` next to them with
panel letters. Nothing is recomputed; the panels are the committed images.

Usage:  python plots/fig_heldout_combined.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent.parent / "manuscript" / "figures" / "heldout"
PANELS = [("a", "heldout_tree_scatter.png"), ("b", "heldout_k_curve.png")]


def main() -> None:
    images = [mpimg.imread(FIG_DIR / name) for _, name in PANELS]
    # Equal panel heights: width of each panel follows its aspect ratio.
    ratios = [im.shape[1] / im.shape[0] for im in images]
    width_mm = 190.0
    height_mm = width_mm / sum(ratios)
    fig, axes = plt.subplots(1, 2, figsize=(width_mm / 25.4, height_mm / 25.4),
                             gridspec_kw={"width_ratios": ratios, "wspace": 0.02})
    for ax, im, (letter, _) in zip(axes, images, PANELS):
        ax.imshow(im)
        ax.axis("off")
        ax.text(0.0, 1.0, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
                va="top", ha="left")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = FIG_DIR / "heldout_combined.png"
    fig.savefig(out, dpi=400)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
