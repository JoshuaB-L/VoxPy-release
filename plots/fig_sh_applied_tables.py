#!/usr/bin/env python3
"""Height-dependent factors S(z) as applied, in the scanner project frame.

Reads the S(z) tables written by the calibration runs and writes

  manuscript/figures/sh_table/sh_applied_tables.{png,pdf}
  manuscript/computed/sh_applied_table.csv
  manuscript/computed/sh_applied_table.md   (the table printed in the Methods)

No value is computed here beyond rounding: every factor is read from a run output.

LAD and PAD: the tables of ``britz_oak_transect_v005_samecloud_wad_registered``,
which equal the tables the whole-plot runs applied
(``britz_oak_transect_v004_shared_grid``) to 1.7e-6 relative in every bin.
WAD: two tables. "as applied" is the table the whole-plot runs used, fitted with
the wood reference 0.75 m above the leaf-on frame; "registered" is the refit after
the reference was moved into the leaf-on frame.

Usage:  python plots/fig_sh_applied_tables.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REGISTERED = ROOT / "output" / "britz_oak_transect_v005_samecloud_wad_registered" / "vertical_calibration"
AS_APPLIED = ROOT / "output" / "britz_oak_transect_v005_samecloud" / "vertical_calibration"
FIG_DIR = ROOT / "manuscript" / "figures" / "sh_table"
COMPUTED = ROOT / "manuscript" / "computed"

# z above which the VoxLAD retrieval is not relied on (scanner project frame).
RELIABILITY_LIMIT_Z = 5.25


def _table(directory: Path, density: str) -> pd.Series:
    df = pd.read_csv(directory / f"all_trees_scans_{density}_vertical_scaling_factors.csv")
    return df.set_index("height_m")["scaling_factor"]


def load_tables() -> pd.DataFrame:
    """One row per table height (m, scanner frame), one column per table."""
    return pd.DataFrame({
        "S_LAD": _table(REGISTERED, "lad"),
        "S_PAD": _table(REGISTERED, "pad"),
        "S_WAD_as_applied": _table(AS_APPLIED, "wad"),
        "S_WAD_registered": _table(REGISTERED, "wad"),
    }).sort_index()


def write_tables(tables: pd.DataFrame) -> None:
    COMPUTED.mkdir(parents=True, exist_ok=True)
    tables.round(3).to_csv(COMPUTED / "sh_applied_table.csv", index_label="z_m")
    lines = [
        "| z (m) | S~LAD~ | S~PAD~ | S~WAD~ as applied | S~WAD~ registered |",
        "|---:|:---:|:---:|:---:|:---:|",
    ]
    for z, row in tables.iterrows():
        cells = ["--" if pd.isna(v) else f"{v:.2f}" for v in row]
        lines.append(f"| {z:.2f} | " + " | ".join(cells) + " |")
    (COMPUTED / "sh_applied_table.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def draw(tables: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(190 / 25.4, 80 / 25.4), sharey=True)
    panels = [
        ("a", "Leaf (LAD)", [("S_LAD", "Applied", "-", "#1b5e9e")]),
        ("b", "Wood (WAD)", [("S_WAD_as_applied", "Applied", "-", "#1b5e9e"),
                             ("S_WAD_registered", "Registered refit", "--", "#b3541e")]),
        ("c", "Plant (PAD)", [("S_PAD", "Applied", "-", "#1b5e9e")]),
    ]
    for ax, (letter, title, series) in zip(axes, panels):
        for column, label, style, colour in series:
            s = tables[column].dropna()
            ax.plot(s.values, s.index, style, color=colour, marker="o", markersize=2.5,
                    linewidth=1.1, label=label)
        ax.axvline(1.0, color="0.45", linewidth=0.7, linestyle=":")
        ax.axhline(RELIABILITY_LIMIT_Z, color="0.25", linewidth=0.7, linestyle="-.")
        ax.set_title(f"{letter}  {title}", loc="left", fontsize=8)
        ax.set_xlabel("S(z)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        if len(series) > 1:
            ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    axes[0].set_ylabel("z, scanner project frame (m)", fontsize=8)
    axes[0].annotate("reference not relied on above", xy=(0.03, RELIABILITY_LIMIT_Z + 0.12),
                     xycoords=("axes fraction", "data"), fontsize=6, color="0.25")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"sh_applied_tables.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    tables = load_tables()
    write_tables(tables)
    draw(tables)
    print(tables.round(3).to_string())


if __name__ == "__main__":
    main()
