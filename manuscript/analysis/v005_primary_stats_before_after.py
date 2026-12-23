#!/usr/bin/env python3
"""Before/after of every exported manuscript statistic when the plot pipeline
reads the corrected primary whole-plot run instead of the published one.

Runs ``plots/stats_exporter.export_computed_values`` twice into temporary
directories, once with ``plots/config.yaml`` as committed (whole-plot run
``britz_oak_whole_plot_v004_shared_grid``) and once with ``data.whole_plot_dir``
pointed at ``output/britz_oak_whole_plot_v005_boundary_taper``. Nothing under
``manuscript/computed/*.tex`` is overwritten and no figure is generated.

Writes ``manuscript/computed/v005_primary_stats_before_after.csv`` with one row
per exported value: name, committed value, value from the published run as
re-exported now, value from the v005 primary run, and whether it changed.

The subplot run (``data.transect_dir``) is left as committed in both passes.
The v005 whole-plot runs applied a wood table fitted across a 0.75 m datum
offset, so the wood values in the "v005" column are as run, not corrected.

Usage:  python manuscript/analysis/v005_primary_stats_before_after.py
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "plots"))

import plot_utils as pu  # noqa: E402
import stats_exporter as se  # noqa: E402

COMPUTED = ROOT / "manuscript" / "computed"
V005_PRIMARY = ROOT / "output" / "britz_oak_whole_plot_v005_boundary_taper"
OUT = COMPUTED / "v005_primary_stats_before_after.csv"


def export(whole_plot_dir: Path | None, target: Path) -> dict[str, str]:
    cfg = pu.load_config(ROOT / "plots" / "config.yaml")
    if whole_plot_dir is not None:
        cfg["data"]["whole_plot_dir"] = str(whole_plot_dir)
    se._computed_dir = lambda _cfg: target
    se.export_computed_values(cfg)
    return {p.name: p.read_text(encoding="utf8").strip() for p in sorted(target.glob("*.tex"))}


def main() -> None:
    if not (V005_PRIMARY / "all_trees_combined_density.csv").is_file():
        sys.exit(f"missing run output: {V005_PRIMARY}")
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        published = export(None, Path(a))
        primary = export(V005_PRIMARY, Path(b))
    rows = []
    for name in sorted(published):
        committed_path = COMPUTED / name
        committed = committed_path.read_text(encoding="utf8").strip() if committed_path.is_file() else ""
        rows.append([name[:-4], committed, published[name], primary.get(name, ""),
                     "changed" if published[name] != primary.get(name) else "same"])
    with OUT.open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["value", "committed", "published_run_v004_shared_grid",
                    "primary_run_v005_boundary_taper", "status"])
        w.writerows(rows)
    changed = [r for r in rows if r[4] == "changed"]
    drift = [r for r in rows if r[1] != r[2]]
    print(f"{len(rows)} values, {len(changed)} changed, {len(drift)} differ from the committed file")
    for r in changed:
        print(f"  {r[0]}: {r[2]} -> {r[3]}")


if __name__ == "__main__":
    main()
