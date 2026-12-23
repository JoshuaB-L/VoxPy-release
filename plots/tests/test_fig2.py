"""Smoke test for Figure 2: Vertical Calibration Panel.

Verifies that the generated Figure 2 outputs exist in every configured RSE
format. Run ``python generate_figures.py --figure 2`` first to (re)produce
them; the test is skipped if outputs are absent so the suite stays runnable
without the (heavy, data-dependent) regeneration step.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import plot_utils as pu  # noqa: E402

CFG = pu.load_config(Path(__file__).parent.parent / "config.yaml")


def test_fig2_outputs_present_in_all_formats():
    out_dir = Path(__file__).parent.parent / CFG["output"]["directory"]
    filename = CFG["figure2"]["filename"]
    primary = out_dir / f"{filename}.png"
    if not primary.exists():
        pytest.skip(
            "Figure 2 not generated yet — run "
            "'python generate_figures.py --figure 2'"
        )
    # Build-essential formats are committed to the repo and must always exist.
    for fmt in ("png", "pdf", "svg"):
        path = out_dir / f"{filename}.{fmt}"
        assert path.exists(), f"Output not found: {path}"
        assert path.stat().st_size > 1000, f"Output too small: {path}"
    # TIFF/EPS are large submission artifacts (gitignored, regenerated on demand);
    # verify them only when a regeneration has produced them.
    for fmt in ("tiff", "eps"):
        path = out_dir / f"{filename}.{fmt}"
        if path.exists():
            assert path.stat().st_size > 1000, f"Output too small: {path}"
