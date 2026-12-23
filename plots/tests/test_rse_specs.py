"""RSE (Elsevier Remote Sensing of Environment) figure-spec tests.

Validates the fn-3 Wave D retarget of the figure pipeline from Nature Plants
to RSE specs:

  * Column widths are RSE-legal: 90 mm (single), 140 mm (1.5-col), 190 mm
    (double). No Nature 183/89 mm widths remain.
  * Output formats include the RSE-preferred TIFF + EPS (plus png/svg/pdf).
  * Raster dpi >= 300 (>= 500 for the pure line-art workflow figure).
  * No configured font size below the RSE 7 pt minimum, and no hardcoded
    rendered-text size literal below 7 pt in the figure modules.
  * The bundled Harding Text Web serif override is disabled so the
    configured sans-serif family (Arial) applies.
  * save_figure() applies the raster dpi to TIFF (not just PNG).
"""

import re
import sys
from pathlib import Path

import pytest

_PLOTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(_PLOTS_DIR))
import plot_utils as pu  # noqa: E402

CFG = pu.load_config(_PLOTS_DIR / "config.yaml")

# Legal RSE column widths (mm).
_RSE_WIDTHS = {90, 140, 190}

# Per-figure config sections that carry a figsize_mm.
_FIGURE_KEYS = [
    "figure1", "figure2", "figure3", "figure4", "figure5", "figure6",
    "figure_s_five_tier", "figure_ed1_ssim", "figure_ed2_hemiphoto",
    "figure_s_snap_lai",
]

# Figure modules whose source we sweep for sub-7 pt literals.
_FIGURE_MODULES = sorted(
    p.name for p in _PLOTS_DIR.glob("fig*.py")
)


# ── Output formats ────────────────────────────────────────────────────

def test_output_formats_include_tiff_and_eps():
    formats = CFG["output"]["formats"]
    for required in ("png", "svg", "pdf", "tiff", "eps"):
        assert required in formats, f"RSE requires output format '{required}'"


def test_raster_dpi_at_least_300():
    assert CFG["output"]["dpi"] >= 300, "RSE requires >= 300 dpi for raster output"


def test_line_art_workflow_dpi_at_least_500():
    # Figure 4 is a pure HTML/CSS line-art workflow: RSE wants >= 500 dpi.
    fig4_dpi = CFG["figure4"].get("dpi", CFG["output"]["dpi"])
    assert fig4_dpi >= 500, "Line-art workflow (fig4) should be >= 500 dpi"


# ── Column widths ─────────────────────────────────────────────────────

@pytest.mark.parametrize("fig_key", _FIGURE_KEYS)
def test_figure_width_is_rse_legal(fig_key):
    width = CFG[fig_key]["figsize_mm"][0]
    assert width in _RSE_WIDTHS, (
        f"{fig_key}: width {width} mm is not an RSE column width "
        f"(allowed: {sorted(_RSE_WIDTHS)})"
    )


def test_no_nature_widths_remain():
    # Nature double-column 183 mm / single 89/90... 90 is shared with RSE, so
    # only flag the unambiguous Nature 183 mm width.
    for fig_key in _FIGURE_KEYS:
        width = CFG[fig_key]["figsize_mm"][0]
        assert width != 183, f"{fig_key}: Nature 183 mm width still present"


# ── Typography ────────────────────────────────────────────────────────

def test_font_family_is_sans_serif():
    assert CFG["typography"]["font_family"] in ("Arial", "Helvetica"), (
        "RSE requires a sans-serif family (Arial/Helvetica)"
    )


def test_config_font_sizes_at_least_7pt():
    typo = CFG["typography"]
    for key in ("title_size", "label_size", "tick_size", "legend_size",
                "annotation_size", "panel_label_size"):
        assert typo[key] >= 7, (
            f"typography.{key} = {typo[key]} pt is below the RSE 7 pt minimum"
        )


def test_harding_font_override_disabled():
    # The Harding serif font must NOT force-override the configured family.
    src = (_PLOTS_DIR / "plot_utils.py").read_text()
    # The old override reassigned family to the Harding face inside an
    # `if _HARDING_FONT.exists():` block. Assert no such reassignment remains.
    assert 'family = "Harding Text Web"' not in src, (
        "Harding font override still reassigns the font family"
    )
    assert "fm.fontManager.addfont(str(_HARDING_FONT))" not in src, (
        "Harding font is still being registered/forced"
    )


def test_setup_typography_applies_config_family():
    import matplotlib.pyplot as plt
    pu.setup_typography(CFG)
    # The configured family must be first in the sans-serif fallback chain.
    assert plt.rcParams["font.sans-serif"][0] == CFG["typography"]["font_family"]


# ── No sub-7 pt rendered-text literals in figure modules ───────────────

# Matches fontsize=N, labelsize=N, set_fontsize(N), _fp(N).
_SIZE_LITERAL = re.compile(
    r"(?:font|label)size\s*=\s*(\d+(?:\.\d+)?)"
    r"|set_fontsize\(\s*(\d+(?:\.\d+)?)\s*\)"
    r"|_fp\(\s*(\d+(?:\.\d+)?)\s*\)"
)


@pytest.mark.parametrize("module", _FIGURE_MODULES)
def test_no_sub_7pt_text_literals(module):
    src = (_PLOTS_DIR / module).read_text()
    offenders = []
    for lineno, line in enumerate(src.splitlines(), start=1):
        for m in _SIZE_LITERAL.finditer(line):
            val = next(g for g in m.groups() if g is not None)
            if float(val) < 7:
                offenders.append((lineno, val, line.strip()))
    assert not offenders, (
        f"{module}: rendered-text size literals below 7 pt: {offenders}"
    )


# ── save_figure raster dpi handling ────────────────────────────────────

def test_save_figure_writes_tiff_at_dpi(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    cfg = {
        "output": {
            "directory": str(tmp_path),
            "formats": ["tiff", "eps"],
            "dpi": 600,
            "transparent_background": False,
        }
    }
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1])
    saved = pu.save_figure(fig, "rse_dpi_probe", cfg)
    plt.close(fig)

    names = {p.name for p in saved}
    assert "rse_dpi_probe.tiff" in names
    assert "rse_dpi_probe.eps" in names

    tiff_path = tmp_path / "rse_dpi_probe.tiff"
    eps_path = tmp_path / "rse_dpi_probe.eps"
    assert tiff_path.exists() and tiff_path.stat().st_size > 1000
    assert eps_path.exists() and eps_path.stat().st_size > 100

    # TIFF must carry the configured raster dpi.
    with Image.open(tiff_path) as im:
        dpi = im.info.get("dpi")
        assert dpi is not None, "TIFF has no dpi tag"
        assert round(dpi[0]) == 600, f"TIFF dpi {dpi} != configured 600"
