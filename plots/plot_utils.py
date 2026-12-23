"""
Shared plotting utilities for VoxPy publication figures.

Provides colour palettes, typography setup, figure export, and
Elsevier Remote Sensing of Environment (RSE)–compliant styling helpers.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import yaml


# ── Colour Palettes ──────────────────────────────────────────────────

PALETTES: Dict[str, Dict[str, str]] = {
    "nature_muted": {
        "global_scaling":        "#4878CF",   # Steel blue
        "vertical_calibration":  "#D65F5F",   # Muted red
        "reference_model":       "#6ACC65",   # Soft green
        "transect_accent":       "#333333",   # Near-black (solid lines)
        "whole_plot_accent":     "#888888",   # Mid-grey (dashed lines)
        "highlight":             "#B47CC7",   # Muted purple
        "secondary":             "#C4AD66",   # Muted gold
        "neutral":               "#AAAAAA",   # Light grey
    },
    "nature_bold": {
        "global_scaling":        "#0072B2",
        "vertical_calibration":  "#D55E00",
        "reference_model":       "#009E73",
        "transect_accent":       "#000000",
        "whole_plot_accent":     "#666666",
        "highlight":             "#CC79A7",
        "secondary":             "#E69F00",
        "neutral":               "#999999",
    },
    "colourblind_safe": {
        "global_scaling":        "#0072B2",
        "vertical_calibration":  "#E69F00",
        "reference_model":       "#009E73",
        "transect_accent":       "#000000",
        "whole_plot_accent":     "#56B4E9",
        "highlight":             "#CC79A7",
        "secondary":             "#F0E442",
        "neutral":               "#999999",
    },
    "greyscale": {
        "global_scaling":        "#333333",
        "vertical_calibration":  "#777777",
        "reference_model":       "#AAAAAA",
        "transect_accent":       "#000000",
        "whole_plot_accent":     "#555555",
        "highlight":             "#999999",
        "secondary":             "#BBBBBB",
        "neutral":               "#CCCCCC",
    },
}


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load and return the YAML configuration dictionary.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as fh:
        return yaml.safe_load(fh)


def get_palette(cfg: Dict[str, Any]) -> Dict[str, str]:
    """Resolve the colour palette from config, applying overrides.

    Args:
        cfg: Full configuration dictionary.

    Returns:
        Dictionary mapping role names to hex colour strings.
    """
    colour_cfg = cfg.get("colours", {})
    name = colour_cfg.get("palette_name", "nature_muted")

    if name == "custom":
        custom = colour_cfg.get("custom_colours", [])
        if not custom:
            warnings.warn("palette_name='custom' but custom_colours is empty; "
                          "falling back to nature_muted")
            palette = dict(PALETTES["nature_muted"])
        else:
            keys = list(PALETTES["nature_muted"].keys())
            palette = {k: c for k, c in zip(keys, custom)}
    else:
        if name not in PALETTES:
            warnings.warn(f"Unknown palette '{name}'; falling back to nature_muted")
            name = "nature_muted"
        palette = dict(PALETTES[name])

    # Apply per-role overrides
    for role in palette:
        override = colour_cfg.get(role)
        if override:
            palette[role] = override

    return palette


# ── Typography ────────────────────────────────────────────────────────

# RSE house style: sans-serif (Arial preferred, Helvetica fallback).
_FONT_FALLBACKS = ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]

# Harding Text Web font path (relative to this file). Retained for reference
# only — DISABLED for the RSE reformat: RSE requires sans-serif (Arial), and
# the bundled Harding Text Web (serif) used to force-override the config
# ``font_family``. See fn-3 Wave D.
_HARDING_FONT = Path(__file__).parent / "font" / "Harding Text Web Regular Regular" / "Harding Text Web Regular Regular.ttf"


def setup_typography(cfg: Dict[str, Any]) -> None:
    """Configure matplotlib rcParams for the Elsevier RSE house style.

    Uses the sans-serif ``font_family`` from config (Arial), falling back
    to Helvetica/DejaVu Sans. The bundled Harding Text Web override is
    intentionally disabled so the configured sans-serif family applies.

    Args:
        cfg: Full configuration dictionary.
    """
    typo = cfg.get("typography", {})
    family = typo.get("font_family", "Arial")

    # NOTE (RSE reformat / fn-3 Wave D): the Harding Text Web font override is
    # DISABLED. RSE requires a sans-serif family; the bundled Harding Text Web
    # is a serif face and previously force-overrode the configured family.
    # The config ``font_family`` (Arial) now applies directly.

    # Build fallback chain with user choice first
    fallback = [family] + [f for f in _FONT_FALLBACKS if f != family]

    plt.rcParams.update({
        "font.family":       "sans-serif",
        "font.sans-serif":   fallback,
        "font.size":         typo.get("label_size", 8),
        "axes.titlesize":    typo.get("title_size", 10),
        "axes.labelsize":    typo.get("label_size", 8),
        "xtick.labelsize":   typo.get("tick_size", 7),
        "ytick.labelsize":   typo.get("tick_size", 7),
        "legend.fontsize":   typo.get("legend_size", 7),
        "figure.titlesize":  typo.get("title_size", 10),
        # Nature style tweaks
        "axes.linewidth":    0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size":  3,
        "ytick.major.size":  3,
        "xtick.direction":   "out",
        "ytick.direction":   "out",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "legend.frameon":    False,
        "figure.dpi":        cfg.get("output", {}).get("dpi", 300),
        "savefig.dpi":       cfg.get("output", {}).get("dpi", 300),
        "savefig.bbox":      "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype":      42,   # Editable text in PDF
        "ps.fonttype":       42,
        "svg.fonttype":      "none",  # Text as editable text in SVG, not paths
    })


def add_panel_label(
    ax: matplotlib.axes.Axes,
    label: str,
    cfg: Dict[str, Any],
    x: float = -0.08,
    y: float = 1.05,
) -> None:
    """Add a Nature-style panel label (a), (b), ... to an axes.

    Args:
        ax: Matplotlib axes to label.
        label: Label text, e.g. "a" or "(a)".
        cfg: Full configuration dictionary.
        x: Horizontal position in axes fraction.
        y: Vertical position in axes fraction.
    """
    typo = cfg.get("typography", {})
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=typo.get("panel_label_size", 12),
        fontweight=typo.get("panel_label_weight", "bold"),
        va="bottom", ha="right",
    )


# ── Figure Export ─────────────────────────────────────────────────────

def mm_to_inches(mm: float) -> float:
    """Convert millimetres to inches."""
    return mm / 25.4


def save_figure(
    fig: matplotlib.figure.Figure,
    filename: str,
    cfg: Dict[str, Any],
) -> List[Path]:
    """Save a figure in all configured formats.

    Args:
        fig: Matplotlib figure to save.
        filename: Base filename (without extension).
        cfg: Full configuration dictionary.

    Returns:
        List of saved file paths.
    """
    out_cfg = cfg.get("output", {})
    out_dir = Path(out_cfg.get("directory", "output/figures"))
    out_dir.mkdir(parents=True, exist_ok=True)

    formats = out_cfg.get("formats", ["png"])
    transparent = out_cfg.get("transparent_background", False)
    dpi = out_cfg.get("dpi", 300)

    # Raster formats need an explicit dpi (RSE: ≥300). Vector formats
    # (pdf/svg/eps/ps) are resolution-independent and take dpi=None.
    raster_formats = {"png", "tif", "tiff", "jpg", "jpeg"}

    saved: List[Path] = []
    for fmt in formats:
        path = out_dir / f"{filename}.{fmt}"
        fig.savefig(
            path,
            format=fmt,
            dpi=dpi if fmt in raster_formats else None,
            transparent=transparent,
            bbox_inches="tight",
            pad_inches=0.05,
        )
        saved.append(path)
        print(f"  Saved: {path}  ({path.stat().st_size / 1024:.0f} KB)")

    return saved


def create_figure(
    figsize_mm: Sequence[float],
    nrows: int = 1,
    ncols: int = 1,
    **kwargs: Any,
) -> Tuple[matplotlib.figure.Figure, Any]:
    """Create a figure with size specified in millimetres.

    Args:
        figsize_mm: (width_mm, height_mm).
        nrows: Number of subplot rows.
        ncols: Number of subplot columns.
        **kwargs: Passed to plt.subplots().

    Returns:
        (fig, axes) tuple.
    """
    w = mm_to_inches(figsize_mm[0])
    h = mm_to_inches(figsize_mm[1])
    return plt.subplots(nrows, ncols, figsize=(w, h), **kwargs)
