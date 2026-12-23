"""
Figure 4 (manuscript Figure 6/7): VoxPy Processing Workflow Diagram.

Professional HTML/CSS workflow diagram targeting Elsevier Remote Sensing of
Environment (RSE) figure specs. Generates an HTML file plus rasterised
PNG/PDF via Playwright and vector/raster SVG/EPS/TIFF via matplotlib.
Falls back to matplotlib if Playwright is not available.

The HTML uses a fixed ``_DESIGN_PX`` (960 px) coordinate space (body width
and SVG connector viewBoxes). The physical print width is set to the RSE
double-column target (``_RSE_WIDTH_MM`` = 190 mm) at PDF export; the PNG
resolution is set by ``device_scale_factor`` so the rasterised width meets
the configured dpi at 190 mm.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import plot_utils as pu

# Internal HTML/CSS design coordinate width (px). The body and the connector
# SVG viewBoxes are authored against this; it is a layout grid, not a physical
# size. Keep in sync with the ``width: 960px`` body rule and ``viewBox="0 0 960 36"``.
_DESIGN_PX = 960

# RSE double-column physical width target (mm) for the exported figure.
_RSE_WIDTH_MM = 190

# ── Workflow HTML Template ────────────────────────────────────────────

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  :root {
    --c1: #1565C0; --c1-bg: rgba(21,101,192,0.07); --c1-bdr: rgba(21,101,192,0.40);
    --c2: #2E7D32; --c2-bg: rgba(46,125,50,0.07);  --c2-bdr: rgba(46,125,50,0.40);
    --c3: #E65100; --c3-bg: rgba(230,81,0,0.07);   --c3-bdr: rgba(230,81,0,0.40);
    --c4: #6A1B9A; --c4-bg: rgba(106,27,154,0.07);  --c4-bdr: rgba(106,27,154,0.40);
    --c5: #C62828; --c5-bg: rgba(198,40,40,0.07);   --c5-bdr: rgba(198,40,40,0.40);
    --txt: #1a1a2e; --txt2: #48486a; --txt3: #5a5a78;
    --arr: #606080;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    background: #fff;
    font-family: 'Helvetica Neue', Helvetica, Arial, 'Liberation Sans', sans-serif;
    color: var(--txt);
    width: 960px;
  }
  .wrap { padding: 12px 24px 10px; }

  /* Header */
  .hdr { text-align:center; margin-bottom:10px; }
  .hdr h1 { font-weight:700; font-size:1.25rem; color:var(--txt); letter-spacing:-0.02em; }
  .hdr .sub { font-size:0.78rem; font-weight:600; color:var(--txt2);
    letter-spacing:0.10em; text-transform:uppercase; margin-top:2px; }

  /* Legend */
  .leg { display:flex; gap:20px; justify-content:center; margin-bottom:12px; }
  .leg-i { display:flex; align-items:center; gap:5px; font-size:0.78rem;
    font-weight:600; letter-spacing:0.04em; text-transform:uppercase; color:var(--txt2); }
  .ld { width:9px; height:9px; border-radius:2px; }
  .ld.a{background:var(--c1)} .ld.b{background:var(--c2)} .ld.c{background:var(--c3)}
  .ld.d{background:var(--c4)} .ld.e{background:var(--c5)}

  /* Stage rows */
  .stage { display:flex; align-items:stretch; gap:10px; margin-bottom:4px; }
  .stage-nodes { display:flex; gap:10px; flex:1; }
  .arrow-row { display:flex; justify-content:center; gap:10px; margin-bottom:4px; }
  .arrow-down { text-align:center; }
  .arrow-down svg { overflow:visible; }

  /* Nodes */
  .nd { border-radius:8px; padding:9px 13px; border:1.5px solid; flex:1; min-width:0; }
  .nd.t1{border-color:var(--c1-bdr);background:var(--c1-bg)}
  .nd.t2{border-color:var(--c2-bdr);background:var(--c2-bg)}
  .nd.t3{border-color:var(--c3-bdr);background:var(--c3-bg)}
  .nd.t4{border-color:var(--c4-bdr);background:var(--c4-bg)}
  .nd.t5{border-color:var(--c5-bdr);background:var(--c5-bg)}
  .nh { display:flex; align-items:center; gap:5px; margin-bottom:3px; }
  .sn { display:inline-flex; align-items:center; justify-content:center;
    min-width:19px; height:19px; border-radius:4px;
    font-size:0.78rem; font-weight:700; font-family:monospace; color:#fff; }
  .nd.t1 .sn{background:var(--c1)} .nd.t2 .sn{background:var(--c2)}
  .nd.t3 .sn{background:var(--c3)} .nd.t4 .sn{background:var(--c4)}
  .nd.t5 .sn{background:var(--c5)}
  .nl { font-size:0.78rem; font-weight:700; letter-spacing:0.03em; text-transform:uppercase; }
  .nd.t1 .nl{color:var(--c1)} .nd.t2 .nl{color:var(--c2)}
  .nd.t3 .nl{color:var(--c3)} .nd.t4 .nl{color:var(--c4)}
  .nd.t5 .nl{color:var(--c5)}
  .nt { font-size:0.92rem; font-weight:700; color:var(--txt); margin-bottom:1px; }
  .ns { font-size:0.78rem; color:var(--txt3); line-height:1.3; }
  .tg { display:inline-block; margin-top:3px; font-size:0.78rem;
    font-family:monospace; font-weight:600; padding:1px 6px; border-radius:3px; }
  .nd.t1 .tg{background:rgba(21,101,192,0.12);color:var(--c1)}
  .nd.t2 .tg{background:rgba(46,125,50,0.12);color:var(--c2)}
  .nd.t3 .tg{background:rgba(230,81,0,0.12);color:var(--c3)}
  .nd.t4 .tg{background:rgba(106,27,154,0.12);color:var(--c4)}
  .nd.t5 .tg{background:rgba(198,40,40,0.12);color:var(--c5)}

  /* Pictogram icons */
  .ico { font-size:0.9rem; margin-right:3px; opacity:0.7; }

  /* Horizontal arrow between nodes */
  .h-arrow { display:flex; align-items:center; flex-shrink:0; }
  .h-arrow svg { overflow:visible; }

  /* Vertical arrows */
  .v-arrows { display:flex; justify-content:space-around; margin:0 0 4px 0; }
  .v-arrow { text-align:center; }
  .v-arrow svg { overflow:visible; }

  /* Inter-row connector wires */
  .connector-row { position:relative; height:36px; margin:0 0 2px 0; }
  .connector-row svg { position:absolute; left:0; top:0; width:100%; height:100%; overflow:visible; }

  /* START / END labels */
  .endpoint-label {
    display:inline-flex; align-items:center; justify-content:center;
    font-size:0.78rem; font-weight:800; letter-spacing:0.10em;
    text-transform:uppercase; color:#fff; border-radius:5px;
    padding:3px 10px; white-space:nowrap; flex-shrink:0;
  }
  .endpoint-label.start { background:var(--c1); }
  .endpoint-label.end   { background:var(--c5); }

  .al{stroke-width:1.8}
  .al-solid{stroke-width:1.8}
  .ah{fill:var(--arr)}
  .ah-c1{fill:var(--c1)} .ah-c2{fill:var(--c2)} .ah-c3{fill:var(--c3)} .ah-c4{fill:var(--c4)}
</style>
</head>
<body>
<div class="wrap">

  <div class="hdr">
    <h1>VoxPy Processing Workflow</h1>
    <div class="sub">From TLS Data Acquisition to Calibrated Per-Tree Density Outputs</div>
  </div>

  <div class="leg">
    <div class="leg-i"><span class="ld a"></span>Data Acquisition</div>
    <div class="leg-i"><span class="ld b"></span>Preprocessing</div>
    <div class="leg-i"><span class="ld c"></span>VoxPy Processing</div>
    <div class="leg-i"><span class="ld d"></span>Vertical Calibration</div>
    <div class="leg-i"><span class="ld e"></span>Output &amp; Analysis</div>
  </div>

  <!-- Stage 1: Data Acquisition -->
  <div class="stage">
    <span class="endpoint-label start">Start</span>
    <div class="h-arrow">
      <svg width="24" height="14" viewBox="0 0 24 14">
        <line class="al-solid" stroke="var(--c1)" x1="0" y1="7" x2="15" y2="7"/>
        <polygon class="ah-c1" points="15,2 24,7 15,12"/>
      </svg>
    </div>
    <div class="stage-nodes">
      <div class="nd t1">
        <div class="nh"><span class="sn">1</span><span class="nl">TLS Scanning</span></div>
        <div class="nt"><span class="ico">&#x1F4E1;</span>Terrestrial LiDAR</div>
        <div class="ns">RIEGL VZ 600i &middot; 88 positions<br>5&times;5 m grid &middot; 1200 kHz PRR</div>
        <span class="tg">leaf-on &amp; leaf-off scans</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c1)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c1" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t1">
        <div class="nh"><span class="sn">2</span><span class="nl">UAS LiDAR</span></div>
        <div class="nt"><span class="ico">&#x1F681;</span>Airborne Scanning</div>
        <div class="ns">DJI M300 RTK drone<br>YellowScan MapperPlus</div>
        <span class="tg">double-grid flight plan</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c1)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c1" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t1">
        <div class="nh"><span class="sn">3</span><span class="nl">Ground Truth</span></div>
        <div class="nt"><span class="ico">&#x1F33F;</span>Litterfall &amp; LAI</div>
        <div class="ns">13 litter traps (X-pattern)<br>SLA + hemispherical photos</div>
        <span class="tg">target LAI = 2.19</span>
      </div>
    </div>
  </div>

  <!-- Connector: Stage 1 -> Stage 2 (right of row 1 down-left to row 2 left) -->
  <div class="connector-row">
    <svg viewBox="0 0 960 36" preserveAspectRatio="none">
      <defs>
        <marker id="arr-c1c2" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 Z" fill="var(--c2)"/>
        </marker>
      </defs>
      <path d="M 890,0 Q 930,0 930,14 Q 930,28 890,28 L 80,28 Q 50,28 50,36"
            fill="none" stroke="var(--c1)" stroke-width="2"
            stroke-dasharray="none" marker-end="url(#arr-c1c2)"/>
    </svg>
  </div>

  <!-- Stage 2: Preprocessing -->
  <div class="stage">
    <div class="stage-nodes">
      <div class="nd t2">
        <div class="nh"><span class="sn">4</span><span class="nl">Registration</span></div>
        <div class="nt"><span class="ico">&#x1F4CD;</span>Point Cloud Alignment</div>
        <div class="ns">Multi-station adjust<br>RiSCAN PRO &middot; RTK SAPOS</div>
        <span class="tg">cm-scale precision</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c2)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c2" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t2">
        <div class="nh"><span class="sn">5</span><span class="nl">Tree Extraction</span></div>
        <div class="nt"><span class="ico">&#x1F332;</span>Individual Segmentation</div>
        <div class="ns">TreeAnalyzer stem export<br>Octree downsample &rarr; 10 mm</div>
        <span class="tg">526 trees segmented</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c2)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c2" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t2">
        <div class="nh"><span class="sn">6</span><span class="nl">Classification</span></div>
        <div class="nt"><span class="ico">&#x1F343;</span>Leaf&ndash;Wood Separation</div>
        <div class="ns">KD-tree seasonal subtraction<br>Leaf-off &minus; leaf-on (20 mm)</div>
        <span class="tg">high-confidence segmentation</span>
      </div>
    </div>
  </div>

  <!-- Connector: Stage 2 -> Stage 3 (right of row 2 down-left to row 3 left) -->
  <div class="connector-row">
    <svg viewBox="0 0 960 36" preserveAspectRatio="none">
      <defs>
        <marker id="arr-c2c3" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 Z" fill="var(--c3)"/>
        </marker>
      </defs>
      <path d="M 890,0 Q 930,0 930,14 Q 930,28 890,28 L 80,28 Q 50,28 50,36"
            fill="none" stroke="var(--c2)" stroke-width="2"
            marker-end="url(#arr-c2c3)"/>
    </svg>
  </div>

  <!-- Stage 3: VoxPy Processing -->
  <div class="stage">
    <div class="stage-nodes">
      <div class="nd t3">
        <div class="nh"><span class="sn">7</span><span class="nl">Voxelisation</span></div>
        <div class="nt"><span class="ico">&#x1F4E6;</span>3D Voxel Grid</div>
        <div class="ns">0.25 m voxels &middot; floor-aligned<br>Point &rarr; voxel assignment</div>
        <span class="tg">shared grid across trees</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c3)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c3" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t3">
        <div class="nh"><span class="sn">8</span><span class="nl">Density Calculation</span></div>
        <div class="nt"><span class="ico">&#x1F4CA;</span>LAD &middot; WAD &middot; PAD</div>
        <div class="ns">Point count / voxel volume<br>Min. 20 points per voxel</div>
        <span class="tg">direct density approach</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c3)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c3" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t3">
        <div class="nh"><span class="sn">9</span><span class="nl">Global Scaling</span></div>
        <div class="nt"><span class="ico">&#x2696;</span>2D Scaling Factor</div>
        <div class="ns">Target LAI from litter traps<br>k = A<sub>total</sub> &middot; LAI / N<sub>points</sub></div>
        <span class="tg">area-conserving calibration</span>
      </div>
    </div>
  </div>

  <!-- Connector: Stage 3 -> Stage 4 (right of row 3 down-left to row 4 left) -->
  <div class="connector-row">
    <svg viewBox="0 0 960 36" preserveAspectRatio="none">
      <defs>
        <marker id="arr-c3c4" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 Z" fill="var(--c4)"/>
        </marker>
      </defs>
      <path d="M 890,0 Q 930,0 930,14 Q 930,28 890,28 L 80,28 Q 50,28 50,36"
            fill="none" stroke="var(--c3)" stroke-width="2"
            marker-end="url(#arr-c3c4)"/>
    </svg>
  </div>

  <!-- Stage 4: Vertical Calibration -->
  <div class="stage">
    <div class="stage-nodes">
      <div class="nd t4">
        <div class="nh"><span class="sn">10</span><span class="nl">Reference Model</span></div>
        <div class="nt"><span class="ico">&#x1F50D;</span>VoxLAD Comparison</div>
        <div class="ns">TLS ray-tracing profiles<br>Height-layer density overlap</div>
        <span class="tg">per-density-type calibration</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c4)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c4" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t4">
        <div class="nh"><span class="sn">11</span><span class="nl">Factor Derivation</span></div>
        <div class="nt"><span class="ico">&#x1F4D0;</span>Height-Specific Scaling</div>
        <div class="ns">Per-height correction factors<br>Boundary taper interpolation</div>
        <span class="tg">C1-continuous extrapolation</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c4)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah-c4" points="15,2 24,7 15,12"/>
        </svg>
      </div>
      <div class="nd t4">
        <div class="nh"><span class="sn">12</span><span class="nl">Apply Calibration</span></div>
        <div class="nt"><span class="ico">&#x2705;</span>Vertical Correction</div>
        <div class="ns">Height-specific factors applied<br>Preserve profile shape &amp; total</div>
        <span class="tg">per-tree calibration</span>
      </div>
    </div>
  </div>

  <!-- Connector: Stage 4 -> Stage 5 (right of row 4 down-left to row 5 left) -->
  <div class="connector-row">
    <svg viewBox="0 0 960 36" preserveAspectRatio="none">
      <defs>
        <marker id="arr-c4c5" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 Z" fill="var(--c5)"/>
        </marker>
      </defs>
      <path d="M 890,0 Q 930,0 930,14 Q 930,28 890,28 L 80,28 Q 50,28 50,36"
            fill="none" stroke="var(--c4)" stroke-width="2"
            marker-end="url(#arr-c4c5)"/>
    </svg>
  </div>

  <!-- Stage 5: Output & Analysis -->
  <div class="stage">
    <div class="stage-nodes">
      <div class="nd t5">
        <div class="nh"><span class="sn">13</span><span class="nl">Per-Tree Metrics</span></div>
        <div class="nt"><span class="ico">&#x1F333;</span>Structural Parameters</div>
        <div class="ns">LAI &middot; WAI &middot; PAI per tree<br>Height &middot; DBH &middot; Crown volume</div>
        <span class="tg">548 trees characterised</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c5)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah" points="15,2 24,7 15,12" fill="var(--c5)"/>
        </svg>
      </div>
      <div class="nd t5">
        <div class="nh"><span class="sn">14</span><span class="nl">Vertical Profiles</span></div>
        <div class="nt"><span class="ico">&#x1F4C8;</span>Multi-Scale Comparison</div>
        <div class="ns">Subplot + whole-plot profiles<br>Global vs calibrated vs VoxLAD</div>
        <span class="tg">validation &amp; quality assessment</span>
      </div>
      <div class="h-arrow">
        <svg width="24" height="14" viewBox="0 0 24 14">
          <line class="al-solid" stroke="var(--c5)" x1="0" y1="7" x2="15" y2="7"/>
          <polygon class="ah" points="15,2 24,7 15,12" fill="var(--c5)"/>
        </svg>
      </div>
      <div class="nd t5">
        <div class="nh"><span class="sn">15</span><span class="nl">Area Index Framework</span></div>
        <div class="nt"><span class="ico">&#x1F310;</span>Multi-Platform Comparison</div>
        <div class="ns">Satellite &middot; Ground truth &middot; LiDAR<br>9 methods &middot; ensemble validation</div>
        <span class="tg">cross-platform benchmarking</span>
      </div>
    </div>
    <div class="h-arrow">
      <svg width="24" height="14" viewBox="0 0 24 14">
        <line class="al-solid" stroke="var(--c5)" x1="0" y1="7" x2="15" y2="7"/>
        <polygon points="15,2 24,7 15,12" fill="var(--c5)"/>
      </svg>
    </div>
    <span class="endpoint-label end">End</span>
  </div>

</div>
</body>
</html>"""


def generate(cfg: Dict[str, Any]) -> None:
    """Generate Figure 3 and save as HTML + rasterised formats.

    Args:
        cfg: Full configuration dictionary.
    """
    fig3_cfg = cfg.get("figure4", {})
    if not fig3_cfg.get("enabled", True):
        print("Figure 4 disabled in config — skipping.")
        return

    print("\n── Figure 4: VoxPy Processing Workflow ──")

    out_cfg = cfg.get("output", {})
    out_dir = Path(out_cfg.get("directory", "output/figures"))
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = fig3_cfg.get("filename", "fig3_voxpy_workflow")

    # Save HTML
    html_path = out_dir / f"{filename}.html"
    html_path.write_text(_HTML_TEMPLATE, encoding="utf-8")
    print(f"  Saved: {html_path}  ({html_path.stat().st_size / 1024:.0f} KB)")

    # Try Playwright for high-quality rasterisation.
    formats = out_cfg.get("formats", ["png"])
    # Pure line-art figure: prefer the per-figure dpi (RSE ≥500 line-art),
    # falling back to the global output dpi.
    dpi = fig3_cfg.get("dpi", out_cfg.get("dpi", 300))

    # Route formats by renderer:
    #   - Playwright (the faithful HTML/CSS render): PNG + PDF.
    #   - matplotlib fallback (vector flowchart): SVG, EPS, TIFF and any other.
    playwright_formats = [f for f in formats if f in ("png", "pdf")]
    mpl_formats = [f for f in formats if f in ("svg", "eps", "tiff", "tif")]

    if playwright_formats and _has_playwright():
        _render_with_playwright(html_path, out_dir, filename, playwright_formats, dpi)
    elif playwright_formats:
        print("  Playwright not available — attempting wkhtmltoimage fallback")
        if not _render_with_wkhtml(html_path, out_dir, filename, playwright_formats):
            print("  wkhtmltoimage not available — generating matplotlib fallback")
            _render_matplotlib_fallback(cfg, out_dir, filename, playwright_formats)

    # HTML is not a vector/print format — emit SVG/EPS/TIFF via matplotlib.
    if mpl_formats:
        print(f"  Generating {', '.join(mpl_formats)} via matplotlib (vector/raster output)")
        _render_matplotlib_fallback(cfg, out_dir, filename, mpl_formats)

    print("  Figure 4 complete.")


def _has_playwright() -> bool:
    """Check if Playwright is available."""
    try:
        from playwright.sync_api import sync_playwright
        return True
    except ImportError:
        return False


def _render_with_playwright(
    html_path: Path, out_dir: Path, filename: str,
    formats: List[str], dpi: int,
) -> None:
    """Render HTML to PNG/PDF using Playwright at the RSE 190 mm width.

    The viewport width is the fixed ``_DESIGN_PX`` HTML design grid. The PNG
    is rasterised so its pixel width equals ``_RSE_WIDTH_MM`` at ``dpi`` (via
    ``device_scale_factor``); the PDF page width is set to ``_RSE_WIDTH_MM`` mm
    so the printed figure is exactly RSE double-column width.
    """
    from playwright.sync_api import sync_playwright

    # device_scale_factor maps the _DESIGN_PX-wide layout to a raster whose
    # width equals _RSE_WIDTH_MM at the requested dpi.
    target_px = (_RSE_WIDTH_MM / 25.4) * dpi
    scale = target_px / _DESIGN_PX

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-web-security",
                                          "--font-render-hinting=none"])
        page = browser.new_page(
            viewport={"width": _DESIGN_PX, "height": 800},
            device_scale_factor=scale,
        )
        page.goto(f"file://{html_path.resolve()}", wait_until="domcontentloaded")
        page.wait_for_timeout(1000)

        # Get content height
        height = page.evaluate("document.body.scrollHeight")
        page.set_viewport_size({"width": _DESIGN_PX, "height": height + 40})
        page.wait_for_timeout(200)

        # PDF height scaled to the RSE physical width, preserving aspect ratio.
        pdf_h_mm = _RSE_WIDTH_MM * (height + 40) / _DESIGN_PX

        for fmt in formats:
            path = out_dir / f"{filename}.{fmt}"
            try:
                if fmt == "png":
                    # Clip to body content to avoid font-loading hang
                    page.screenshot(
                        path=str(path), full_page=True,
                        timeout=15000,
                        animations="disabled",
                    )
                elif fmt == "pdf":
                    page.pdf(path=str(path), width=f"{_RSE_WIDTH_MM}mm",
                             height=f"{pdf_h_mm:.2f}mm",
                             print_background=True)
            except Exception as e:
                print(f"  Warning: Playwright {fmt} failed: {e}")
                continue
            if path.exists():
                print(f"  Saved: {path}  ({path.stat().st_size / 1024:.0f} KB)")

        browser.close()


def _render_with_wkhtml(
    html_path: Path, out_dir: Path, filename: str, formats: List[str],
) -> bool:
    """Render HTML to PNG using wkhtmltoimage."""
    wkhtml = shutil.which("wkhtmltoimage")
    if not wkhtml:
        return False

    for fmt in formats:
        if fmt not in ("png",):
            continue
        path = out_dir / f"{filename}.{fmt}"
        try:
            subprocess.run(
                [wkhtml, "--width", str(_DESIGN_PX), "--quality", "95",
                 str(html_path), str(path)],
                capture_output=True, timeout=30,
            )
            if path.exists():
                print(f"  Saved: {path}  ({path.stat().st_size / 1024:.0f} KB)")
        except Exception as e:
            print(f"  wkhtmltoimage failed: {e}")

    return True


def _render_matplotlib_fallback(
    cfg: Dict[str, Any], out_dir: Path, filename: str, formats: List[str],
) -> None:
    """Minimal matplotlib fallback when browser rendering is unavailable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    pu.setup_typography(cfg)

    f4 = cfg.get("figure4", {})
    figsize_mm = f4.get("figsize_mm", [190, 110])
    fig, ax = plt.subplots(
        figsize=(pu.mm_to_inches(figsize_mm[0]), pu.mm_to_inches(figsize_mm[1]))
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    stages = [
        ("1. Data Acquisition", ["TLS Scanning", "UAS LiDAR", "Ground Truth"], "#1565C0"),
        ("2. Preprocessing", ["Registration", "Tree Extraction", "Leaf-Wood Classification"], "#2E7D32"),
        ("3. VoxPy Processing", ["Voxelisation", "Density Calculation", "Global Scaling"], "#E65100"),
        ("4. Vertical Calibration", ["Reference Model", "Factor Derivation", "Apply Calibration"], "#6A1B9A"),
        ("5. Output & Analysis", ["Per-Tree Metrics", "Vertical Profiles", "Area Index Framework"], "#C62828"),
    ]

    n_stages = len(stages)
    for si, (stage_label, nodes, colour) in enumerate(stages):
        y = 0.92 - si * 0.17
        ax.text(0.03, y, stage_label, fontsize=7, fontweight="bold",
                color=colour, va="center")
        for ni, node in enumerate(nodes):
            x = 0.25 + ni * 0.25
            box = FancyBboxPatch(
                (x - 0.09, y - 0.04), 0.18, 0.08,
                boxstyle="round,pad=0.01",
                facecolor=colour, alpha=0.08,
                edgecolor=colour, linewidth=0.8,
            )
            ax.add_patch(box)
            ax.text(x, y, node, fontsize=7, ha="center", va="center",
                    color=colour, fontweight="bold")

        # Inter-row connecting wire (right end -> down -> left start of next row)
        if si < n_stages - 1:
            next_colour = stages[si + 1][2]
            y_bot = y - 0.04
            y_next = 0.92 - (si + 1) * 0.17 + 0.04
            x_right = 0.25 + 2 * 0.25 + 0.09
            x_left = 0.25 - 0.09
            mid_y = (y_bot + y_next) / 2
            # Curved path: right of last node -> down -> left of first node next row
            ax.annotate("", xy=(x_left, y_next), xytext=(x_right, y_bot),
                        arrowprops=dict(arrowstyle="-|>", color=colour,
                                        lw=1.2,
                                        connectionstyle="arc3,rad=0.3"))

    # START label
    y_start = 0.92
    start_box = FancyBboxPatch(
        (0.12, y_start - 0.025), 0.065, 0.05,
        boxstyle="round,pad=0.005", facecolor="#1565C0", edgecolor="none",
    )
    ax.add_patch(start_box)
    ax.text(0.1525, y_start, "START", fontsize=7, ha="center", va="center",
            color="white", fontweight="bold")

    # END label
    y_end = 0.92 - 4 * 0.17
    end_box = FancyBboxPatch(
        (0.82, y_end - 0.025), 0.055, 0.05,
        boxstyle="round,pad=0.005", facecolor="#C62828", edgecolor="none",
    )
    ax.add_patch(end_box)
    ax.text(0.8475, y_end, "END", fontsize=7, ha="center", va="center",
            color="white", fontweight="bold")

    fig.suptitle("VoxPy Processing Workflow", fontsize=10, fontweight="bold")

    # Pure line-art: prefer per-figure dpi (RSE ≥500), else global output dpi.
    fb_dpi = f4.get("dpi", cfg.get("output", {}).get("dpi", 300))
    for fmt in formats:
        path = out_dir / f"{filename}.{fmt}"
        fig.savefig(path, format=fmt, bbox_inches="tight", pad_inches=0.05,
                    dpi=fb_dpi)
        print(f"  Saved: {path}  ({path.stat().st_size / 1024:.0f} KB)")

    plt.close(fig)
