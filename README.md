# VoxPy v7 - Voxel-Based Point Cloud Density Analysis

> Advanced 3D voxelization for calculating LAD, WAD, and PAD from LiDAR point cloud data with vertical profile calibration

> **Data:** all input data are at Zenodo, https://doi.org/10.5281/zenodo.25241797. See [Data and reproducing the results of the paper](#data-and-reproducing-the-results-of-the-paper).

**Author:** Joshua Brook-Lawson ([@JoshuaB-L](https://github.com/JoshuaB-L)) | **Version:** 7.004 | **License:** GNU AGPL v3.0

VoxPy v7 is a Python-based tool for analyzing terrestrial and airborne LiDAR point cloud data to calculate vegetation density metrics. It processes classified point clouds (leaf/wood separation) to generate Leaf Area Density (LAD), Wood Area Density (WAD), and Plant Area Density (PAD) profiles essential for ecological modeling and urban climate simulations.

## What's New in v7.004

Version 7.004 fixes three bugs in the vertical profile calibration pipeline that caused incorrect scaling factors, particularly when processing point clouds with outlier points above the canopy. These fixes substantially improve the accuracy of calibrated density profiles.

### Bug Fixes

#### 1. Configurable minimum voxel point threshold (`min_voxel_points`)

**Problem:** Sparse voxels with very few LiDAR returns (e.g., above the canopy from noise or atmospheric returns) produced unreliable density estimates. These unreliable values propagated into the vertical calibration, causing extreme scaling factors (e.g., 743x, 1588x).

**Fix:** Added a configurable `min_voxel_points` parameter (default: 3) under the `density` section. Voxels with fewer points than this threshold are set to zero density. For noisy data, values of 10-30 are recommended.

```yaml
density:
  min_voxel_points: 20  # Voxels with <20 points get zero density
```

#### 2. Occupied-only vertical profile computation

**Problem:** When computing the VoxPy vertical profile for calibration comparison, the code averaged density across *all* voxels in each height layer — including empty voxels with zero density. The calibration target models (VoxLAD, AmapVox) pre-filter to only occupied voxels before computing their profiles. This asymmetry diluted the VoxPy profile relative to the target, producing inflated scaling factors.

**Fix:** Added `occupied_only=True` mode to `calculate_vertical_profile()` so that VoxPy profiles used for calibration only average voxels with density > 0, matching the methodology of the calibration models. A companion parameter `min_occupied_voxels_per_layer` (default: 3) skips height layers with too few occupied voxels.

```yaml
vertical_calibration:
  min_occupied_voxels_per_layer: 3
```

#### 3. Profile trimming for outlier-robust scaling factors

**Problem:** Even after fixes 1 and 2, outlier points above the true canopy caused a scaling factor spike at the canopy boundary. The outliers extended the VoxPy profile into zero-density height layers. When `scipy.interpolate.interp1d` interpolated between the last nonzero layer and a zero layer, it produced tiny intermediate values. Dividing the target profile's meaningful density by these tiny values yielded extreme factors (e.g., 33.65x at a single height).

**Fix:** Added `_trim_profile_to_nonzero_range()` to `VerticalProfileCalibrator`. Before computing the overlap region between VoxPy and target profiles, the VoxPy profile is trimmed to the contiguous height range `[first_nonzero_layer, last_nonzero_layer]`. Interior zero-density gaps (real canopy gaps) are preserved; only leading/trailing zeros from outliers are removed.

#### 4. PAI implied target computation

**Problem:** When only LAI was specified as a target, the implied PAI was computed as `LAI + WAI`. This is incorrect because PAI, LAI, and WAI each use different ground projection areas (plant, leaf, and wood footprints respectively), so the additive relationship does not hold.

**Fix:** PAI is now computed directly from a PAD (Plant Area Density) voxel grid using the plant projection area, independent of the LAI and WAI values.

#### 5. VoxLAD coordinate convention mismatch (bottom-edge → center)

**Problem:** VoxLAD outputs voxel coordinates as the lower corner (`x_min, y_min, z_min`) of each voxel, while VoxPy uses voxel centers (`x + voxel_size/2`). When VoxPy loaded VoxLAD calibration models, it treated bottom-edge coordinates as voxel positions, shifting the entire VoxLAD profile down by half a voxel (0.125 m for 0.25 m voxels). This misaligned the calibration factors with the correct height layers.

**Fix:** `_load_voxlad_data()` now detects the VoxLAD voxel size from Z spacing and adds half a voxel to all coordinates, converting to VoxPy's center convention.

#### 6. Vertical calibration factor extrapolation outside overlap range

**Problem:** `np.interp()` in `calculate_density()` flat-extrapolated the boundary calibration factor to all voxels outside the VoxPy–VoxLAD height overlap range. For PAD, the lowest overlap height had a factor of 13.5x, which was applied to every voxel below it, producing unrealistic density values (~24 m²/m³) and distorting the target adjustment factor.

**Fix:** Changed `np.interp` to use `left=1.0, right=1.0` for multiplicative factors and `left=0.0, right=0.0` for additive offsets. Outside the calibration overlap range, voxels now receive no vertical adjustment (factor = 1.0), which is the scientifically correct default when no reference data exists.

#### 7. Configurable grid origin mode for cross-model alignment

**Problem:** VoxPy and VoxLAD use different grid origin conventions. VoxLAD snaps to `floor(min(z))` (integer boundaries), while VoxPy anchors to the data minimum with a small buffer. This creates a ~0.01–0.07 m variable grid phase offset that degrades vertical calibration quality even after the coordinate convention fix (fix 5).

**Fix:** Added `grid_origin_mode` configuration option under `general:` with three modes: `data` (original behaviour, default), `floor` (matches VoxLAD v3 convention), and `aligned` (snaps to nearest voxel_size boundary). Using `floor` mode eliminates the grid phase mismatch entirely.

```yaml
general:
  grid_origin_mode: "floor"  # Match VoxLAD grid convention
```

### New Feature: Scaling Comparison

Compare global-only vs vertically calibrated density profiles side by side. See [Scaling Comparison Settings](#scaling-comparison-settings) for configuration details.

### Impact on Results

| Metric | Before Fixes | After Fixes |
|--------|-------------|-------------|
| Max LAD scaling factor (with outliers) | 33.65x | 2.90x |
| Scaling factor consistency (outliers vs clean) | Large spike at canopy top | <9% difference at all heights |
| PAI computation | Incorrect (LAI + WAI) | Correct (from PAD grid) |
| VoxLAD height alignment | 0.125 m offset (bottom-edge vs center) | Corrected to voxel center |
| PAD max calibration factor | 13.5x (extrapolation artefact) | 6.4x (within overlap only) |
| PAD calibration shape-match std | 0.080 | 0.041 |
| Grid phase offset vs VoxLAD | ~0.01–0.07 m (variable) | 0.0 m (with `grid_origin_mode: "floor"`) |

### New Example Config

- `input/britz_oak_transect_config_v004.yaml` — Full subplot transect configuration (86 trees, `all_trees_scans` mode) with transect-level VoxLAD calibration models
- `input/scaling_comparison_tree_id_415_config.yaml` — Scaling comparison test configuration for single tree with VoxLAD reference models

## Key Features

- **Voxel-based density analysis** - 3D voxelization with configurable resolution
- **Multiple density types** - LAD, WAD, PAD calculation with separate scaling
- **Vertical profile calibration** - Calibrate against AmapVox, VoxLAD, or VoxPy reference models
- **Robust outlier handling** - Configurable sparse voxel filtering and profile trimming
- **DBH calculation** - Robust diameter measurement using RANSAC circle fitting
- **Flexible input formats** - Support for ASC and LAS point cloud files
- **Multiple processing modes** - Process individual trees, scans, or combined datasets
- **Hemispherical photo processing** - Optional gap fraction analysis for scaling factor derivation

## Requirements

- Python 3.8+
- NumPy >= 1.18.0
- Pandas
- SciPy
- Matplotlib
- PyYAML
- laspy (optional, for LAS file support)
- psutil (for system monitoring)

---

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Data Flow](#data-flow)
5. [Processing Pipeline](#processing-pipeline)
6. [Configuration Reference](#configuration-reference)
7. [Tutorials](#tutorials)
8. [Input/Output Reference](#inputoutput-reference)
9. [API Reference](#api-reference)
10. [Troubleshooting](#troubleshooting)
11. [Examples](#examples)

---

## Overview

### What is VoxPy?

VoxPy performs voxel-based analysis of point cloud data to calculate vegetation density metrics:

| Metric | Full Name | Description |
|--------|-----------|-------------|
| **LAD** | Leaf Area Density | Leaf surface area per unit volume (m²/m³) |
| **WAD** | Wood Area Density | Wood surface area per unit volume (m²/m³) |
| **PAD** | Plant Area Density | Total plant area per unit volume (m²/m³) |
| **LAI** | Leaf Area Index | Total leaf area per unit ground area (m²/m²) |
| **WAI** | Wood Area Index | Total wood area per unit ground area (m²/m²) |
| **PAI** | Plant Area Index | Total plant area per unit ground area (m²/m²) |

### Scientific Background

LAD/WAD/PAD values are critical inputs for:
- **Urban microclimate modeling** (PALM-4U, ENVI-met)
- **Forest structure analysis**
- **Carbon stock estimation**
- **Light interception modeling**
- **Ecosystem service assessment**

### Use Cases

- Urban forestry and green infrastructure planning
- Forest inventory and monitoring
- Ecological research
- Climate adaptation studies
- 3D tree reconstruction for CFD simulations

---

## Installation

### 1. Clone or download VoxPy v7

```bash
git clone https://github.com/JoshuaB-L/VoxPy-release.git
```

### 2. Install dependencies

```bash
pip install -r requirements.txt

# Optional: For LAS file support
pip install laspy
```

### 3. Verify installation

```bash
cd VoxPy-release
python main.py --check_system
```

Expected output:
```
VoxPy v7 - System Check
=========================
Checking dependencies...
All required dependencies are available.
...
VoxPy v7 loaded successfully
```

---

## Quick Start

### Minimal Example

1. **Prepare your point cloud** - Ensure it has X, Y, Z coordinates, classification (1=leaf, 2=wood), and Tree_ID columns.

2. **Create a configuration file** (`config.yaml`):

```yaml
general:
  mode: "scans"
  voxel_size: 0.25
  layer_thickness: 0.25

io:
  source_path: "input/point_clouds"
  output_dir: "results"
  output_prefix: "my_analysis"
  file_format: "auto"

flexi_columns:
  enabled: true
  column_structure: "X Y Z R G B Tree_ID Classification"
  delimiter: " "
  header_rows: 1

density:
  scaling_mode: "global"
  target_values:
    pai: 2.0

scans:
  scan_positions: [1]
```

3. **Run the analysis**:

```bash
python main.py --config_file config.yaml
```

4. **View results** in the `results/` directory.

---

## Data Flow

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Point Cloud    │────▶│  Configuration   │────▶│   VoxPy v7      │
│  (.asc/.las)    │     │  (.yaml)         │     │   Analyzer      │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
        ┌─────────────────────────────────────────────────┼─────────────────────────────────────────────────┐
        ▼                         ▼                       ▼                       ▼                         ▼
┌───────────────┐    ┌────────────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌────────────────┐
│ Point Loading │    │ Classification     │    │ Voxelization     │    │ Metric Calc     │    │ Calibration    │
│ & Filtering   │    │ (Leaf/Wood)        │    │ (LAD/WAD/PAD)    │    │ (DBH, Height)   │    │ (Vertical)     │
└───────┬───────┘    └─────────┬──────────┘    └────────┬─────────┘    └────────┬────────┘    └───────┬────────┘
        │                      │                        │                       │                      │
        └──────────────────────┴────────────────────────┴───────────────────────┴──────────────────────┘
                                                        │
                                                        ▼
                                        ┌───────────────────────────────┐
                                        │         OUTPUT FILES          │
                                        │  - Density grids (CSV)        │
                                        │  - Tree metrics (CSV)         │
                                        │  - Vertical profiles (CSV)    │
                                        │  - Calibration data (CSV)     │
                                        │  - Visualizations (PNG)       │
                                        └───────────────────────────────┘
```

---

## Processing Pipeline

### Step 1: Configuration Loading & Validation

VoxPy loads the YAML configuration and validates all parameters:
- Required sections: `general`, `io`, `density`
- Mode-specific sections: `trees`, `scans`, `vertical_calibration`
- Path validation for source files and calibration models

### Step 2: Point Cloud Reading

Supports two formats with flexible column mapping:
- **ASC files**: Space-delimited text with configurable columns
- **LAS files**: Standard LiDAR format (requires laspy)

Column structure is defined in `flexi_columns`:
```yaml
flexi_columns:
  enabled: true
  column_structure: "X Y Z R G B Tree_ID Classification"
  delimiter: " "
  header_rows: 1
```

### Step 3: Point Classification

Points are classified as:
- `1` = Leaf points
- `2` = Wood points
- `0` = Unknown (excluded from analysis)

Optional override:
```yaml
io:
  point_class_override:
    enabled: true
    value: "all_leaf"  # or "all_wood"
```

### Step 4: Voxelization

Points are grouped into 3D voxels:
1. Domain bounds are calculated from point extents
2. Voxel grid is created at specified resolution
3. Points are assigned to voxels
4. Density is calculated per voxel:
   ```
   density = (point_count / voxel_volume) * voxel_size * scaling_factor
   ```

### Step 5: Scaling Factor Application

Multiple scaling modes available:

| Mode | Description |
|------|-------------|
| `manual_global` | Use fixed scaling factors from config |
| `global` | Calculate factors to match target LAI/WAI/PAI |
| `granular` | Per-tree or per-scan scaling factors |
| `hemiphoto` | Derive factors from hemispherical photo analysis |

### Step 6: Vertical Calibration (Optional)

Calibrate density profiles against reference models:

```yaml
vertical_calibration:
  z_scale_factor: "profile_calibration_with_target"
  calibration_models:
    AmapVox_TLS:
      model_type: "amapvox"
      file_paths:
        pad: "input/calibration_models/amapvox/amapvox_tls_pad.csv"
        wad: "input/calibration_models/amapvox/amapvox_tls_wad.csv"
```

### Step 7: Output Generation

Results are saved to the output directory:
- Density grid CSVs (per density type)
- Combined density CSV
- Summary metrics CSV
- Vertical calibration data (if enabled)
- Visualization plots (if enabled)

---

## Configuration Reference

### General Settings

```yaml
general:
  mode: "scans"           # Processing mode
  voxel_size: 0.25        # Voxel size in meters
  layer_thickness: 0.25   # Vertical profile layer thickness
  enable_plotting: true   # Generate visualization plots
  grid_origin_mode: "data"  # Grid alignment mode (see below)
```

**Grid Origin Mode Options:**

Controls how the voxel grid is anchored relative to the input point cloud. This
is important for cross-model comparisons (e.g., VoxPy vs VoxLAD) where grid
phase offsets can degrade vertical calibration quality.

| Mode | Description | Use Case |
|------|-------------|----------|
| `data` | Grid origin at `min(points) - buffer` (default, original behaviour) | General use; tightest fit to data |
| `floor` | Grid origin at `floor(min(points))` per axis, extent at `ceil(max)` | Match VoxLAD v3 grid convention exactly |
| `aligned` | Grid origin snapped to nearest `voxel_size` boundary below data min | Round voxel boundaries without integer-metre constraint |

When using `floor` mode with vertical calibration against VoxLAD reference
models, the VoxPy and VoxLAD grids will be phase-aligned, eliminating the
~0.01–0.07 m variable offset that occurs in `data` mode. This, combined with
the automatic bottom-edge to centre coordinate conversion applied when loading
VoxLAD data, ensures exact height correspondence between the two models.

**Mode Options:**
| Mode | Description |
|------|-------------|
| `all_trees` | Process all trees found in point cloud |
| `selected_trees` | Process specific trees by ID |
| `scans` | Process combined scan positions |
| `all_trees_scans` | All trees from specified scans |
| `selected_trees_scans` | Selected trees from specified scans |

### I/O Settings

```yaml
io:
  source_path: "input/point_clouds"    # Source directory
  output_dir: "results"                # Output directory
  output_prefix: "voxpy_analysis"      # Prefix for output files
  file_format: "auto"                  # "auto", "asc", or "las"
  tree_output_mode: "individual"       # Tree output format (see below)
  point_class_override:
    enabled: false
    value: "all_leaf"                  # "all_leaf" or "all_wood"
```

**Tree Output Mode** (multi-tree modes only):

Controls how per-tree voxel results are saved in `all_trees_scans` and `selected_trees_scans` modes. In multi-tree modes, all trees automatically share a common voxel grid derived from the combined point cloud extent, ensuring cross-tree voxel alignment.

| Mode | Description |
|------|-------------|
| `individual` | One CSV per tree (default, current behaviour) |
| `combined` | Single CSV with all trees' voxels — no per-tree files |
| `both` | Both individual per-tree files and a combined file |

Combined output files: `all_trees_combined_density.csv`, `all_trees_combined_lad.csv`, `all_trees_combined_wad.csv`, `all_trees_combined_pad.csv`.

### Flexible Column Configuration

```yaml
flexi_columns:
  enabled: true
  column_structure: "X Y Z R G B Tree_ID Classification"
  delimiter: " "
  header_rows: 1
```

### Density Settings

```yaml
density:
  scaling_mode: "global"
  scaling_factors:           # For manual modes
    lad: 0.00013
    wad: 0.00013
    pad: 0.00013
  target_values:             # For global/granular modes
    lai: 2.19
    wai: null
    pai: null
  max_lad: 100.0
  max_wad: 100.0
  max_pad: 200.0
  min_voxel_points: 3        # NEW in v7.004: Minimum points per voxel (default: 3)
                              # Voxels below this threshold get zero density.
                              # Recommended: 10-30 for noisy data with outlier points.
```

### Vertical Calibration Settings

```yaml
vertical_calibration:
  z_scale_factor: "original"  # or "profile_calibration_with_target"
  scaling_factor_bounds:
    lower: 0.1
    upper: 100.0
  min_occupied_voxels_per_layer: 3  # NEW in v7.004: Skip layers with fewer occupied voxels
  output_raw_profile: true          # NEW in v7.004: Output uncalibrated profiles for diagnostics
  calibration_models:
    AmapVox_TLS:
      model_type: "amapvox"
      file_paths:
        pad: "path/to/pad_model.csv"
        wad: "path/to/wad_model.csv"
    VoxLAD_TLS:
      model_type: "voxlad"
      file_paths:
        lad: "path/to/lad_model.txt"
        pad: "path/to/pad_model.txt"
        wad: "path/to/wad_model.txt"
```

**z_scale_factor Options:**
| Mode | Description |
|------|-------------|
| `original` | No vertical calibration |
| `profile_calibration_with_target` | Calibrate to target with profile matching |
| `profile_calibration_only` | Profile matching only |
| `profile_calibration_with_target_manual` | Manual factors with target |
| `profile_calibration_only_manual` | Manual factors only |

**Manual Scaling Factor Interpolation Methods:**

When using pre-computed vertical scaling factors (`profile_calibration_only_manual`
or `profile_calibration_with_target_manual`), the `interpolation_method` setting
controls how factors are applied within and beyond the calibration height range.

```yaml
vertical_calibration:
  manual_z_scale_factors:
    interpolation_method: "boundary_taper"  # Recommended
    extrapolation_window: 5                  # Boundary points for slope/mean (slope_extrapolation, boundary_mean only)
    file_paths:
      lad: "path/to/lad_vertical_scaling_factors.csv"
      wad: "path/to/wad_vertical_scaling_factors.csv"
      pad: "path/to/pad_vertical_scaling_factors.csv"
```

| Method | Within calibration range | Outside calibration range | `extrapolation_window` | Notes |
|--------|------------------------|--------------------------|----------------------|-------|
| `last_value` | Step function (nearest lower value) | Clamp to first/last value | Not used | No interpolation between heights |
| `boundary_clamp` | Linear interpolation | Clamp to single boundary value | Not used | Simple; produces inflection at boundary |
| `boundary_mean` | Linear interpolation | Clamp to windowed mean of boundary values | Yes (default: 5) | Reduces boundary noise; still produces inflection |
| `height_normalized` | Height-normalized stretch (ALL heights remapped) | N/A (all heights mapped into range) | Not used | Preserves factor curve shape but distorts height-specific corrections; use with caution |
| `slope_extrapolation` | Linear interpolation | Linear extrapolation from boundary slope | Yes (default: 5) | C1-continuous but can push factors below 1.0 for steep boundary slopes |
| **`boundary_taper`** | **Linear interpolation** | **Cosine taper from boundary factor toward 1.0 at tree top** | **Not used** | **Recommended. C1-continuous, factor always >= 1.0, adaptive to tree height** |
| `stretch` | *(legacy alias)* | *(maps to `slope_extrapolation`)* | Yes | Backward compatible; use `boundary_taper` in new configs |

**Choosing a method:**

- **`boundary_taper`** (recommended): Best for most use cases, especially when trees
  extend above the calibration range. Preserves the physically derived calibration
  factors at their correct heights within the calibration range. Above/below the
  range, applies a smooth cosine taper from the boundary factor toward 1.0 (no
  correction) at the treetop/base. The factor is guaranteed to remain >= 1.0,
  ensuring that calibrated densities are never lower than the uncalibrated
  baseline. The taper distance adapts to each tree's height — a tree barely above
  the range gets a short taper, while a tree far above gets a gradual one. C1-continuous
  at both the calibration boundary and the tree extremity (no inflection). Requires
  per-tree z range (provided automatically during processing; falls back to
  `boundary_clamp` if unavailable).

- **`slope_extrapolation`**: Preserves factors within the calibration range and
  continues the boundary slope via linear extrapolation outside. C1-continuous at
  the boundary. **Caution**: when the calibration factor curve has a steep negative
  slope at the upper boundary (common when reference trees are shorter than target
  trees), extrapolation can push factors below 1.0 — producing calibrated densities
  *lower* than the uncalibrated baseline. This occurs because the declining slope
  at the boundary is an edge effect of the reference trees' canopy, not a general
  physical law. Use `boundary_taper` instead for TLS-derived factors.

- **`boundary_clamp`**: Simplest approach. Factors are correct within the calibration
  range. Outside the range, the factor is held constant at the boundary value. This
  creates a visible inflection (slope discontinuity) at the calibration boundary
  where the declining factor curve suddenly goes flat.

- **`boundary_mean`**: Like `boundary_clamp` but uses the mean of the last/first
  `extrapolation_window` factors at the boundary, reducing sensitivity to noisy
  edge factors. Still produces an inflection.

- **`height_normalized`**: Maps each voxel's relative position within the tree's
  height range to the calibration factor range. This stretches the factor curve
  to cover any tree height. **Warning:** This remaps ALL heights including those
  within the calibration range, which distorts profiles when factors encode
  absolute-height-specific corrections (e.g., TLS occlusion). Only appropriate
  when factors represent relative position-dependent effects.

- **`last_value`**: Step function with no interpolation between calibration heights.
  Useful for debugging or when factors should not be smoothed.

**Config options for scaling factor bounds:**
```yaml
vertical_calibration:
  scaling_factor_bounds:
    lower: 0.1    # Minimum allowed scaling factor
    upper: 20.0   # Maximum allowed scaling factor (adjust if needed)
```

Increase `upper` if calibration data shows factors exceeding 20.0 are needed (e.g., for upper canopy correction).

### Scaling Comparison Settings

Compare global-only vs vertically calibrated density profiles side by side. Nested under `vertical_calibration:`.

```yaml
vertical_calibration:
  scaling_comparison:
    enabled: true                    # Master toggle (default: false)
    mode: "runtime"                  # "runtime" captures data during analysis;
                                     # "postprocess" re-plots from saved CSVs
    plot_layout: "grouped"           # "grouped" (one figure) or "individual" (per density type)
    include_reference_model: true    # Overlay VoxLAD/AmapVox target profile
    density_types: ["lad", "wad", "pad"]  # Which types to compare
    postprocess_source_dir: null     # For postprocess mode: path to previous output dir
```

| Option | Values | Description |
|--------|--------|-------------|
| `enabled` | `true` / `false` | Enable or disable comparison output |
| `mode` | `runtime` / `postprocess` | `runtime` captures data during analysis; `postprocess` re-plots from saved CSVs |
| `plot_layout` | `grouped` / `individual` | One combined figure or separate per density type |
| `include_reference_model` | `true` / `false` | Overlay the calibration target profile |
| `density_types` | list of `lad`, `wad`, `pad` | Which density types to include |
| `postprocess_source_dir` | path or `null` | Directory containing previously saved comparison CSVs |

**Runtime mode** outputs to `{output_dir}/scaling_comparison/`:
- `{prefix}_global_only_{dtype}_grid.csv` - Global-only density grids
- `{prefix}_scaling_comparison_profiles.csv` - Combined profiles CSV
- `{prefix}_scaling_comparison_grouped.png` or `{prefix}_scaling_comparison_{dtype}.png` - Comparison plots

**Postprocess mode** reads profiles from `postprocess_source_dir/scaling_comparison/` and regenerates plots.

### Tree Settings

```yaml
trees:
  tree_metrics_mode: "all_tree_metrics"
  selected_metrics: ["tree_height", "crown_diameter", "dbh", "lai"]
  selected_trees: [415, 416, 417]
  ground_vegetation_height: 0.5
  min_points_threshold: 20
  vertical_window: 0.3
  dbh:
    height: 1.3
    window_size: 0.1
    min_points: 10
    min_diameter: 0.03
    max_diameter: 0.3
    ransac_iterations: 100
```

### Scan Settings

```yaml
scans:
  scan_positions: [1, 2, 3]
```

### Hemispherical Photo Settings

```yaml
hemiphoto:
  enabled: false
  campos_file: "camera_positions.csv"
  fov_angle: 120.0
  cone_height: 25.0
  mode: "global"
  view_direction: "bottom-up"
  point_size: 2
  leaf_color: "green"
  wood_color: "brown"
```

---

## Tutorials

### Tutorial 1: Basic Single Tree Analysis

This tutorial uses the included sample data to analyze a single tree.

**Step 1:** Navigate to VoxPy directory
```bash
cd VoxPy-release
```

**Step 2:** Use the example configuration
```bash
python main.py --config_file input/example_config.yaml --validate_only
```

**Step 3:** Run the analysis
```bash
python main.py --config_file input/example_config.yaml
```

**Step 4:** Check results
```bash
ls -la voxpy_example_results/
```

Expected outputs:
- `*_combined_density.csv` - All density values
- `*_summary_metrics.csv` - LAI, WAI, PAI values
- `vertical_calibration/` - Calibration data (if enabled)

### Tutorial 2: Vertical Profile Calibration

Calibrate your VoxPy results against reference models (AmapVox, VoxLAD).

**Step 1:** Prepare calibration models

Place your calibration model files in `input/calibration_models/`:
```
input/calibration_models/
├── amapvox/
│   ├── amapvox_tls_pad.csv
│   └── amapvox_tls_wad.csv
└── voxlad/
    ├── voxlad_lad.txt
    ├── voxlad_pad.txt
    └── voxlad_wad.txt
```

**Step 2:** Configure calibration in YAML
```yaml
vertical_calibration:
  z_scale_factor: "profile_calibration_with_target"
  calibration_models:
    AmapVox_TLS:
      model_type: "amapvox"
      file_paths:
        pad: "input/calibration_models/amapvox/amapvox_tls_pad.csv"
        wad: "input/calibration_models/amapvox/amapvox_tls_wad.csv"
```

**Step 3:** Run analysis
```bash
python main.py --config_file config.yaml
```

**Step 4:** Review calibration outputs

Check `vertical_calibration/` directory:
- `*_lad_vertical_scaling_factors.csv`
- `*_wad_vertical_scaling_factors.csv`
- `*_pad_vertical_scaling_factors.csv`
- `*_enhanced_vertical_calibration.png`

### Tutorial 3: Multi-Tree Batch Processing

Process multiple trees from a segmented point cloud.

**Step 1:** Configure for all_trees mode
```yaml
general:
  mode: "all_trees"

io:
  source_path: "path/to/point_clouds"
  output_dir: "batch_results"

trees:
  tree_metrics_mode: "all_tree_metrics"
  ground_vegetation_height: 0.5
```

**Step 2:** Run batch processing
```bash
python main.py --config_file batch_config.yaml
```

Results will be organized per tree in subdirectories.

---

## Input/Output Reference

### Input Formats

#### ASC File Format

Space-delimited text file with configurable columns:

```
X Y Z R G B Tree_ID Classification
392883.123 5819234.456 35.678 128 102 87 415 1
392883.234 5819234.567 35.789 130 105 89 415 2
...
```

**Required columns:** X, Y, Z, Classification, Tree_ID
**Classification values:** 1=leaf, 2=wood, 0=unknown

#### LAS File Format

Standard LiDAR format. Classification stored in `classification` field, Tree_ID in `user_data` or `point_source_id`.

### Output Files

| File Pattern | Description |
|--------------|-------------|
| `*_combined_density.csv` | All density values (x, y, z, type, value) |
| `*_lad_density.csv` | LAD voxel grid |
| `*_wad_density.csv` | WAD voxel grid |
| `*_pad_density.csv` | PAD voxel grid |
| `*_summary_metrics.csv` | LAI, WAI, PAI, areas, scaling factors |
| `*_tree_metrics.csv` | Per-tree measurements (height, DBH, etc.) |
| `vertical_calibration/*_scaling_factors.csv` | Height-specific scaling factors |
| `vertical_calibration/*_calibration.png` | Calibration visualization plots |

### Density CSV Format

```csv
x,y,z,density_type,density_value,voxel_points
392883.125,5819234.375,35.625,LAD,0.523,847
392883.125,5819234.375,35.875,LAD,0.612,923
...
```

---

## API Reference

### Package Structure

```
voxpy/
├── __init__.py           # Package initialization, exports VoxPyAnalyzer, VoxPyConfig
├── analyzer.py           # Main analysis engine (VoxPyAnalyzer class)
├── config.py             # Configuration loader and validator
├── data_models.py        # Data classes for results
├── file_io.py            # File reading/writing utilities
├── dbh_calculator.py     # DBH calculation with RANSAC
├── vertical_calibrator.py # Vertical profile calibration
├── utils.py              # Helper utilities
└── hemiphoto_from_pointcloud_002.py  # Hemispherical photo processing
```

### Core Classes

#### VoxPyAnalyzer

Main analysis engine for processing point cloud data.

```python
from voxpy import VoxPyAnalyzer, VoxPyConfig

# Initialize
config = VoxPyConfig("config.yaml")
analyzer = VoxPyAnalyzer(config)

# Run analysis
analyzer.run()
```

**Key Methods:**

| Method | Description |
|--------|-------------|
| `run()` | Execute analysis based on configured mode |
| `calculate_density(points, density_type, scan_position)` | Calculate density for a voxel |
| `calculate_area_metrics(points)` | Calculate LAI, WAI, PAI |
| `calculate_projection_area(points)` | Calculate ground projection area |
| `calculate_voxel_grid_for_type(points, density_type)` | Create density grid |

**Constructor Parameters:**
```python
VoxPyAnalyzer(config: VoxPyConfig)
```

#### VoxPyConfig

Configuration loader and validator.

```python
from voxpy import VoxPyConfig

config = VoxPyConfig("config.yaml")
config_dict = config.get_config()
```

**Key Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `get_config()` | `Dict` | Get validated configuration dictionary |

#### DBHCalculator

DBH calculation using RANSAC circle fitting.

```python
from voxpy.dbh_calculator import DBHCalculator

calculator = DBHCalculator(
    height=1.3,           # DBH measurement height (m)
    window_size=0.1,      # Vertical window size (m)
    min_points=10,        # Minimum points required
    min_diameter=0.03,    # Minimum tree diameter (m)
    max_diameter=0.3,     # Maximum tree diameter (m)
    ransac_iterations=100 # RANSAC iterations
)

result = calculator.calculate_dbh(points)
```

**Key Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `calculate_dbh(points)` | `DBHResult` | Calculate DBH from point cloud |
| `fit_circle_least_squares(points)` | `Tuple[center, radius, quality]` | Least squares circle fit |
| `ransac_circle_fit(points)` | `Tuple[center, radius, quality]` | RANSAC robust circle fit |

#### VerticalProfileCalibrator

Vertical profile calibration against reference models.

```python
from voxpy.vertical_calibrator import VerticalProfileCalibrator

calibrator = VerticalProfileCalibrator(
    voxel_size=0.25,
    layer_thickness=0.25,
    scaling_bounds={'lower': 0.1, 'upper': 20.0}
)

# Load calibration models
calibrator.load_calibration_model("AmapVox_TLS", model_config, "amapvox")

# Get target profile for a density type
target_profile = calibrator.get_target_vertical_profile("pad")

# Calculate scaling factors
scaling_factors = calibrator.calculate_vertical_scaling_factors(
    voxpy_profile, target_profile, "pad"
)
```

**Key Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `load_calibration_model(name, config, type)` | `bool` | Load a calibration model |
| `load_manual_scaling_factors(config)` | `bool` | Load manual scaling factors |
| `get_target_vertical_profile(density_type)` | `VerticalProfile` | Get averaged target profile |
| `calculate_vertical_scaling_factors(voxpy, target, type)` | `Dict[float, float]` | Calculate height-specific scaling |
| `get_available_density_types()` | `Dict[str, bool]` | Check model availability |

### Data Classes

#### DensityGrid

Container for voxel density grid results.

```python
@dataclass
class DensityGrid:
    voxel_centers: np.ndarray   # Voxel center coordinates (N x 3)
    density_values: np.ndarray  # Density values per voxel
    voxel_point_counts: np.ndarray  # Point counts per voxel
    grid_dims: np.ndarray       # Grid dimensions (nx, ny, nz)
    bounds: np.ndarray          # Domain bounds
```

#### VerticalProfile

Container for vertical density profile.

```python
@dataclass
class VerticalProfile:
    heights: np.ndarray        # Layer bottom heights
    density_values: np.ndarray # Mean density per layer
    layer_thickness: float     # Layer thickness (m)
```

#### TreeMetrics

Container for tree-level measurements.

```python
@dataclass
class TreeMetrics:
    tree_height: float
    crown_diameter: float
    crown_base_height: float
    crown_base_height_absolute: float
    dbh: float
    total_leaf_area: float
    total_wood_area: float
    total_plant_area: float
    lai: float
    wai: float
    pai: float
    pca_id: int
    tree_id: int
```

#### ScanMetrics

Container for scan-level measurements.

```python
@dataclass
class ScanMetrics:
    total_leaf_area: float
    total_wood_area: float
    total_plant_area: float
    lai: float
    wai: float
    pai: float
    leaf_projection_area: float
    wood_projection_area: float
    plant_projection_area: float
    processing_time: float
    scan_positions: List[int]
    scaling_factor_lad: float
    scaling_factor_wad: float
    scaling_factor_pad: float
    scaling_mode: str
```

#### DBHResult

Container for DBH calculation results.

```python
@dataclass
class DBHResult:
    diameter: float              # Calculated diameter (m)
    center: Tuple[float, float]  # Circle center (x, y)
    points_used: np.ndarray      # Points used for fitting
    quality_score: float         # Fit quality (0-1)
    height: float                # Measurement height (m)
    window_size: float           # Window size used (m)
```

#### CalibrationModel

Container for calibration model data.

```python
@dataclass
class CalibrationModel:
    name: str                    # Model identifier
    file_path: str               # Source file path
    data: pd.DataFrame           # Raw model data
    vertical_profile: VerticalProfile  # Calculated profile
```

### File I/O Functions

```python
from voxpy.file_io import FileIOHandler

handler = FileIOHandler(config)

# Reading
points = handler.read_point_cloud_file("data.asc")  # Auto-detect format
points = handler.read_asc_file("data.asc")          # ASC specifically
points = handler.read_las_file("data.las")          # LAS specifically

# Writing
handler.save_density_grid(grid, "LAD", output_dir, "lad_density.csv")
handler.save_combined_density(lad, wad, pad, output_dir, "combined.csv")
handler.save_summary_metrics(metrics, output_dir, "summary.csv")
handler.save_vertical_calibration_data(output_dir, prefix, factors, models)
```

### Utility Functions

```python
from voxpy.utils import (
    setup_logging,
    validate_dependencies,
    validate_configuration,
    print_system_info,
    validate_point_cloud_data,
    calculate_point_statistics,
    check_memory_requirements,
    format_processing_time
)

# Set up logging
logger = setup_logging("INFO", "voxpy.log")

# Validate dependencies
validate_dependencies()

# Validate configuration
errors = validate_configuration(config_dict)

# Print system info
print_system_info()

# Point cloud utilities
is_valid = validate_point_cloud_data(points)
stats = calculate_point_statistics(points)
memory = check_memory_requirements(points, voxel_size=0.25)
```

---

## Troubleshooting

### Common Errors

#### "Configuration file not found"
```
FileNotFoundError: Configuration file not found: config.yaml
```
**Solution:** Verify the path to your configuration file exists.

#### "Missing required columns"
```
ValueError: Missing required columns in flexi_columns structure: Classification
```
**Solution:** Ensure your `column_structure` includes all required columns: X, Y, Z, Classification, Tree_ID.

#### "No valid circles found"
```
ValueError: RANSAC fitting failed - no valid circles found within diameter limits
```
**Solution:** Adjust DBH parameters (`min_diameter`, `max_diameter`) or increase `ransac_iterations`.

#### "No calibration models loaded"
```
Warning: No calibration models loaded successfully
```
**Solution:** Verify calibration model file paths exist and contain valid data.

#### "Step-function artifacts in vertical calibration plots"

**Symptom:** Vertical density profiles show stair-step patterns instead of smooth curves.

**Possible Causes:**
1. **Nearest-neighbor interpolation** - Older VoxPy versions used nearest-neighbor scaling factor assignment
2. **Insufficient calibration height coverage** - Large gaps between calibration heights
3. **Bounds clipping** - Many factors hitting min/max bounds

**Solutions:**
1. Ensure you're using VoxPy v7+ which uses linear interpolation (`np.interp`)
2. Verify calibration models cover the full canopy height range
3. Check `scaling_factor_bounds` - if many factors are clipped, consider widening bounds:
   ```yaml
   vertical_calibration:
     scaling_factor_bounds:
       lower: 0.05
       upper: 50.0
   ```
4. Enable raw profile diagnostic output to inspect uncalibrated profiles:
   ```yaml
   vertical_calibration:
     output_raw_profile: true
   ```

**Note:** If profiles still don't match after addressing interpolation, the issue may be in voxelization, not calibration. See the Ralph Loop investigation documented in `.flow/analysis/fn-2-00l.5_final_validation_report.md`.

### Validation Commands

```bash
# Check system and dependencies
python main.py --check_system

# Validate configuration only
python main.py --config_file config.yaml --validate_only

# Run with debug logging
python main.py --config_file config.yaml --log_level DEBUG
```

### Debug Logging

Enable detailed logging:
```bash
python main.py --config_file config.yaml --log_level DEBUG --log_file debug.log
```

---

## Examples

### Minimal Configuration

```yaml
general:
  mode: "scans"
  voxel_size: 0.25

io:
  source_path: "input/point_clouds"
  output_dir: "results"

flexi_columns:
  enabled: true
  column_structure: "X Y Z R G B Tree_ID Classification"
  delimiter: " "
  header_rows: 1

density:
  scaling_mode: "global"
  target_values:
    pai: 2.0

scans:
  scan_positions: [1]
```

### Full Configuration with Vertical Calibration

See `input/example_config.yaml` for a complete example with all options.

### Output Interpretation

**Summary Metrics CSV:**
```csv
lai,wai,pai,total_leaf_area,total_wood_area,total_plant_area,scaling_factor_lad,...
2.19,0.45,2.64,54.75,11.25,66.00,0.000132,...
```

- `lai/wai/pai`: Area indices (dimensionless)
- `total_*_area`: Total surface area (m²)
- `scaling_factor_*`: Applied scaling factors

**Vertical Scaling Factors CSV:**
```csv
height_m,scaling_factor
1.375,2.431
1.625,2.234
1.875,2.593
```

Heights where `scaling_factor > 1` indicate VoxPy underestimates density compared to reference.

---

## Data and reproducing the results of the paper

The code in this repository is the version used in the paper "Rapid 3D forest-scale canopy mapping from LiDAR". All input data are open and archived at Zenodo.

### Where the data are

| Zenodo record | What it holds | What it is needed for |
|---|---|---|
| [10.5281/zenodo.25241797](https://doi.org/10.5281/zenodo.25241797) | **VoxPy data record.** Terrestrial point clouds at 1 cm with tree and leaf-wood labels (whole plot and calibration subplot), VoxLAD and AMAPVox density tables, run configuration files, derived results, figure data | **All that is needed to run VoxPy as in the paper** |
| [10.5281/zenodo.17661804](https://doi.org/10.5281/zenodo.17661804) | Litterfall weights, hemispherical photographs and R scripts (Thünen Institute) | Source of the litterfall leaf area index (2.19) that sets the global scaling factor; the value is already in the configuration files |
| [10.5281/zenodo.13255987](https://doi.org/10.5281/zenodo.13255987) | UAV LiDAR point cloud, leaf-on, 9 July 2024 | Airborne comparison only |
| [10.5281/zenodo.17880786](https://doi.org/10.5281/zenodo.17880786) | UAV LiDAR point cloud, leaf-off, 16 April 2025 | Airborne comparison only |
| [10.5281/zenodo.18608872](https://doi.org/10.5281/zenodo.18608872) | AMAPVox voxel models, AMAPVox configuration files, R code and the plot boundary | Airborne and AMAPVox comparison only |

The raw terrestrial scans (RIEGL `.rxp`, about 290 GB) are too large for Zenodo and are available from the corresponding author on request. They are not needed to run VoxPy. Sentinel-2 images are available from the Copernicus Data Space (https://dataspace.copernicus.eu).

### 1. Get the input data

```bash
python scripts/download_data.py            # subplot cloud and calibration tables (about 0.7 GB)
python scripts/download_data.py --whole    # also the whole-plot cloud (8.5 GB)
```

The script puts the files where the configuration files expect them. To do it by hand, download from [10.5281/zenodo.25241797](https://doi.org/10.5281/zenodo.25241797):

| File in the record | Put it in |
|---|---|
| `scanpos_1_britz_oak_1cm_leaf_wood_transect_tree_id.asc` | `data/voxpy/britz_oak_1cm_segmented_transect/asc/tree_id/` |
| `scanpos_1_britz_oak_1cm_leaf_wood.asc` | `data/voxpy/britz_oak_1cm_segmented_whole/` |
| `input_data.zip`, folder `input_data/input/calibration_models/` | `input/calibration_models/` |

### 2. Run VoxPy

```bash
# Fit the scaling factors on the calibration subplot
python main.py --config_file input/britz_oak_transect_v004_shared_grid_config.yaml

# Apply them to all 548 trees (main run of the paper)
python main.py --config_file input/britz_oak_whole_plot_v005_boundary_taper_config.yaml
```

The whole-plot run took 2.7 hours on a laptop with an Intel Core i7-12700H and 64 GB RAM. The results can be compared with `derived_results.zip` in the data record. The other `v004` and `v005` configuration files are earlier and sensitivity runs; the comments at the top of each file say what it changes.

### 3. Analysis and figures

`manuscript/analysis/` holds the scripts for the test on withheld trees and the airborne comparison. `plots/` holds the figure scripts. Paths that start with `external/` in `plots/config.yaml` point to files that are not in this repository; set them to your own copies of the records above.

### VoxLAD

VoxLAD is not needed to reproduce the paper, because its output tables are in the data record. To calibrate VoxPy on a new stand you need a density field from a ray-tracing program. VoxLAD (Béland et al., 2014, https://doi.org/10.1016/j.envsoft.2013.09.034) is available from its developer.

### Tests

```bash
pip install pytest
python -m pytest tests
```

Tests that need the calibration tables are skipped if the tables have not been downloaded. Clone the repository with git rather than downloading a zip file, because each run records the commit it was made with.

---

## Author

**Joshua Brook-Lawson**
Email: jmbl20@bath.ac.uk
GitHub: [@JoshuaB-L](https://github.com/JoshuaB-L)

University of Bath
Department of Architecture and Civil Engineering

---

## License

Copyright (C) 2026 Joshua Brook-Lawson.

VoxPy v7 is available under the GNU Affero General Public License v3.0 (see `LICENSE`). Commercial licences are available from the copyright holder. VoxLAD and AMAPVox are third-party programs and are not part of this repository.

---

## Citation

If you use VoxPy in your research, please cite it using one of the following formats:

### BibTeX

```bibtex
@software{brooklawson_voxpy_2026,
  author       = {Brook-Lawson, Joshua},
  title        = {{VoxPy}: Voxel-Based Point Cloud Density Analysis Tool},
  version      = {7.004},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/JoshuaB-L/VoxPy-release},
  note         = {Software for calculating LAD, WAD, and PAD from LiDAR point clouds}
}
```

### APA Style

Brook-Lawson, J. (2026). *VoxPy: Voxel-Based Point Cloud Density Analysis Tool* (Version 7.004) [Computer software]. GitHub. https://github.com/JoshuaB-L/VoxPy-release

### Chicago Style

Brook-Lawson, Joshua. 2026. "VoxPy: Voxel-Based Point Cloud Density Analysis Tool." Version 7.004. https://github.com/JoshuaB-L/VoxPy-release.

### Plain Text

Brook-Lawson, J. (2026). VoxPy v7: Voxel-Based Point Cloud Density Analysis Tool. Available at: https://github.com/JoshuaB-L/VoxPy-release

### In-Text Citation Examples

> "Leaf area density was calculated using VoxPy v7 (Brook-Lawson, 2026)..."

> "We used voxel-based analysis following Brook-Lawson (2026) to derive vertical density profiles..."

---

## Contributing

Contributions are welcome! Please submit issues and pull requests via the GitHub repository:

- **Repository:** https://github.com/JoshuaB-L/VoxPy-release
- **Issues:** https://github.com/JoshuaB-L/VoxPy-release/issues
- **Email:** jmbl20@bath.ac.uk

### How to Contribute

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Open a Pull Request

---

## Acknowledgments

VoxPy was developed as part of PhD research at the University of Bath, investigating urban tree canopy structure for microclimate modeling applications.

---

*VoxPy v7.004 - Advanced 3D voxelization for vegetation analysis*
*Copyright (C) 2026 Joshua Brook-Lawson*
