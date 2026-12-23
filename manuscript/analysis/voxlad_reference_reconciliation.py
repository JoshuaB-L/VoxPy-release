#!/usr/bin/env python3
"""Reconcile the delivered VoxLAD reference fields with the Table 1 VoxLAD row.

Reads the three delivered VoxLAD fields (LAD, PAD, WAD), counts their negative,
zero and non-finite voxels, and integrates each to an area index on the paper's
subplot under three treatments of non-positive voxels and two ground-area
denominators. Also reads the MATLAB driver for any scaling to a target, checks
that the delivered LAD field is an unscaled subset of the driver's full-plot
output, and measures the frame offset of the WAD field against the PAD field.

Treatments of the best-scan density of a voxel:
    kept     every finite value, negatives included (the field as delivered)
    dropped  positive values only (what ``VerticalProfileCalibrator._load_voxlad_data`` keeps)
    clamped  negatives set to zero, the voxel retained

Denominators:
    ground     the subplot polygon area (manuscript/analysis/subplot_hull_xy.txt)
    footprint  N_col x 0.0625 m2, N_col = voxel columns holding at least one
               retained voxel (the manuscript's area-index definition)

Run from anywhere:
    python manuscript/analysis/voxlad_reference_reconciliation.py

Writes manuscript/computed/voxlad_ref_*.tex and
manuscript/computed/voxlad_reference_reconciliation.json.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
COMPUTED = REPO / "manuscript" / "computed"
HULL = REPO / "manuscript" / "analysis" / "subplot_hull_xy.txt"
FIELD_DIR = REPO / "input" / "calibration_models" / "voxlad"
VOXEL = 0.25
PUBLISHED = {"lad": 2.19, "wad": 0.83, "pad": 2.79}

# path relative to the repository root, sha256 of the file this analysis was written against
INPUTS = {
    "lad": ("input/calibration_models/voxlad/voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_lad_transect.txt",
            "f9d807881e3cce3b267ec8edf189946dbffd6c645e108db79e0c27e498c96b2d"),
    "pad": ("input/calibration_models/voxlad/voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_pad_transect.txt",
            "994df47a5c5cf04266bde8069e9af66bc8253c7d184934a42370eb3143ba128c"),
    "wad": ("input/calibration_models/voxlad/voxlad_tls_britz_oak_leaf_off_wad_g_erecto_transect.txt",
            "ba0daab65ae893f49ef74df9a8c9b124f7c768aab094a0a5e6cb8927a551e006"),
    "driver": ("voxlad/voxlad_v3_britz_oak_seg_scan_pos_42_43_53_r_0_00035_lad.m",
               "f07bdc6d60ae16536e7c171d3522d57edbd32fc933d8927f6f1408b6709a7445"),
    "lad_full_plot": ("voxlad/voxlad_v3_britz_oak_seg_scan_pos_42_43_53_g_plagio_vox_0_25_r_0_00035_lad.txt",
                      "4e650d77b30a9fa5a1ce729221aba9398a1e3df5f226b1527628787ad82e6d1b"),
}
SCALING_WORDS = ("litter", "target", "scal", "calib", "normali", "2.19", "lai")


def checked_path(name):
    """Path of a pinned input; refuses a file that is missing or not the one analysed."""
    relative, expected = INPUTS[name]
    path = REPO / relative
    if not path.is_file():
        sys.exit(f"ERROR: input '{name}' not found: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        sys.exit(f"ERROR: input '{name}' has sha256 {actual}, expected {expected}: {path}")
    return path


def load_field(path, header_rows=0):
    """Rows of a VoxLAD field: x_min y_min z_min, (LAD, percent explored) per scan, best_scan."""
    rows = np.loadtxt(path, skiprows=header_rows)
    if rows.ndim != 2 or rows.shape[1] != 10:
        sys.exit(f"ERROR: expected 10 columns (3 scans) in {path}, found shape {rows.shape}")
    return rows


def best_scan_density(rows):
    best = rows[:, 9].astype(int)
    if best.min() < 1 or best.max() > 3:
        sys.exit("ERROR: best_scan outside 1..3")
    return rows[np.arange(len(rows)), 3 + 2 * (best - 1)]


def polygon_area(vertices):
    x, y = vertices[:, 0], vertices[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside_polygon(x, y, vertices):
    """Crossing-number test with a half-open edge convention (y0 <= y < y1)."""
    inside = np.zeros(len(x), dtype=bool)
    x0, y0 = vertices[:, 0], vertices[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for ax, ay, bx, by in zip(x0, y0, x1, y1):
        if ay == by:
            continue
        crosses = ((ay <= y) & (y < by)) | ((by <= y) & (y < ay))
        x_at_y = ax + (y - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (x < x_at_y)
    return inside


def census(values):
    finite = np.isfinite(values)
    positive_mass = values[finite & (values > 0)].sum()
    negative_mass = values[finite & (values < 0)].sum()
    return {
        "voxels": int(len(values)),
        "negative": int((values < 0).sum()),
        "zero": int((values == 0).sum()),
        "positive": int((values > 0).sum()),
        "non_finite": int((~finite).sum()),
        "min": float(values[finite].min()),
        "max": float(values[finite].max()),
        "negative_mass_pct_of_positive": float(-100 * negative_mass / positive_mass),
    }


def n_columns(rows, mask):
    return len(np.unique(np.round(rows[mask, :2] / VOXEL).astype(int), axis=0))


def area_indices(rows, density, selection, ground_area):
    """Area index of the selected voxels under each treatment and denominator."""
    finite = selection & np.isfinite(density)
    positive = finite & (density > 0)
    kept_area = density[finite].sum() * VOXEL ** 3
    positive_area = density[positive].sum() * VOXEL ** 3
    footprint = {
        "kept": n_columns(rows, finite) * VOXEL ** 2,
        "dropped": n_columns(rows, positive) * VOXEL ** 2,
        "clamped": n_columns(rows, selection) * VOXEL ** 2,
    }
    surface = {"kept": kept_area, "dropped": positive_area, "clamped": positive_area}
    return {
        "voxels": int(selection.sum()),
        "ground_area_m2": float(ground_area),
        "surface_area_m2": {k: float(v) for k, v in surface.items()},
        "footprint_area_m2": {k: float(v) for k, v in footprint.items()},
        "ground": {k: float(surface[k] / ground_area) for k in surface},
        "footprint": {k: float(surface[k] / footprint[k]) for k in surface},
    }


def scan_rule_indices(rows, selection):
    """Kept-negatives index per scan-combination rule, over the columns of the selection."""
    area = n_columns(rows, selection) * VOXEL ** 2
    per_scan = rows[:, [3, 5, 7]]
    mean_of_three = np.nanmean(np.where(np.isfinite(per_scan), per_scan, np.nan), axis=1)
    out = {"column_area_m2": float(area)}
    for name, values in (("best_scan", best_scan_density(rows)), ("mean_of_three", mean_of_three),
                         ("scan_1", per_scan[:, 0]), ("scan_2", per_scan[:, 1]), ("scan_3", per_scan[:, 2])):
        use = selection & np.isfinite(values)
        out[name] = float(values[use].sum() * VOXEL ** 3 / area)
    return out


def driver_evidence(path):
    lines = path.read_text(encoding="utf-8").splitlines()

    def find(pattern):
        return [n for n, text in enumerate(lines, 1) if re.search(pattern, text)]

    return {
        "lines": len(lines),
        "scaling_words_searched": list(SCALING_WORDS),
        "scaling_word_lines": [n for n, text in enumerate(lines, 1)
                               if any(word in text.lower() for word in SCALING_WORDS)],
        "gap_count_line": find(r"^\s*Ng\(file_number\)=")[0],
        "best_scan_line": find(r"^\s*\[num_entering_pts,best_scan\]=max\(entering_pts\)")[0],
        "inversion_line": find(r"^\s*LAD=\(d_bar\(i\)")[0],
        "isreal_guard_line": find(r"^\s*if isreal\(LAD\)~=1,LAD=0; end")[0],
        "write_line": find(r"^\s*fprintf\(fidres, '%\.2f %\.0f ',LAD, percent_explored\)")[0],
        "total_lad_lines": find(r"total_LAD"),
    }


def subset_check(transect_rows, full_rows):
    """Is the delivered transect field the driver's full-plot output, row for row?"""
    key = lambda rows: [tuple(k) for k in np.round(rows[:, :3] / VOXEL).astype(int)]
    index = {k: i for i, k in enumerate(key(full_rows))}
    match = np.array([index.get(k, -1) for k in key(transect_rows)])
    joined = match >= 0
    a, b = transect_rows[joined, 3:], full_rows[match[joined], 3:]
    with np.errstate(invalid="ignore"):
        difference = np.where((a == b) | (np.isnan(a) & np.isnan(b)), 0.0, np.abs(a - b))
    full_best = best_scan_density(full_rows)
    finite = np.isfinite(full_best)
    return {
        "transect_rows": int(len(transect_rows)),
        "full_plot_rows": int(len(full_rows)),
        "rows_joined": int(joined.sum()),
        "max_abs_difference": float(np.nanmax(difference)),
        "full_plot_leaf_area_kept_m2": float(full_best[finite].sum() * VOXEL ** 3),
        "full_plot_leaf_area_positive_m2": float(full_best[finite & (full_best > 0)].sum() * VOXEL ** 3),
    }


def frame_offset(reference_rows, reference_mask, other_rows, other_mask, search_xy=3, search_z=10):
    """Translation (other minus reference) that maximises shared occupied voxels."""
    ref_origin = np.round(reference_rows[:, :3].min(axis=0) / VOXEL).astype(int)
    other_origin = np.round(other_rows[:, :3].min(axis=0) / VOXEL).astype(int)
    ref_keys = np.round(reference_rows[reference_mask, :3] / VOXEL).astype(int) - ref_origin
    other_keys = np.round(other_rows[other_mask, :3] / VOXEL).astype(int) - other_origin
    pad = max(search_xy, search_z)
    shape = np.maximum(ref_keys.max(axis=0), other_keys.max(axis=0)) + 1 + 2 * pad
    ref_grid = np.zeros(shape, dtype=bool)
    other_grid = np.zeros(shape, dtype=bool)
    ref_grid[tuple((ref_keys + pad).T)] = True
    other_grid[tuple((other_keys + pad).T)] = True
    norm = np.sqrt(ref_grid.sum() * other_grid.sum())

    def overlap(shift):
        return float((ref_grid & np.roll(other_grid, shift, axis=(0, 1, 2))).sum() / norm)

    scores = {(dx, dy, dz): overlap((dx, dy, dz))
              for dx in range(-search_xy, search_xy + 1)
              for dy in range(-search_xy, search_xy + 1)
              for dz in range(-search_z, search_z + 1)}
    best = max(scores, key=scores.get)
    offset = (other_origin - ref_origin - np.array(best)) * VOXEL
    return {
        "offset_other_minus_reference_m": [float(v) for v in offset],
        "overlap_at_best": scores[best],
        "overlap_one_voxel_lower": scores[(best[0], best[1], best[2] - 1)],
        "overlap_one_voxel_higher": scores[(best[0], best[1], best[2] + 1)],
        "overlap_by_vertical_shift_m": {f"{(other_origin[2] - ref_origin[2] - dz) * VOXEL:+.2f}": scores[(best[0], best[1], dz)]
                                        for dz in range(-search_z, search_z + 1)},
    }


def main():
    hull = np.loadtxt(HULL)
    subplot_area = polygon_area(hull)
    fields = {name: load_field(checked_path(name)) for name in ("lad", "pad", "wad")}
    density = {name: best_scan_density(rows) for name, rows in fields.items()}

    result = {
        "inputs": {name: {"path": INPUTS[name][0], "sha256": INPUTS[name][1]} for name in INPUTS},
        "subplot_polygon": {"path": str(HULL.relative_to(REPO)), "vertices": int(len(hull)),
                            "area_m2": float(subplot_area)},
        "published_table1_row": PUBLISHED,
        "fields": {},
    }

    for name, rows in fields.items():
        everywhere = np.ones(len(rows), dtype=bool)
        in_subplot = inside_polygon(rows[:, 0] + VOXEL / 2, rows[:, 1] + VOXEL / 2, hull)
        entry = {
            "extent": {axis: [float(rows[:, i].min()), float(rows[:, i].max())] for i, axis in enumerate("xyz")},
            "census_best_scan": census(density[name]),
            "census_per_scan": {f"scan_{s + 1}": census(rows[:, 3 + 2 * s]) for s in range(3)},
            "first_row_best_scan_density": float(density[name][0]),
            "whole_field": area_indices(rows, density[name], everywhere, subplot_area),
            "scan_rules_kept_whole_field": scan_rule_indices(rows, everywhere),
        }
        if in_subplot.any():
            entry["subplot"] = area_indices(rows, density[name], in_subplot, subplot_area)
            entry["scan_rules_kept_subplot"] = scan_rule_indices(rows, in_subplot)
        else:
            entry["subplot"] = None
        entry["table1_reproduction"] = round(entry["whole_field"]["footprint"]["dropped"], 2)
        entry["table1_reproduced"] = entry["table1_reproduction"] == PUBLISHED[name]
        result["fields"][name] = entry

    result["driver"] = driver_evidence(checked_path("driver"))
    result["delivered_lad_vs_driver_output"] = subset_check(
        fields["lad"], load_field(checked_path("lad_full_plot"), header_rows=1))
    result["wad_frame_vs_pad"] = frame_offset(
        fields["pad"], np.ones(len(fields["pad"]), dtype=bool),
        fields["wad"], np.ones(len(fields["wad"]), dtype=bool))

    lad = result["fields"]["lad"]
    values = {
        "voxlad_ref_subplot_area_m2": f"{subplot_area:.1f}",
        "voxlad_ref_lai_table1": f"{lad['whole_field']['footprint']['dropped']:.2f}",
        "voxlad_ref_wai_table1": f"{result['fields']['wad']['whole_field']['footprint']['dropped']:.2f}",
        "voxlad_ref_pai_table1": f"{result['fields']['pad']['whole_field']['footprint']['dropped']:.2f}",
        "voxlad_ref_table1_footprint_m2": f"{lad['whole_field']['footprint_area_m2']['dropped']:.1f}",
        "voxlad_ref_n_voxels": f"{lad['census_best_scan']['voxels']}",
        "voxlad_ref_n_negative": f"{lad['census_best_scan']['negative']}",
        "voxlad_ref_n_zero": f"{lad['census_best_scan']['zero']}",
        "voxlad_ref_n_nonfinite": f"{lad['census_best_scan']['non_finite']}",
        "voxlad_ref_negative_mass_pct": f"{lad['census_best_scan']['negative_mass_pct_of_positive']:.1f}",
        "voxlad_ref_wad_dz_m": f"{result['wad_frame_vs_pad']['offset_other_minus_reference_m'][2]:.2f}",
    }
    for denominator in ("ground", "footprint"):
        for treatment in ("kept", "dropped", "clamped"):
            values[f"voxlad_ref_lai_subplot_{denominator}_{treatment}"] = f"{lad['subplot'][denominator][treatment]:.2f}"
            values[f"voxlad_ref_pai_subplot_{denominator}_{treatment}"] = \
                f"{result['fields']['pad']['subplot'][denominator][treatment]:.2f}"

    COMPUTED.mkdir(parents=True, exist_ok=True)
    for name, value in values.items():
        (COMPUTED / f"{name}.tex").write_text(value)
    (COMPUTED / "voxlad_reference_reconciliation.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"Subplot polygon: {len(hull)} vertices, {subplot_area:.2f} m2")
    for name in ("lad", "pad", "wad"):
        entry = result["fields"][name]
        c = entry["census_best_scan"]
        print(f"\n{name.upper()}: {c['voxels']} voxels; best scan negative {c['negative']}, zero {c['zero']}, "
              f"positive {c['positive']}, non-finite {c['non_finite']}")
        for label in ("whole_field", "subplot"):
            block = entry[label]
            if block is None:
                print(f"  {label}: no voxel inside the subplot polygon (field is in another frame)")
                continue
            for denominator in ("ground", "footprint"):
                print(f"  {label:11s} {denominator:9s} " + "  ".join(
                    f"{t} {block[denominator][t]:.4f}" for t in ("kept", "dropped", "clamped")))
        print(f"  Table 1 value {PUBLISHED[name]}: whole field, dropped, footprint -> "
              f"{entry['table1_reproduction']} ({'reproduced' if entry['table1_reproduced'] else 'NOT reproduced'})")
    d = result["driver"]
    print(f"\nDriver: lines with a scaling word {d['scaling_word_lines'] or 'none'}; inversion :{d['inversion_line']}, "
          f"isreal guard :{d['isreal_guard_line']}, write :{d['write_line']}, total_LAD :{d['total_lad_lines']}")
    s = result["delivered_lad_vs_driver_output"]
    print(f"Delivered LAD vs driver full-plot output: {s['rows_joined']}/{s['transect_rows']} rows joined, "
          f"max abs difference {s['max_abs_difference']:.1e}")
    w = result["wad_frame_vs_pad"]
    print(f"WAD frame minus PAD frame (m): {w['offset_other_minus_reference_m']}; shared-voxel score "
          f"{w['overlap_at_best']:.3f} (one voxel lower {w['overlap_one_voxel_lower']:.3f}, "
          f"higher {w['overlap_one_voxel_higher']:.3f})")
    print(f"\nWrote {len(values)} .tex values and voxlad_reference_reconciliation.json to {COMPUTED}")


if __name__ == "__main__":
    main()
