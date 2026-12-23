#!/usr/bin/env python3
"""Whole-plot plant area index: airborne LiDAR through AMAPVox against VoxPy, on one polygon.

What it compares
    VoxPy     the PAD voxel field of the primary whole-plot run (548 segmented trees),
              output/britz_oak_whole_plot_v005_boundary_taper/all_trees_combined_pad.csv
    AMAPVox   a voxel space written by AMAPVox from the drone LiDAR cloud of 9 July 2024
              (``--vox``).  PAD is computed here from its ``transmittance`` column the way
              AMAPVox's R ``plantAreaDensity`` does: PAD = -ln(T) / G with G = 0.5 (uniform
              leaf angles), capped at ``PAD_MAX``, undefined where fewer than ``PULSE_MIN``
              pulses crossed the voxel.

Ground area
    Both are integrated over ONE polygon: the convex hull of the 88 leaf-on scanner
    positions (manuscript/analysis/wholeplot_hull_xy.txt, 2,018.0 m2).  A voxel column is
    inside when its centre is inside (crossing-number test, half-open edges).  The area index
    is the plant surface of the inside columns divided by the polygon area, not by the
    occupied columns, so it is lower than the manuscript's whole-plot PAI (3.09), which
    divides by the 1,766 m2 of occupied columns.  ``compare`` refuses two indices whose
    ground areas differ.  No column of one lattice is joined to a column of the other.

Frames
    The VoxPy cloud is in the leaf-on RiSCAN project frame (PRCS).  The airborne voxel space
    is in ETRS89 / UTM 33N with heights above the GCG2016 geoid.  Airborne voxel centres are
    taken into PRCS through the project's POP matrix (project.rsp) after adding the geoid
    separation.  UTM grid distances are 0.99966 of true distances here, so airborne column
    areas and voxel volumes are computed from the transformed lattice, not from 0.25 m.

Checks the script makes before it lets a number be quoted
    registration   canopy top height of both sources on a 0.5 m grid, correlated over
                   horizontal shifts; verified only when the best shift is zero to within
                   one cell.  It is made from the echoes of the voxel space and, with
                   ``--cloud``, from the airborne point cloud itself, which also gives the
                   vertical offsets (airborne ground against the tree bases, and canopy top
                   against canopy top).  Profiles count as co-registered only when both
                   vertical offsets are within one voxel; otherwise only the whole-polygon
                   integrals may be compared.
    shots          with ``--cloud``: the number of distinct GPS times in the cloud.  AMAPVox
                   builds one shot from all points that share a GPS time, so a cloud with
                   far fewer distinct times than first returns cannot be voxelised correctly.
    product        the airborne voxel space integrated over the SUBPLOT polygon must
                   reproduce the published subplot airborne field
                   (input/calibration_models/amapvox/amapvox_pad_uls_transect.csv) to within
                   ``PRODUCT_TOLERANCE`` (10%, fixed before the Zenodo models were run).  If it
                   does not, no ``.tex`` value is written.  The same check reports where the
                   published field sits in the voxel space (best 3-D shift and correlation).

What this check can and cannot show
    Plant area only (AMAPVox does not separate leaf from wood), from a different platform
    and a different estimator, which already differs from VoxPy by 10 to 18% on the subplot.
    It can show a gross failure of the whole-plot VoxPy field.  It does not validate
    per-tree density.

Which airborne product
    The voxel models the paper used are in the Zenodo record 10.5281/zenodo.18608872
    (UAV-Lidar_vox-models.zip).  They are written with "skip empty voxels", so voxels absent
    from the file are unsampled.  Their PAD comes from AMAPVox's R function, not from the
    formula above: run ``airborne_amapvox_pad.R`` on the voxel space and pass its table as
    ``--pad-table``.  Each column of the table is compared as written (pad.max 10) and cut at
    3.0, the cap of the published subplot field; the cut copy of ``pad_as_published`` is the
    variant the product check and the .tex values use.  Without ``--pad-table`` the formula
    above is used (the 2024 product on disk, kept as airborne_ondisk2024_*).

Polygons
    Every index is reported over three polygons: the whole-plot hull, the oak plot boundary
    published with the record (zenodo_oakplot_boundary_utm33n.txt, 1,490.7 m2 in the project
    frame) and the subplot.  A polygon counts as covered when the airborne columns inside it
    add up to its area within 1%; values for an uncovered polygon are not written to .tex.

Run:
    Rscript manuscript/analysis/airborne_amapvox_pad.R <space.vox> <pad.csv>
    python manuscript/analysis/wholeplot_airborne_check.py --vox <space.vox> --pad-table <pad.csv>
        [--cloud LAS] [--voxpy-run DIR] [--published-subplot CSV] [--name STEM]

Writes manuscript/computed/<STEM>_check.json and <STEM>_profiles.csv (STEM defaults to
airborne_wholeplot), and <STEM>_<polygon>_*.tex for each polygon that passes every check.
"""

import argparse
import hashlib
import io
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voxlad_reference_reconciliation import inside_polygon, polygon_area  # noqa: E402

COMPUTED = REPO / "manuscript" / "computed"
WHOLE_PLOT_HULL = REPO / "manuscript" / "analysis" / "wholeplot_hull_xy.txt"
SUBPLOT_HULL = REPO / "manuscript" / "analysis" / "subplot_hull_xy.txt"
VOXPY_RUN = REPO / "output" / "britz_oak_whole_plot_v005_boundary_taper"
PUBLISHED_SUBPLOT_AIRBORNE = REPO / "input" / "calibration_models" / "amapvox" / "amapvox_pad_uls_transect.csv"
DEFAULT_VOX = Path("data/lidar/als/AMAPvox_Britz_Palm-study/all_points_pad-pai/"
                   "voxel_files_Amapvox/oak_voxel_25cm_v1_100perc.vox")
VOXPY_VOXEL = 0.25

# Leaf-on RiSCAN project, /project/pop/matrix of britz_oak3.5mm1200KHZ.RiSCAN/project.rsp
# (sha256 3656707790df0e1bb486497550185be5af210383ff5e8ebca2766bca834bcec4): PRCS -> EPSG:4936.
POP = np.array([
    [-0.23912605144962208, -0.77421931650397901, 0.58600612750228493, 3745656.2515008083],
    [0.97098853315480166, -0.19066755354494272, 0.14431615469888922, 922445.48617213312],
    [4.1749913210284205e-11, 0.60351498239670733, 0.79735165769107302, 5062424.9142690355],
    [0.0, 0.0, 0.0, 1.0],
])
PROJECT_RSP_SHA256 = "3656707790df0e1bb486497550185be5af210383ff5e8ebca2766bca834bcec4"
# Ellipsoidal height minus DHHN2016 height at the project origin, from PROJ's
# "ETRS89 to DHHN2016 height (1)" (GCG2016 grid).  It varies by less than 1 cm over the plot.
GEOID_SEPARATION_M = 37.893
AIRBORNE_CRS = "EPSG:25833"

# Settings of the PAD export that sits beside the voxel space on disk (AMAPVox R defaults);
# that export is reproduced voxel for voxel by these values.
LEAF_PROJECTION_G = 0.5
PAD_MAX = 5.0
PULSE_MIN = 5

# The Zenodo record 10.5281/zenodo.18608872 holds the airborne voxel models the paper used.  Its
# PAD export uses pad.max 10 and pulse.min 100; the published subplot field is that PAD cut at 3.
RECORD_BOUNDARY_UTM = REPO / "manuscript" / "analysis" / "zenodo_oakplot_boundary_utm33n.txt"
RECORD_BOUNDARY_HEIGHT_M = 46.72        # DHHN2016 height of the project origin; the result moves < 1 mm with it
PUBLISHED_FIELD_CAP = 3.0
PUBLISHED_MATCH_SEARCH_M = 4.0
COVERAGE_TOLERANCE = 0.01

GROUND_CLASS = 2
REGISTRATION_CELL_M = 0.5
REGISTRATION_SEARCH_M = 15.0
PRODUCT_TOLERANCE = 0.10


class GroundAreaMismatchError(ValueError):
    """Two area indices were asked to be compared over different ground areas."""


@dataclass(frozen=True)
class GroundArea:
    """The ground an area index is divided by: a polygon and the rule for what is inside it."""
    polygon_sha256: str
    area_m2: float
    rule: str


@dataclass(frozen=True)
class AreaIndex:
    source: str
    value: float
    surface_m2: float
    ground: GroundArea


@dataclass(frozen=True)
class VoxelSpace:
    """An AMAPVox voxel space, arrays indexed [i, j, k]."""
    min_corner: np.ndarray
    resolution: np.ndarray
    split: tuple
    echoes: np.ndarray
    pulses: np.ndarray
    transmittance: np.ndarray
    sha256: str
    build_version: str


INSIDE_RULE = "voxel column centre inside the polygon (crossing-number test, half-open edges)"


def read_polygon(path):
    vertices = np.loadtxt(path)
    ground = GroundArea(polygon_sha256=hashlib.sha256(np.ascontiguousarray(vertices).tobytes()).hexdigest(),
                        area_m2=float(polygon_area(vertices)), rule=INSIDE_RULE)
    return vertices, ground


def compare(a, b):
    """Relative difference of two area indices; refused unless both divide by the same ground."""
    if a.ground != b.ground:
        raise GroundAreaMismatchError(
            f"{a.source} is over {a.ground.area_m2:.1f} m2 ({a.ground.rule}; polygon {a.ground.polygon_sha256[:12]}) "
            f"and {b.source} over {b.ground.area_m2:.1f} m2 ({b.ground.rule}; polygon {b.ground.polygon_sha256[:12]}); "
            "area indices over different ground areas are not compared")
    return {"ratio": a.value / b.value, "difference_pct": 100.0 * (a.value - b.value) / b.value,
            "ground_area_m2": a.ground.area_m2}


def read_voxel_space(path):
    """Read an AMAPVox .vox file in one pass, hashing the bytes that are parsed."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    header = {}
    n_header = 0
    for line in io.BytesIO(raw):
        text = line.decode().strip()
        n_header += 1
        if text.startswith("#"):
            key, _, value = text[1:].partition(":")
            header[key] = value
        elif text != "VOXEL SPACE":
            break
    def triple(key):
        return np.array([float(v) for v in header[key].strip("()").split(",")])
    split = tuple(int(v) for v in triple("split"))
    table = pd.read_csv(io.BytesIO(raw), sep=" ", skiprows=n_header - 1,
                        usecols=["i", "j", "k", "nbEchos", "nbSampling", "transmittance"])
    del raw
    index = (table["i"].to_numpy(), table["j"].to_numpy(), table["k"].to_numpy())
    if len(table) > split[0] * split[1] * split[2] or any(axis.min() < 0 or axis.max() >= n
                                                          for axis, n in zip(index, split)):
        sys.exit(f"ERROR: {path} holds {len(table)} voxels, some outside the {split} its header declares")
    def grid(column, fill):
        values = np.full(split, fill, dtype=float)
        values[index] = table[column].to_numpy()
        return values
    # AMAPVox leaves out voxels no pulse crossed when "skip empty voxels" is set: no pulses, no value.
    return VoxelSpace(min_corner=triple("min_corner"), resolution=triple("res"), split=split,
                      echoes=grid("nbEchos", 0.0), pulses=grid("nbSampling", 0.0),
                      transmittance=grid("transmittance", np.nan), sha256=digest,
                      build_version=header.get("build-version", "unknown"))


def airborne_to_project(easting, northing, height):
    """ETRS89 / UTM 33N with GCG2016 heights -> leaf-on project frame (PRCS), metres."""
    to_geocentric = pyproj.Transformer.from_crs(AIRBORNE_CRS, "EPSG:4936", always_xy=True)
    x, y, z = to_geocentric.transform(np.asarray(easting, float), np.asarray(northing, float),
                                      np.asarray(height, float) + GEOID_SEPARATION_M)
    geocentric = np.column_stack([x, y, z, np.ones(len(x))])
    return (np.linalg.inv(POP) @ geocentric.T).T[:, :3]


def plant_area_density(space, pulse_min=PULSE_MIN, pad_max=PAD_MAX):
    """PAD (m2/m3) per voxel; NaN where fewer than ``pulse_min`` pulses crossed the voxel."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pad = np.minimum(-np.log(space.transmittance) / LEAF_PROJECTION_G, pad_max)
    return np.where((space.pulses >= pulse_min) & np.isfinite(space.transmittance), pad, np.nan)


def column_geometry(space):
    """PRCS centre (x, y) of every column at mid-height of the space, and the area of one column."""
    ni, nj, nk = space.split
    i, j = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
    mid_height = space.min_corner[2] + 0.5 * nk * space.resolution[2]
    centres = airborne_to_project(space.min_corner[0] + (i.ravel() + 0.5) * space.resolution[0],
                                  space.min_corner[1] + (j.ravel() + 0.5) * space.resolution[1],
                                  np.full(i.size, mid_height)).reshape(ni, nj, 3)
    step_i = centres[1, 0, :2] - centres[0, 0, :2]
    step_j = centres[0, 1, :2] - centres[0, 0, :2]
    return centres[:, :, :2], float(abs(step_i[0] * step_j[1] - step_i[1] * step_j[0]))


def layer_heights(space):
    """PRCS z of the centre of every layer k, and the true thickness of a layer."""
    nk = space.split[2]
    ni, nj = space.split[0] // 2, space.split[1] // 2
    easting = np.full(nk, space.min_corner[0] + (ni + 0.5) * space.resolution[0])
    northing = np.full(nk, space.min_corner[1] + (nj + 0.5) * space.resolution[1])
    z = airborne_to_project(easting, northing, space.min_corner[2] + (np.arange(nk) + 0.5) * space.resolution[2])[:, 2]
    return z, float(np.mean(np.diff(z)))


def airborne_area_index(space, pad, vertices, ground, source="AMAPVox airborne"):
    """PAI of the columns inside the polygon, its vertical profile and how well it was sampled.

    Unsampled voxels count as zero in ``value``.  ``layer_mean_filled`` gives every unsampled
    voxel the mean of the sampled voxels of its layer inside the polygon, AMAPVox's own
    convention for a PAI profile; the two bracket the effect of occlusion.
    """
    centres, column_area = column_geometry(space)
    inside = inside_polygon(centres[:, :, 0].ravel(), centres[:, :, 1].ravel(), vertices).reshape(space.split[:2])
    z, thickness = layer_heights(space)
    pad_inside = pad[inside]
    sampled = np.isfinite(pad_inside)
    layer_sum = np.nansum(pad_inside, axis=0)
    layer_surface = layer_sum * column_area * thickness
    n_sampled = sampled.sum(axis=0)
    layer_mean = np.divide(layer_sum, n_sampled, out=np.zeros_like(layer_sum), where=n_sampled > 0)
    filled_surface = layer_mean * inside.sum() * column_area * thickness
    profile = pd.DataFrame({
        "source": source, "z_centre_m": z, "layer_thickness_m": thickness,
        "pad_mean_m2_m3": layer_surface / (ground.area_m2 * thickness),
        "pai_layer": layer_surface / ground.area_m2,
        "sampled_fraction": n_sampled / max(int(inside.sum()), 1),
        "pai_layer_mean_filled": filled_surface / ground.area_m2,
    })
    index = AreaIndex(source=source, value=float(layer_surface.sum() / ground.area_m2),
                      surface_m2=float(layer_surface.sum()), ground=ground)
    detail = {
        "columns_inside": int(inside.sum()), "column_area_m2": column_area,
        "area_of_inside_columns_m2": float(inside.sum() * column_area),
        "layer_thickness_m": thickness,
        "pai_layer_mean_filled": float(filled_surface.sum() / ground.area_m2),
        "sampled_fraction_of_voxels": float(sampled.mean()),
        "voxels_with_pad_above_zero": int((pad_inside > 0).sum()),
        "echoes_inside": float(space.echoes[inside].sum()),
        "median_pulses_per_voxel": float(np.median(space.pulses[inside])),
    }
    return index, profile, detail


def voxpy_area_index(field, vertices, ground, source="VoxPy"):
    """PAI of the VoxPy voxels whose column centre is inside the polygon, and its profile."""
    inside = inside_polygon(field["x"].to_numpy(), field["y"].to_numpy(), vertices)
    voxels = field[inside]
    surface = voxels.groupby("z")["density_value"].sum() * VOXPY_VOXEL ** 3
    profile = pd.DataFrame({
        "source": source, "z_centre_m": surface.index.to_numpy(), "layer_thickness_m": VOXPY_VOXEL,
        "pad_mean_m2_m3": surface.to_numpy() / (ground.area_m2 * VOXPY_VOXEL),
        "pai_layer": surface.to_numpy() / ground.area_m2,
    })
    index = AreaIndex(source=source, value=float(surface.sum() / ground.area_m2),
                      surface_m2=float(surface.sum()), ground=ground)
    detail = {"voxels_inside": int(inside.sum()), "voxels_outside": int((~inside).sum()),
              "surface_outside_m2": float(field.loc[~inside, "density_value"].sum() * VOXPY_VOXEL ** 3),
              "columns_inside": int(voxels.groupby(["x", "y"]).ngroups)}
    return index, profile, detail


def top_surface(x, y, z, origin, shape, cell=REGISTRATION_CELL_M):
    """Highest z per cell of a grid; NaN where the cell holds nothing.  Cells are keyed by floor."""
    surface = np.full(shape, np.nan)
    ix = np.floor((x - origin[0]) / cell).astype(int)
    iy = np.floor((y - origin[1]) / cell).astype(int)
    keep = (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
    order = np.argsort(z[keep])
    surface[ix[keep][order], iy[keep][order]] = z[keep][order]
    return surface


def registration_check(airborne_xyz, voxpy_xyz, cell=REGISTRATION_CELL_M, search=REGISTRATION_SEARCH_M):
    """Correlate the canopy top height of the two sources over horizontal shifts of the airborne one."""
    low = np.floor(np.minimum(airborne_xyz[:, :2].min(axis=0), voxpy_xyz[:, :2].min(axis=0)))
    high = np.ceil(np.maximum(airborne_xyz[:, :2].max(axis=0), voxpy_xyz[:, :2].max(axis=0)))
    shape = tuple(((high - low) / cell).astype(int) + 1)
    air = top_surface(*airborne_xyz.T, low, shape, cell)
    vox = top_surface(*voxpy_xyz.T, low, shape, cell)
    steps = int(round(search / cell))
    rows = []
    for sx in range(-steps, steps + 1):
        for sy in range(-steps, steps + 1):
            a = air[max(0, -sx):shape[0] - max(0, sx), max(0, -sy):shape[1] - max(0, sy)]
            v = vox[max(0, sx):shape[0] - max(0, -sx), max(0, sy):shape[1] - max(0, -sy)]
            both = np.isfinite(a) & np.isfinite(v)
            if both.sum() < 100:
                continue
            rows.append((sx * cell, sy * cell, float(np.corrcoef(a[both], v[both])[0, 1]),
                         int(both.sum()), float(np.median(a[both] - v[both]))))
    table = pd.DataFrame(rows, columns=["shift_x_m", "shift_y_m", "r", "cells", "median_dz_m"])
    best = table.loc[table["r"].idxmax()]
    zero = table[(table["shift_x_m"] == 0) & (table["shift_y_m"] == 0)].iloc[0]
    verified = bool(abs(best["shift_x_m"]) <= cell and abs(best["shift_y_m"]) <= cell)
    return {
        "cell_m": cell, "search_m": search,
        "r_at_zero_shift": float(zero["r"]), "cells_at_zero_shift": int(zero["cells"]),
        "median_airborne_minus_voxpy_top_at_zero_shift_m": float(zero["median_dz_m"]),
        "best_shift_m": [float(best["shift_x_m"]), float(best["shift_y_m"])], "r_at_best_shift": float(best["r"]),
        "median_airborne_minus_voxpy_top_at_best_shift_m": float(best["median_dz_m"]),
        "verified": verified,
        "rule": "verified when the correlation of canopy top heights peaks within one cell of zero shift",
    }


def echo_centres(space):
    """PRCS centres of the airborne voxels that hold at least one echo."""
    i, j, k = np.nonzero(space.echoes > 0)
    return airborne_to_project(space.min_corner[0] + (i + 0.5) * space.resolution[0],
                               space.min_corner[1] + (j + 0.5) * space.resolution[1],
                               space.min_corner[2] + (k + 0.5) * space.resolution[2])


def cloud_checks(las_path, field):
    """Registration and shot structure measured on the airborne point cloud itself.

    Vertical offsets are airborne minus VoxPy, in the frame ``airborne_to_project`` gives:
    ground-class points against the bottom of each tree's lowest voxel (0.5 m cells), and
    canopy top against canopy top where both sources have one.
    """
    import laspy

    raw = Path(las_path).read_bytes()          # one pass: the bytes hashed are the bytes parsed
    digest = hashlib.sha256(raw).hexdigest()
    las = laspy.read(io.BytesIO(raw))
    del raw
    ground = np.asarray(las.classification) == GROUND_CLASS
    xyz = airborne_to_project(np.asarray(las.x), np.asarray(las.y), np.asarray(las.z))
    horizontal = registration_check(xyz[~ground], field[["x", "y", "z"]].to_numpy())

    cell = REGISTRATION_CELL_M
    ground_height = pd.DataFrame({"cx": np.floor(xyz[ground, 0] / cell).astype(int),
                                  "cy": np.floor(xyz[ground, 1] / cell).astype(int),
                                  "z": xyz[ground, 2]}).groupby(["cx", "cy"])["z"].median()
    lowest = field[field["z"] == field.groupby("tree_id")["z"].transform("min")]
    base = lowest.groupby("tree_id").agg(x=("x", "mean"), y=("y", "mean"), z=("z", "min"))
    keys = zip(np.floor(base["x"] / cell).astype(int), np.floor(base["y"] / cell).astype(int))
    offset = np.array([ground_height.get(key, np.nan) for key in keys]) - (base["z"].to_numpy() - VOXPY_VOXEL / 2)
    offset = offset[np.isfinite(offset)]
    ground_offset = float(np.median(offset))
    top_offset = horizontal["median_airborne_minus_voxpy_top_at_zero_shift_m"]
    gps_time = np.asarray(las.gps_time)
    return {
        "cloud": {"path": str(las_path), "sha256": digest, "points": int(len(gps_time)),
                  "ground_class_points": int(ground.sum())},
        "horizontal": horizontal,
        "vertical": {
            "airborne_ground_minus_tree_base_m": {"median": ground_offset, "trees": int(len(offset)),
                                                  "p25": float(np.percentile(offset, 25)),
                                                  "p75": float(np.percentile(offset, 75))},
            "airborne_minus_voxpy_canopy_top_m": top_offset,
            "verified": bool(abs(ground_offset) <= VOXPY_VOXEL and abs(top_offset) <= VOXPY_VOXEL),
            "rule": "verified when both offsets are within one voxel (0.25 m)",
        },
        "shots": {
            "distinct_gps_times": int(len(np.unique(gps_time))),
            "points_per_distinct_gps_time": float(len(gps_time) / len(np.unique(gps_time))),
            "return_numbers_present": sorted(int(r) for r in np.unique(np.asarray(las.return_number))),
            "number_of_returns_present": sorted(int(r) for r in np.unique(np.asarray(las.number_of_returns))),
            "note": "AMAPVox builds one shot from all points that share a GPS time (LasShotExtractor.nextLasPoints)",
        },
    }


def published_subplot_index(path, vertices, ground):
    """The published subplot airborne PAD field integrated over the subplot polygon."""
    field = pd.read_csv(path).rename(columns={"pad": "density_value"})
    index, _, _ = voxpy_area_index(field, vertices, ground, source="published subplot airborne field")
    return index


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_pad_table(path, space):
    """PAD per voxel written by AMAPVox's own R function (airborne_amapvox_pad.R), one array per column.

    Voxels the table leaves empty (fewer pulses than its pulse minimum) and voxels absent from
    it are NaN: not sampled.
    """
    table = pd.read_csv(path)
    index = (table["i"].to_numpy(), table["j"].to_numpy(), table["k"].to_numpy())
    if any(axis.min() < 0 or axis.max() >= n for axis, n in zip(index, space.split)):
        sys.exit(f"ERROR: {path} holds voxels outside the {space.split} voxel space")
    if not np.array_equal(space.pulses[index] > 0, np.ones(len(table), dtype=bool)):
        sys.exit(f"ERROR: {path} lists voxels the voxel space has no pulses in; it belongs to another space")
    fields = {}
    for column in table.columns.drop(["i", "j", "k"]):
        values = np.full(space.split, np.nan)
        values[index] = table[column].to_numpy()
        fields[column] = values
    return fields


def record_boundary(path=RECORD_BOUNDARY_UTM):
    """The oak plot boundary of the Zenodo record, taken into the project frame."""
    utm = np.loadtxt(path)
    vertices = airborne_to_project(utm[:, 0], utm[:, 1], np.full(len(utm), RECORD_BOUNDARY_HEIGHT_M))[:, :2]
    ground = GroundArea(polygon_sha256=hashlib.sha256(np.ascontiguousarray(utm).tobytes()).hexdigest(),
                        area_m2=float(polygon_area(vertices)), rule=INSIDE_RULE)
    return vertices, ground


def published_field_match(space, pad, published_csv, margin=PUBLISHED_MATCH_SEARCH_M):
    """Is the published subplot field a resampling of this voxel space?  Best 3-D shift and correlation.

    The airborne PAD is resampled by nearest voxel onto the lattice of the published field and
    cross-correlated with it over shifts of whole 0.25 m cells up to ``margin``.  ``shift_m`` is
    the displacement of the published field from where the frame transform puts the voxel space.
    """
    from scipy.signal import fftconvolve
    from scipy.spatial import cKDTree

    published = pd.read_csv(published_csv)
    i, j, k = np.nonzero(np.isfinite(pad))
    centres = airborne_to_project(space.min_corner[0] + (i + 0.5) * space.resolution[0],
                                  space.min_corner[1] + (j + 0.5) * space.resolution[1],
                                  space.min_corner[2] + (k + 0.5) * space.resolution[2])
    axes = [np.arange(published[c].min() - margin, published[c].max() + margin + 1e-9, VOXPY_VOXEL) for c in "xyz"]
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance, nearest = cKDTree(centres).query(lattice, distance_upper_bound=0.3)
    found = np.isfinite(distance)
    resampled = np.zeros(len(lattice))
    resampled[found] = pad[i, j, k][nearest[found]]
    resampled = resampled.reshape([len(a) for a in axes])
    cells = tuple(np.rint((published[c].to_numpy() - a[0]) / VOXPY_VOXEL).astype(int) for c, a in zip("xyz", axes))
    target = np.zeros(resampled.shape)
    target[cells] = published["pad"].to_numpy()
    mask = np.zeros(resampled.shape, dtype=bool)
    mask[cells] = True
    correlation = fftconvolve(resampled - resampled.mean(), np.where(mask, target - target[mask].mean(), 0.0)[::-1, ::-1, ::-1],
                              mode="same")
    shift = np.array(np.unravel_index(np.argmax(correlation), correlation.shape)) - np.array(correlation.shape) // 2

    def pearson(cell_shift):
        return float(np.corrcoef(np.roll(resampled, tuple(-np.asarray(cell_shift)), (0, 1, 2))[mask], target[mask])[0, 1])

    matched = np.roll(resampled, tuple(-shift), (0, 1, 2))[mask]
    return {"shift_m": (-shift * VOXPY_VOXEL).tolist(), "r_at_shift": pearson(shift), "r_at_zero_shift": pearson((0, 0, 0)),
            "pad_sum_ratio_at_shift": float(matched.sum() / target[mask].sum()), "search_m": margin,
            "voxels_of_published_field": int(mask.sum())}


def polygon_report(space, variants, field, vertices, ground):
    """VoxPy and every airborne variant over one polygon, and how much of it the airborne space covers."""
    voxpy, voxpy_profile, voxpy_detail = voxpy_area_index(field, vertices, ground)
    report = {"ground_area": asdict(ground), "voxpy_pai": voxpy.value,
              "voxpy": voxpy_detail | {"surface_m2": voxpy.surface_m2}, "airborne": {}}
    profiles = [voxpy_profile]
    for name, pad in variants.items():
        index, profile, detail = airborne_area_index(space, pad, vertices, ground, source=f"AMAPVox airborne, {name}")
        report["airborne"][name] = {"pai": index.value, "comparison": compare(index, voxpy),
                                    "surface_m2": index.surface_m2} | detail
        profiles.append(profile)
    covered = next(iter(report["airborne"].values()))["area_of_inside_columns_m2"] / ground.area_m2
    report["covered_fraction"] = float(covered)
    report["covered"] = bool(abs(covered - 1.0) <= COVERAGE_TOLERANCE)
    return report, pd.concat(profiles, ignore_index=True)


def collect(vox_path, cloud_path=None, pad_table=None, voxpy_run=VOXPY_RUN,
            published_subplot=PUBLISHED_SUBPLOT_AIRBORNE):
    polygons = {"whole_plot_hull": read_polygon(WHOLE_PLOT_HULL), "record_boundary": record_boundary(),
                "subplot": read_polygon(SUBPLOT_HULL)}
    voxpy_csv = Path(voxpy_run) / "all_trees_combined_pad.csv"
    field = pd.read_csv(voxpy_csv, usecols=["x", "y", "z", "density_value", "tree_id"])
    space = read_voxel_space(vox_path)
    if pad_table:
        table = read_pad_table(pad_table, space)
        variants = {}
        for column, pad in table.items():
            variants[column] = pad
            variants[f"{column}_capped_{PUBLISHED_FIELD_CAP:g}"] = np.minimum(pad, PUBLISHED_FIELD_CAP)
        primary = f"pad_as_published_capped_{PUBLISHED_FIELD_CAP:g}"
        settings = {"source": "AMAPVox R plantAreaDensity through airborne_amapvox_pad.R",
                    "pad_table": {"path": str(pad_table), "sha256": sha256_of(pad_table)},
                    "lad": "uniform", "variable": "transmittance", "pad_max": 10, "pulse_min": 100,
                    "published_field_cap": PUBLISHED_FIELD_CAP}
    else:
        variants = {f"pulse_min_{pulse_min}_pad_max_{pad_max:g}": plant_area_density(space, pulse_min, pad_max)
                    for pulse_min in (PULSE_MIN, 1, 10) for pad_max in (PAD_MAX, 3.0, 10.0)}
        primary = f"pulse_min_{PULSE_MIN}_pad_max_{PAD_MAX:g}"
        settings = {"source": "-ln(transmittance) / G computed here", "variable": "transmittance",
                    "leaf_projection_g": LEAF_PROJECTION_G, "pad_max": PAD_MAX, "pulse_min": PULSE_MIN}
    settings["primary_variant"] = primary

    reports, profiles = {}, []
    for name, (vertices, ground) in polygons.items():
        reports[name], profile = polygon_report(space, variants, field, vertices, ground)
        profiles.append(profile.assign(polygon=name))
    registration = registration_check(echo_centres(space), field[["x", "y", "z"]].to_numpy())

    subplot_vertices, subplot_ground = polygons["subplot"]
    subplot_airborne, _, _ = airborne_area_index(space, variants[primary], subplot_vertices, subplot_ground)
    subplot_published = published_subplot_index(published_subplot, subplot_vertices, subplot_ground)
    product = compare(subplot_airborne, subplot_published)
    product_ok = bool(abs(product["ratio"] - 1.0) <= PRODUCT_TOLERANCE)

    cloud = cloud_checks(cloud_path, field) if cloud_path else None
    horizontal_ok = registration["verified"] or bool(cloud and cloud["horizontal"]["verified"])
    for report in reports.values():
        report["usable_as_check"] = bool(product_ok and horizontal_ok and report["covered"])
    result = {
        "usable_as_check": {name: report["usable_as_check"] for name, report in reports.items()},
        "profiles_co_registered": bool(cloud and horizontal_ok and cloud["vertical"]["verified"]),
        "scope": ("Plant area only, from a different platform and estimator. It can show a gross failure of "
                  "the whole-plot VoxPy field; it does not validate per-tree density."),
        "polygon_rules": {
            "whole_plot_hull": f"{WHOLE_PLOT_HULL.name}: convex hull of the 88 leaf-on scanner positions",
            "record_boundary": f"{RECORD_BOUNDARY_UTM.name}: oak plot boundary of the Zenodo record, in the project frame",
            "subplot": f"{SUBPLOT_HULL.name}: the paper's subplot hull",
            "covered": f"the airborne columns inside the polygon add up to its area within {COVERAGE_TOLERANCE:.0%}",
        },
        "polygons": reports,
        "registration_from_voxel_space": registration,
        "registration_from_cloud": cloud,
        "product_check": {
            "passes": product_ok, "tolerance": PRODUCT_TOLERANCE, "variant": primary,
            "ground_area": asdict(subplot_ground),
            "airborne_voxel_space_pai": subplot_airborne.value,
            "published_subplot_airborne_pai": subplot_published.value,
            "ratio_to_published": product["ratio"],
            "published_field": {"path": str(published_subplot), "sha256": sha256_of(published_subplot)},
            "voxel_match": published_field_match(space, variants[primary], published_subplot),
        },
        "pad_settings": settings,
        "provenance": {
            "airborne_voxel_space": {"path": str(vox_path), "sha256": space.sha256,
                                     "amapvox_build": space.build_version,
                                     "min_corner": space.min_corner.tolist(), "resolution": space.resolution.tolist(),
                                     "split": list(space.split), "crs": AIRBORNE_CRS,
                                     "heights": "GCG2016 geoid heights (DHHN2016)",
                                     "voxels_in_file": int((space.pulses > 0).sum()),
                                     "echoes": float(space.echoes.sum()),
                                     "median_pulses_per_voxel_in_file": float(np.median(space.pulses[space.pulses > 0]))},
            "voxpy_field": {"path": str(voxpy_csv), "sha256": sha256_of(voxpy_csv)},
            "transform": {"pop_source": "britz_oak3.5mm1200KHZ.RiSCAN/project.rsp",
                          "project_rsp_sha256": PROJECT_RSP_SHA256,
                          "geoid_separation_m": GEOID_SEPARATION_M},
        },
    }
    return result, pd.concat(profiles, ignore_index=True)


def tex_values(result):
    """Values for the manuscript, one set per polygon that passed every check."""
    primary = result["pad_settings"]["primary_variant"]
    values = {}
    for name, report in result["polygons"].items():
        if name == "subplot" or not report["usable_as_check"]:
            continue
        airborne = report["airborne"][primary]
        values |= {
            f"airborne_wholeplot_{name}_area_m2": f"{report['ground_area']['area_m2']:,.0f}",
            f"airborne_wholeplot_{name}_pai_amapvox": f"{airborne['pai']:.2f}",
            f"airborne_wholeplot_{name}_pai_voxpy": f"{report['voxpy_pai']:.2f}",
            f"airborne_wholeplot_{name}_pai_difference_pct": f"{airborne['comparison']['difference_pct']:+.0f}",
        }
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--vox", type=Path, default=DEFAULT_VOX, help="AMAPVox voxel space of the airborne cloud")
    parser.add_argument("--pad-table", type=Path, help="PAD per voxel from airborne_amapvox_pad.R for that voxel space")
    parser.add_argument("--cloud", type=Path, help="the airborne LAS cloud the voxel space was made from")
    parser.add_argument("--voxpy-run", type=Path, default=VOXPY_RUN, help="output folder of the VoxPy run")
    parser.add_argument("--published-subplot", type=Path, default=PUBLISHED_SUBPLOT_AIRBORNE,
                        help="the published subplot airborne PAD field")
    parser.add_argument("--name", default="airborne_wholeplot", help="stem of the files written to manuscript/computed")
    args = parser.parse_args()

    result, profiles = collect(args.vox, args.cloud, args.pad_table, args.voxpy_run, args.published_subplot)
    for stale in COMPUTED.glob(f"{args.name}_*.tex"):
        stale.unlink()
    (COMPUTED / f"{args.name}_check.json").write_text(json.dumps(result, indent=2) + "\n")
    profiles.to_csv(COMPUTED / f"{args.name}_profiles.csv", index=False, float_format="%.6g")
    primary = result["pad_settings"]["primary_variant"]
    for name, report in result["polygons"].items():
        airborne = report["airborne"][primary]
        print(f"{name} {report['ground_area']['area_m2']:.1f} m2 (airborne space covers {report['covered_fraction']:.1%}): "
              f"VoxPy PAI {report['voxpy_pai']:.3f}, airborne PAI {airborne['pai']:.3f} "
              f"({airborne['comparison']['difference_pct']:+.1f}%), unsampled voxels at their layer mean "
              f"{airborne['pai_layer_mean_filled']:.3f}; usable {report['usable_as_check']}")
    product = result["product_check"]
    registration, cloud = result["registration_from_voxel_space"], result["registration_from_cloud"]
    print(f"Registration from the voxel space: best shift {registration['best_shift_m']} m (r {registration['r_at_best_shift']:.2f}), "
          f"r at zero shift {registration['r_at_zero_shift']:.2f}, verified {registration['verified']}")
    if cloud:
        vertical, shots = cloud["vertical"], cloud["shots"]
        print(f"Registration from the cloud: best shift {cloud['horizontal']['best_shift_m']} m "
              f"(r {cloud['horizontal']['r_at_best_shift']:.2f}), verified {cloud['horizontal']['verified']}; "
              f"airborne ground {vertical['airborne_ground_minus_tree_base_m']['median']:+.2f} m against tree bases, "
              f"canopy top {vertical['airborne_minus_voxpy_canopy_top_m']:+.2f} m, vertical verified {vertical['verified']}")
        print(f"Cloud: {cloud['cloud']['points']} points share {shots['distinct_gps_times']} distinct GPS times "
              f"({shots['points_per_distinct_gps_time']:.0f} points per AMAPVox shot)")
    print(f"Profiles co-registered: {result['profiles_co_registered']}")
    match = product["voxel_match"]
    print(f"Product check on the subplot ({product['ground_area']['area_m2']:.1f} m2): this voxel space "
          f"{product['airborne_voxel_space_pai']:.3f}, published airborne field "
          f"{product['published_subplot_airborne_pai']:.3f}, passes {product['passes']}; published field found at "
          f"shift {match['shift_m']} m with r {match['r_at_shift']:.2f}")
    values = tex_values(result)
    for name, value in values.items():
        (COMPUTED / f"{name}.tex").write_text(value)
    if not values:
        print("NOT USABLE AS A CHECK: no .tex value written.")
    else:
        print(f"Wrote {len(values)} .tex values to {COMPUTED}")


if __name__ == "__main__":
    main()
