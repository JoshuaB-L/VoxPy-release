"""
Vertical-datum tests for calibration reference fields.

A reference field (VoxLAD, AmapVox, VoxPy) must be loaded in the same vertical
frame as the VoxPy density field, which uses the raw point-cloud z values. The
``britz_oak_transect_v004`` run registered the VoxLAD LAD/PAD field 2.375 m too
high (and the WAD field 1.625 m too high), because the loader of the day
subtracted the file's minimum z. The frame-consistent run is
``britz_oak_transect_v004_shared_grid``.

The fixtures under ``tests/fixtures/calibration_datum/`` are verbatim copies of
the ``all_trees_scans_calibration_models_info.csv`` each run wrote:

    britz_oak_transect_v004              sha256 370d79da1ff1...
    britz_oak_transect_v004_shared_grid  sha256 7d79cc417577...
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from voxpy.vertical_calibrator import (
    DatumMismatchError,
    VerticalProfileCalibrator,
    build_run_manifest,
    describe_reference_field,
    recorded_reference_datum,
    scaling_table_difference,
)

REPO_ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures" / "calibration_datum"
REFERENCE_DIR = REPO_ROOT / "input" / "calibration_models" / "voxlad"
VOXEL_SIZE = 0.25
needs_reference_tables = pytest.mark.skipif(
    not REFERENCE_DIR.is_dir(), reason="calibration tables not downloaded (see README, Zenodo record)")
V005_CONFIGS = sorted((REPO_ROOT / "input").glob("britz_oak_*_v005_*_config.yaml"))

WAD_FIELD_OFFSET = (
    "the delivered leaf-off WAD field is 0.75 m (three voxels) above the LAD and PAD fields, and "
    "this run fits or applies a WAD table fitted on it; WAD and WAI of this run carry that offset. "
    "britz_oak_transect_v005_samecloud_wad_registered is the fit on the registered field."
)
FITS_ON_OFFSET_WAD_FIELD = {"britz_oak_transect_v005_samecloud_config"}
APPLIES_TABLE_FROM_OFFSET_WAD_FIELD = {
    "britz_oak_whole_plot_v005_boundary_taper_config",
    "britz_oak_whole_plot_v005_last_value_config",
    "britz_oak_whole_plot_v005_slope_unclamped_config",
}


def v005_configs(known_to_fail: set) -> list:
    """The v005 configs, those carrying the WAD field offset marked as strict expected failures."""
    return [pytest.param(path, id=path.stem,
                         marks=[pytest.mark.xfail(strict=True, reason=WAD_FIELD_OFFSET)]
                         if path.stem in known_to_fail else [])
            for path in V005_CONFIGS]


@needs_reference_tables
def test_frame_consistent_run_is_in_voxpy_frame():
    fields = recorded_reference_datum(
        FIXTURES / "britz_oak_transect_v004_shared_grid_calibration_models_info.csv",
        voxel_size=VOXEL_SIZE, reference_dir=REFERENCE_DIR)

    assert {f["density_type"]: f["datum_offset_m"] for f in fields} == {"lad": 0.0, "wad": 0.0, "pad": 0.0}


@needs_reference_tables
def test_recorded_wad_field_is_three_voxels_above_the_leaf_on_fields():
    fields = recorded_reference_datum(
        FIXTURES / "britz_oak_transect_v004_shared_grid_calibration_models_info.csv",
        voxel_size=VOXEL_SIZE, reference_dir=REFERENCE_DIR)

    assert {f["density_type"]: f["cross_field_offset_m"] for f in fields} == {"lad": 0.0, "wad": 0.75, "pad": 0.0}


@needs_reference_tables
def test_v004_table_is_rejected_for_its_datum_shift():
    with pytest.raises(DatumMismatchError) as error:
        recorded_reference_datum(
            FIXTURES / "britz_oak_transect_v004_calibration_models_info.csv",
            voxel_size=VOXEL_SIZE, reference_dir=REFERENCE_DIR)

    message = str(error.value)
    assert "LAD +2.375 m" in message
    assert "WAD +1.625 m" in message
    assert "PAD +2.375 m" in message


def write_voxlad_field(path: Path) -> dict:
    """A VoxLAD field whose lowest voxels are empty, as in the Britz transect file."""
    rows = ["x y z lad_1 pe_1 lad_2 pe_2 lad_3 pe_3 best_scan"]
    for k in range(12):
        z = -2.5 + k * VOXEL_SIZE
        lad = 0.0 if z < -1.25 else 1.0
        rows.append(f"0.0 0.0 {z:.2f} {lad:.2f} 50.0 0.0 0.0 0.0 0.0 1.0")
    path.write_text("\n".join(rows) + "\n")
    return {"model_type": "voxlad", "file_paths": {"lad": str(path)}}


def test_reference_field_loads_in_its_native_frame(tmp_path):
    calibrator = VerticalProfileCalibrator(voxel_size=VOXEL_SIZE, layer_thickness=VOXEL_SIZE)

    assert calibrator.load_calibration_model("ref", write_voxlad_field(tmp_path / "ref.txt"), "voxlad")

    profile = calibrator.calibration_models["ref_lad"].vertical_profile
    assert profile.heights.min() == pytest.approx(-1.25 + VOXEL_SIZE / 2)
    assert calibrator.reference_datum_offsets["ref_lad"] == pytest.approx(VOXEL_SIZE / 2)


def test_loader_that_shifts_the_datum_fails_the_run(tmp_path, monkeypatch):
    calibrator = VerticalProfileCalibrator(voxel_size=VOXEL_SIZE, layer_thickness=VOXEL_SIZE)
    native_loader = calibrator._load_voxlad_data

    def loader_normalising_to_file_minimum(file_path):
        data = native_loader(file_path)
        data["z"] = data["z"] - (-2.5 + VOXEL_SIZE / 2)
        return data

    monkeypatch.setattr(calibrator, "_load_voxlad_data", loader_normalising_to_file_minimum)

    with pytest.raises(DatumMismatchError, match=r"\+2\.500 m"):
        calibrator.load_calibration_model("ref", write_voxlad_field(tmp_path / "ref.txt"), "voxlad")


def test_headerless_field_keeps_its_first_voxel(tmp_path):
    """The delivered Britz fields have no header line; the driver's full-plot output has one."""
    rows = [f"0.0 0.0 {k * VOXEL_SIZE:.2f} 1.00 50.0 0.0 0.0 0.0 0.0 1.0" for k in range(4)]
    (tmp_path / "ref.txt").write_text("\n".join(rows) + "\n")
    calibrator = VerticalProfileCalibrator(voxel_size=VOXEL_SIZE, layer_thickness=VOXEL_SIZE)

    assert calibrator.load_calibration_model(
        "ref", {"model_type": "voxlad", "file_paths": {"lad": str(tmp_path / "ref.txt")}}, "voxlad")

    data = calibrator.calibration_models["ref_lad"].data
    assert len(data) == 4
    assert data["z"].min() == pytest.approx(VOXEL_SIZE / 2)


def write_canopy_pair(directory: Path, wad_shift_voxels: int) -> dict:
    """LAD and WAD fields of one random canopy; the WAD frame is translated, as the Britz leaf-off field is."""
    occupied = np.argwhere(np.random.default_rng(7).random((8, 8, 12)) < 0.4) * VOXEL_SIZE
    paths = {}
    for density_type, shift in [("lad", (0.0, 0.0, 0.0)),
                                ("wad", (31.5, -28.5, wad_shift_voxels * VOXEL_SIZE))]:
        paths[density_type] = str(directory / f"{density_type}.txt")
        Path(paths[density_type]).write_text("".join(
            f"{x:.2f} {y:.2f} {z:.2f} 1.00 50.0 0.0 0.0 0.0 0.0 1.0\n" for x, y, z in occupied + shift))
    return {"model_type": "voxlad", "file_paths": paths}


def test_fields_within_one_voxel_of_each_other_load(tmp_path):
    calibrator = VerticalProfileCalibrator(voxel_size=VOXEL_SIZE, layer_thickness=VOXEL_SIZE)

    assert calibrator.load_calibration_model("ref", write_canopy_pair(tmp_path, 1), "voxlad")

    assert calibrator.cross_field_offsets == {"ref_lad": 0.0, "ref_wad": pytest.approx(VOXEL_SIZE)}


def test_field_three_voxels_above_the_others_fails_the_run(tmp_path):
    calibrator = VerticalProfileCalibrator(voxel_size=VOXEL_SIZE, layer_thickness=VOXEL_SIZE)

    with pytest.raises(DatumMismatchError, match=r"WAD \+0\.750 m"):
        calibrator.load_calibration_model("ref", write_canopy_pair(tmp_path, 3), "voxlad")


def write_table_applying_run(directory: Path, wad_shift_voxels: int) -> Path:
    """Config of a run that applies S(h) tables a calibration run recorded for ``write_canopy_pair``."""
    reference = write_canopy_pair(directory, wad_shift_voxels)["file_paths"]
    (directory / "cloud").mkdir()
    (directory / "cloud" / "cloud.asc").write_text("0 0 0\n")
    recorded, tables = [], {}
    for density_type, path in reference.items():
        field = describe_reference_field(Path(path), VOXEL_SIZE, VOXEL_SIZE)
        recorded.append({"file_path": path, "density_type": density_type,
                         "height_min": field["voxpy_frame_height_min"],
                         "height_max": field["voxpy_frame_height_max"]})
        tables[density_type] = str(directory / f"fit_{density_type}_vertical_scaling_factors.csv")
        pd.DataFrame({"height_m": [0.0, 0.25], "scaling_factor": [1.0, 2.0]}).to_csv(
            tables[density_type], index=False)
    pd.DataFrame(recorded).to_csv(directory / "fit_calibration_models_info.csv", index=False)
    config = {
        "general": {"voxel_size": VOXEL_SIZE},
        "io": {"source_path": str(directory / "cloud"), "output_dir": str(directory / "out")},
        "vertical_calibration": {
            "z_scale_factor": "profile_calibration_only_manual",
            "manual_z_scale_factors": {"interpolation_method": "boundary_taper", "file_paths": tables},
        },
    }
    (directory / "run_config.yaml").write_text(yaml.safe_dump(config))
    return directory / "run_config.yaml"


def test_run_applying_tables_fitted_within_one_voxel_gets_a_manifest(tmp_path):
    manifest = build_run_manifest(write_table_applying_run(tmp_path, 1))

    fields = manifest["vertical_calibration"]["reference_fields"]
    assert {f["density_type"]: f["cross_field_offset_m"] for f in fields} == {"lad": 0.0, "wad": VOXEL_SIZE}


def test_run_applying_tables_fitted_across_a_three_voxel_offset_fails(tmp_path):
    with pytest.raises(DatumMismatchError, match=r"WAD \+0\.750 m"):
        build_run_manifest(write_table_applying_run(tmp_path, 3))


def v005_manifest(config_path: Path, monkeypatch) -> dict:
    monkeypatch.chdir(REPO_ROOT)
    with open(config_path) as handle:
        config = yaml.safe_load(handle)
    calibration = config["vertical_calibration"]
    inputs = [Path(config["io"]["source_path"])]
    inputs += [Path(p) for p in calibration.get("manual_z_scale_factors", {}).get("file_paths", {}).values()]
    missing = [str(p) for p in inputs if not p.exists()]
    if not missing and not any(inputs[0].glob("*.asc")):
        missing = [f"{inputs[0]}/*.asc"]
    if missing:
        pytest.skip(f"run inputs not on this machine: {missing}")
    return build_run_manifest(config_path.relative_to(REPO_ROOT))


@pytest.mark.parametrize(
    "config_path", v005_configs(FITS_ON_OFFSET_WAD_FIELD | APPLIES_TABLE_FROM_OFFSET_WAD_FIELD))
def test_v005_run_reference_fields_share_one_datum_across_fields(config_path, monkeypatch):
    fields = v005_manifest(config_path, monkeypatch)["vertical_calibration"]["reference_fields"]

    assert {f["density_type"]: f.get("cross_field_offset_m") for f in fields} == {"lad": 0.0, "wad": 0.0, "pad": 0.0}


@pytest.mark.parametrize(
    "config_path", v005_configs(FITS_ON_OFFSET_WAD_FIELD | APPLIES_TABLE_FROM_OFFSET_WAD_FIELD))
def test_v005_run_reference_fields_share_the_voxpy_datum(config_path, monkeypatch):
    manifest = v005_manifest(config_path, monkeypatch)

    fields = manifest["vertical_calibration"]["reference_fields"]
    assert {f["density_type"] for f in fields} == {"lad", "wad", "pad"}
    for field in fields:
        assert abs(field["loader_offset_m"]) <= VOXEL_SIZE
        assert abs(field.get("datum_offset_m", 0.0)) <= VOXEL_SIZE


def test_five_v005_configs_exist():
    assert [p.name for p in V005_CONFIGS] == [
        "britz_oak_transect_v005_samecloud_config.yaml",
        "britz_oak_transect_v005_samecloud_wad_registered_config.yaml",
        "britz_oak_whole_plot_v005_boundary_taper_config.yaml",
        "britz_oak_whole_plot_v005_last_value_config.yaml",
        "britz_oak_whole_plot_v005_slope_unclamped_config.yaml",
    ]


def test_table_difference_is_reported_per_bin(tmp_path):
    for name, heights, factors in [("three_scan", [0.0, 0.25], [1.0, 2.0]),
                                   ("same_cloud", [0.25, 0.5], [3.0, 4.0])]:
        (tmp_path / name).mkdir()
        for density_type in ["lad", "wad", "pad"]:
            pd.DataFrame({"height_m": heights, "scaling_factor": factors}).to_csv(
                tmp_path / name / f"all_trees_scans_{density_type}_vertical_scaling_factors.csv", index=False)

    report = scaling_table_difference(tmp_path / "same_cloud", tmp_path / "three_scan")

    lad = report[report.density_type == "lad"].set_index("height_m")
    assert list(lad.index) == [0.0, 0.25, 0.5]
    assert lad.loc[0.25, ["baseline_factor", "factor", "difference", "ratio"]].tolist() == [2.0, 3.0, 1.0, 1.5]
    assert pd.isna(lad.loc[0.0, "factor"]) and pd.isna(lad.loc[0.5, "baseline_factor"])
    assert len(report) == 9
