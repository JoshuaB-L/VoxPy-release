"""
Fold discipline of the held-out analyses in ``manuscript/analysis``.

A synthetic stand of eight trees, one voxel column each except trees 1 and 2,
which share a column. The reference field covers seven of the columns, so one
tree has no reference voxel.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).parent.parent / "manuscript" / "analysis"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ANALYSIS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trees = load("heldout_tree_transfer")
traps = load("heldout_trap_scalar")

N_LAYERS = 8


def stand(points_scale=None, n_trees=8):
    """VoxPy field and reference field of the synthetic stand; ``points_scale`` maps tree id -> factor."""
    rng = np.random.default_rng(7)
    rows, ref_centres, ref_density = [], [], []
    for tree in range(1, n_trees + 1):
        column = 2 if tree == 1 else tree          # trees 1 and 2 share column 2
        height = 1.0 + 0.25 * (tree % 5)
        for layer in range(N_LAYERS):
            z = 0.125 + 0.25 * layer
            if z > height:
                continue
            for dx in range(4):                    # four voxels per layer, so a layer profile exists
                points = int(rng.integers(40, 400))
                rows.append({"x": 0.125 + column, "y": 0.125 + 0.25 * dx, "z": z, "voxel_points": points,
                             "density_value": points * 1e-3, "tree_id": tree, "tree_height": height,
                             "crown_base_height_abs": 0.5, "crown_base_height_rel": 0.5})
    field = pd.DataFrame(rows)
    if points_scale:
        for tree, scale in points_scale.items():
            field.loc[field["tree_id"] == tree, "voxel_points"] *= scale
    for column in range(2, n_trees):               # the last tree's column has no reference voxel
        for layer in range(N_LAYERS):
            for dx in range(4):
                ref_centres.append([0.125 + column, 0.125 + 0.25 * dx, 0.125 + 0.25 * layer])
                ref_density.append(float(rng.uniform(0.2, 2.0)))
    ref_density[3], ref_density[5] = -0.4, np.nan  # an ill-posed and a non-finite reference voxel
    return field, np.array(ref_centres), np.array(ref_density)


def data(**kwargs):
    return trees.build_tree_data(*stand(**kwargs))


def same_fit(a, b):
    return (np.array_equal(a.heights, b.heights) and np.array_equal(a.factors, b.factors)
            and a.global_scalar == b.global_scalar)


def test_tree_without_a_reference_voxel_is_excluded_and_counted():
    stand_data = data()

    assert stand_data.tree_ids.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert stand_data.excluded["outside_reference_domain"] == [8]
    assert sum(len(ids) for ids in stand_data.excluded.values()) == 1


def test_shared_reference_voxel_is_split_by_point_count():
    stand_data = data()
    field, _, ref_density = stand()

    shared = np.isin(stand_data.row_tree, [0, 1])      # trees 1 and 2, one column
    per_voxel = np.bincount(stand_data.row_voxel[shared], stand_data.row_share[shared])
    assert per_voxel[per_voxel > 0] == pytest.approx(1.0)
    # the two trees hold all the retained reference of their column between them
    column_ref = np.nansum(np.where(ref_density[:N_LAYERS * 4] > 0, ref_density[:N_LAYERS * 4], 0.0))
    occupied_layers = int(field[field["tree_id"].isin([1, 2])]["z"].nunique())
    assert stand_data.ref_area[[0, 1]].sum() <= column_ref * trees.VOXEL ** 3 + 1e-12
    assert (stand_data.ref_area[[0, 1]].sum(axis=0) > 0).sum() == occupied_layers


@pytest.mark.parametrize("scheme", ["leave_one_out", "neighbours", "k_draws", "height"])
def test_no_fold_calibrates_on_a_tree_it_holds_out(scheme):
    stand_data = data()
    if scheme == "leave_one_out":
        folds = trees.leave_one_out_folds(stand_data.n_trees)
    elif scheme == "neighbours":
        folds = [fold[:2] for fold in trees.neighbour_folds(stand_data)]
    elif scheme == "k_draws":
        folds = trees.k_draw_folds(stand_data.n_trees, 3, 50, seed=1)
    else:
        folds = [trees.height_folds(stand_data.tree_height)]

    for calibration, held_out in folds:
        assert len(np.intersect1d(calibration, held_out)) == 0
        assert len(calibration) + len(held_out) == stand_data.n_trees


def test_neighbour_fold_holds_out_the_tree_sharing_a_column():
    folds = trees.neighbour_folds(data())

    assert folds[0][1].tolist() == [0, 1] and folds[0][2] == 0      # tree 1 with tree 2
    assert folds[1][1].tolist() == [0, 1] and folds[1][2] == 1
    assert folds[2][1].tolist() == [2]                              # tree 3 stands alone


@pytest.mark.parametrize("held_out_tree_id", [3, 5, 7])
def test_fit_does_not_change_when_the_held_out_tree_changes(held_out_tree_id):
    """Its points and its reference share can be anything: the fold's S(h) and scalar stay put."""
    original, changed = data(), data(points_scale={held_out_tree_id: 50})
    held_out = int(np.flatnonzero(original.tree_ids == held_out_tree_id)[0])
    calibration = np.delete(np.arange(original.n_trees), held_out)
    changed.row_share[changed.row_tree == held_out] = 0.123
    changed.row_as_run[changed.row_tree == held_out] = 9.9

    assert same_fit(trees.fit_fold(original, calibration), trees.fit_fold(changed, calibration))
    # and the fit is not blind: it does move when a calibration tree changes
    moved = data(points_scale={int(original.tree_ids[calibration[0]]): 50})
    assert not same_fit(trees.fit_fold(original, calibration), trees.fit_fold(moved, calibration))


def test_held_out_prediction_scales_with_the_held_out_trees_own_points():
    original, changed = data(), data(points_scale={5: 2})
    held_out = int(np.flatnonzero(original.tree_ids == 5)[0])
    calibration = np.delete(np.arange(original.n_trees), held_out)

    before = trees.predict(original, trees.fit_fold(original, calibration), [held_out])[held_out].sum()
    after = trees.predict(changed, trees.fit_fold(changed, calibration), [held_out])[held_out].sum()

    assert before > 0
    assert after == pytest.approx(2 * before)


def test_global_scalar_matches_the_calibration_trees_to_their_reference():
    stand_data = data()
    calibration = np.array([0, 1, 2, 3])

    fit = trees.fit_fold(stand_data, calibration)
    surface = trees.predict(stand_data, fit, calibration).sum()

    assert surface == pytest.approx(stand_data.ref_area[calibration].sum())


@pytest.mark.parametrize("k", [0, 8, 100])
def test_k_outside_the_available_trees_is_refused(k):
    with pytest.raises(ValueError, match="7 trees are available"):
        trees.k_draw_folds(7, k, 10, seed=1)


def test_same_seed_reproduces_every_number_and_another_seed_does_not():
    arguments = {"k_values": (2, 3, 4), "n_draws": 20}

    first = trees.analyse(data(), "lad", seed=11, **arguments)
    again = trees.analyse(data(), "lad", seed=11, **arguments)
    other = trees.analyse(data(), "lad", seed=12, **arguments)

    assert first[0] == again[0]
    pd.testing.assert_frame_equal(first[1], again[1])
    pd.testing.assert_frame_equal(first[2], again[2])
    assert not first[2]["heldout_bias_median"].equals(other[2]["heldout_bias_median"])


def test_k_values_at_or_above_the_tree_count_are_reported_not_run():
    summary, _, curve = trees.analyse(data(), "lad", k_values=(2, 7, 9), n_draws=5, seed=1)

    assert curve["k"].tolist() == [2]
    assert summary["k_sweep"]["k_values_refused_as_not_below_tree_count"] == [7, 9]


def test_negative_reference_voxels_enter_only_under_the_kept_treatment():
    field, centres, density = stand()

    dropped = trees.build_tree_data(field, centres, density, "dropped")
    kept = trees.build_tree_data(field, centres, density, "kept")

    assert dropped.reference["negative_voxels"] == 1 and dropped.reference["non_finite_voxels"] == 1
    assert kept.reference["retained_voxels"] == dropped.reference["retained_voxels"] + 1
    assert kept.ref_area.sum() < dropped.ref_area.sum()


# ── litter traps ───────────────────────────────────────────────────────────

TRAP_LAI = np.array([1.6, 2.4, 2.0, 2.9, 1.8, 2.2, 2.5, 2.1, 2.3, 1.9, 2.6, 2.0, 2.17])


def test_trap_fold_does_not_change_when_its_held_out_trap_changes():
    changed = TRAP_LAI.copy()
    changed[4] = 99.0

    assert traps.fold_reference_lai(changed, 4) == traps.fold_reference_lai(TRAP_LAI, 4)
    assert traps.fold_reference_lai(changed, 5) != traps.fold_reference_lai(TRAP_LAI, 5)


def test_trap_fold_lai_is_the_run_lai_times_the_refitted_reference_ratio():
    folds = traps.leave_one_trap_out(list(range(1, 14)), TRAP_LAI, {"subplot_lai": 2.2, "whole_plot_lai": 2.42})

    assert len(folds) == 13
    expected = np.delete(TRAP_LAI, 3).mean() / TRAP_LAI.mean()
    assert folds.loc[3, "scalar_ratio"] == pytest.approx(expected)
    assert folds.loc[3, "subplot_lai"] == pytest.approx(2.2 * expected)
    assert folds.loc[3, "whole_plot_lai"] == pytest.approx(2.42 * expected)


def test_trap_lai_from_dry_mass():
    # 40 g at 136 cm2/g is 0.544 m2 of leaf over a 0.25 m2 trap
    assert traps.trap_lai([40.0]) == pytest.approx([2.176])


def test_trap_script_refuses_to_run_without_per_trap_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(traps, "TRAP_FILE", traps.REPO / "manuscript" / "analysis" / "no_such_trap_file.csv")
    monkeypatch.setattr(traps, "COMPUTED", tmp_path)

    with pytest.raises(SystemExit) as stop:
        traps.main()

    assert stop.value.code == 2
    assert "leaf_dry_mass_g" in capsys.readouterr().err
    assert '"status": "not run"' in (tmp_path / "heldout_trap_scalar.json").read_text()


def test_trap_file_that_does_not_reproduce_the_published_lai_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "litter_trap_leaf_mass.csv"
    pd.DataFrame({"trap_id": range(1, 14), "leaf_dry_mass_g": [20.0] * 13}).to_csv(path, index=False)
    monkeypatch.setattr(traps, "TRAP_FILE", path)
    monkeypatch.setattr(traps, "REPO", tmp_path)
    monkeypatch.setattr(traps, "COMPUTED", tmp_path)

    with pytest.raises(SystemExit, match="not the published 2.19"):
        traps.main()
