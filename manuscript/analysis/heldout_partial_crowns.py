#!/usr/bin/env python3
"""Withheld-tree evaluation, additions of 22 Dec: share of each crown inside the reference volume, agreement for whole and
cut crowns, calibration on whole crowns only, and the K sweep continued to K = 76.
Uses the functions of manuscript/analysis/heldout_tree_transfer.py unchanged; reads the run outputs, writes only to OUT.
usage: heldout_partial_crowns.py ANALYSIS_DIR RUN_OUTPUT_DIR OUT [part]     part: trees | k61_70 | k71_76 | check
"""
import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
import heldout_tree_transfer as H
H.OUTPUT = Path(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); part = sys.argv[4]
data, run = H.load_inputs("lad"); H.use_whole_tree_frame(data, H.primary_run_tree_frame("lad"))
if part == "trees":
    wp = pd.read_csv(H.OUTPUT / H.PRIMARY_RUN / "all_trees_combined_lad.csv", usecols=["tree_id", "voxel_points", "density_value"])
    whole = wp.groupby("tree_id").voxel_points.sum().loc[data.tree_ids].to_numpy(float)
    area = (wp.density_value * H.VOXEL ** 3).groupby(wp.tree_id).sum().loc[data.tree_ids].to_numpy(float)
    inside = np.bincount(data.row_tree, data.row_raw * H.VOXEL ** 3 / H.VOXEL, data.n_trees)
    ref = data.ref_area.sum(axis=1); share = inside / whole
    loo, _, failed = H.held_out_predictions(data, H.leave_one_out_folds(data.n_trees), "lad")
    t = pd.DataFrame({"tree_id": data.tree_ids, "tree_height_m": data.tree_height, "crown_share_inside": share,
                      "reference_surface_m2": ref, "loo_surface_m2": loo.sum(axis=1), "whole_crown_leaf_area_m2": area})
    t["loo_error_pct"] = 100 * (t.loo_surface_m2 / t.reference_surface_m2 - 1)
    # calibration on whole crowns only: each whole-crown tree predicted from the other whole-crown trees; cut crowns from all of them
    W = np.flatnonzero(share >= 0.9); own = np.full(data.n_trees, np.nan)
    for tree in range(data.n_trees):
        fit = H.fit_fold(data, np.setdiff1d(W, [tree]), "lad")
        if fit is not None: own[tree] = H.predict(data, fit, np.array([tree]), "lad")[tree].sum()
    t["whole_only_surface_m2"] = own
    t.to_csv(out / "heldout_crown_share_lad.csv", index=False, float_format="%.6g"); print("trees", len(t), "failed", failed)
elif part == "check":
    print(H.k_sweep(data, "lad", (20, 60), H.N_DRAWS, H.SEED).to_csv(index=False, float_format="%.6g"))
else:
    ks = {"k61_70": (65, 70), "k71_76": (74, 76)}[part]
    H.k_sweep(data, "lad", ks, H.N_DRAWS, H.SEED).to_csv(out / f"k_{part}.csv", index=False, float_format="%.6g"); print(part, "done")
