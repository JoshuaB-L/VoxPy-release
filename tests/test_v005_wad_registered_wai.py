"""
Re-weighting of a wood field in ``manuscript/analysis/v005_wad_registered_wai.py``.

One tree (base z 0, height 2 m) with one wood voxel per layer. The applied
table rises from 1 to 2 between z 0.5 and 0.75 m and is flat at 2 above.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).parent.parent / "manuscript" / "analysis" / "v005_wad_registered_wai.py"
spec = importlib.util.spec_from_file_location("v005_wad_registered_wai", SCRIPT)
wad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wad)

APPLIED = (np.array([0.5, 0.75, 1.0]), np.array([1.0, 2.0, 2.0]))
GLOBAL = 0.001
BOUNDS = {"lower": 0.0, "upper": 10000.0}


def wood_field(voxels: list) -> pd.DataFrame:
    """Voxels as (z, mean point z the run applied the table at); 100 points each."""
    rows = []
    for z, point_z in voxels:
        factor = float(np.interp(point_z, *APPLIED))
        rows.append({"x": 0.125, "y": 0.125, "z": z, "density_type": "WAD", "voxel_points": 100,
                     "scaling_factor": GLOBAL, "density_value": 100 / 0.25 ** 3 * 0.25 * GLOBAL * factor,
                     "tree_id": 1, "tree_height": 2.0, "crown_base_height_abs": 1.0,
                     "crown_base_height_rel": 1.0})
    return pd.DataFrame(rows)


def test_height_is_recovered_only_where_the_applied_table_slopes_across_the_voxel():
    field = wood_field([(0.625, 0.70), (0.875, 0.80), (1.125, 1.10)])

    height, recovered = wad.recover_heights(field["z"], wad.applied_factors(field), *APPLIED)

    assert recovered.tolist() == [True, False, False]   # sloped; flat; above the table
    assert height.tolist() == pytest.approx([0.70, 0.875, 1.125])


def test_wai_follows_the_new_table_and_global_factor_at_the_recovered_height():
    field = wood_field([(0.625, 0.70)])
    new_table = (np.array([0.5, 0.75]), np.array([3.0, 5.0]))   # 4.6 at z 0.70

    result = wad.recompute(field, {1}, APPLIED, new_table, GLOBAL, 2 * GLOBAL, BOUNDS)

    as_run = 100 / 0.25 ** 3 * 0.25 * GLOBAL * 1.8 * 0.25 ** 3 / 0.25 ** 2
    assert result["as_run"]["whole_plot"] == pytest.approx(as_run)
    assert result["registered_table_height_voxel_centre"]["whole_plot"] == pytest.approx(as_run * 2 * 4.6 / 1.8)
    assert result["whole_plot_change_pct"]["bracket"] == pytest.approx([100 * (2 * 4.6 / 1.8 - 1)] * 2)
