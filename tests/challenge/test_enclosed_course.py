from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.coverage_v2 import build_target_grid
from mower_pov.cases.hero import run_hero
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


_CASE = Path("scenarios/hero-video-v1/U02-enclosed-trim.json")


def test_enclosed_working_boundary_proves_a_physical_uncut_fringe():
    from mower_pov.cases.reachability import build_reference

    spec = load_hero_spec(_CASE)
    regions = resolve_regions(spec)
    reference = build_reference(spec, regions, [])
    grid = build_target_grid(regions, .01)
    row = np.argmin(abs(grid.y_m))
    assert reference.proven_unreachable_mask[row, 9]
    assert not reference.proven_unreachable_mask[row, 11]


@pytest.fixture(scope="module")
def enclosed():
    return run_hero(load_hero_spec(_CASE))


def test_episode_defers_and_recovers_the_observed_dog_interruption(enclosed):
    stage = enclosed.continuous
    assert stage["pending_dynamic_area_m2"] > .1
    assert stage["dynamic_recovered_area_m2"] == stage["pending_dynamic_area_m2"]
    assert stage["primary_stop_s"] < stage["recovery_done_s"] < stage["trim_start_s"]
    assert stage["prefix_identical"]


def test_episode_keeps_the_outer_band_until_the_completed_final_loop(enclosed):
    stage = enclosed.continuous
    assert stage["reserved_band_cut_before_trim_m2"] == 0.
    assert stage["trim_added_area_m2"] > 1.
    assert all(value > .15 for value in stage["new_trim_area_by_side_m2"].values())
    assert stage["trim_loop_closed"]
    assert enclosed.verdict.clearance.safe
    assert stage["travelling_footprint_stayed_in_lawn"]
    assert enclosed.verdict.passed
