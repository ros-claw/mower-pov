from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.coverage_v2 import build_target_grid
from mower_pov.cases.enclosed_course import boundary_distances
from mower_pov.cases.hero import run_hero
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


_CASE = Path("scenarios/hero-video-v1/U03-irregular-trim.json")


def test_inset_is_measured_along_all_irregular_edges():
    spec = load_hero_spec(_CASE)
    regions = resolve_regions(spec)
    grid = build_target_grid(regions,.01)
    distances = boundary_distances(grid,regions)
    assert distances.shape == (8,*grid.target_mask.shape)
    assert np.all(distances[:,grid.target_mask] >= -1e-9)
    assert np.any(distances.min(axis=0) < 0.)
    row = np.argmin(abs(grid.y_m - .9))
    col = np.argmin(abs(grid.x_m - 2.3))
    assert .23 < distances[:,row,col].min() < .27


@pytest.fixture(scope="module")
def run():
    return run_hero(load_hero_spec(_CASE))


def test_two_observed_interruptions_deliver_real_recovery(run):
    events = run.continuous["recovery_by_actor"]
    assert set(events) == {"dog", "hedgehog"}
    assert all(event["skipped_area_m2"] > .10 and event["skipped_area_m2"] == event["recovered_area_m2"]
               for event in events.values())
    assert events["hedgehog"]["brake_s"] > events["dog"]["brake_s"]
    assert run.continuous["prefix_identical"]


def test_increased_raw_coverage_keeps_polygon_and_reserved_trim_ring(run):
    assert run.verdict.passed
    assert run.verdict.metrics.target_fraction_cut >= .78
    result = run.continuous
    assert result["reserved_band_cut_before_trim_m2"] == 0.
    assert result["minimum_boundary_clearance_m"] >= .035
    assert result["trim_loop_closed"]
    assert len(result["new_trim_area_by_side_m2"]) == 8
    assert all(area > .015 for area in result["new_trim_area_by_side_m2"].values())
    assert result["travelling_footprint_stayed_in_lawn"]
