from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.contracts_v2 import RegionShape
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec
from mower_pov.cases.yard_navigation import occupied_disc


@pytest.fixture(scope="module")
def mission():
    spec = load_hero_spec(Path("scenarios/hero-video-v1/U06-precision-mission.json"))
    toy = RegionShape("vision-estimated-toy", "solid", ((1.58, -.12), (2.02, -.12), (2.02, .32), (1.58, .32)))
    return spec, replace(spec, regions=(*spec.regions, toy))


@pytest.fixture(scope="module")
def sweep(mission):
    from mower_pov.cases.structured_sweep import plan_structured_sweep

    spec, observed = mission
    legs, report = plan_structured_sweep(observed)
    return legs, report, primitive_trace(spec.initial_pose, legs, spec.robot)


def test_mapped_sweep_preserves_the_dock_row_and_clears_the_known_obstacles(mission, sweep):
    from mower_pov.cases.structured_sweep import plan_structured_sweep

    spec, observed = mission
    unknown, _ = plan_structured_sweep(spec)
    legs, report, motion = sweep
    first = next(i for i, leg in enumerate(legs) if leg.label == "sweep-row-01")
    assert legs[:first] == unknown[:first]
    assert legs[first].amount > 1.30
    assert report["first_cut_pose"] == pytest.approx((-2.614, -.78, 0.))
    clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(observed),
                                  spec.robot, spec.clearance_m, motion.cut_enabled)
    assert clearance.safe, clearance


def test_compartment_passes_alternate_and_advance_on_neighboring_lanes(mission, sweep):
    spec, _ = mission
    _, report, motion = sweep
    rows = [part for part in motion.segments if part.label.startswith("sweep-row-")]
    indexes = np.searchsorted(motion.time_s, [part.start_s for part in rows])
    headings = np.cos(motion.yaw[indexes])
    assert np.abs(headings) == pytest.approx(np.ones(len(rows)))
    heights = motion.xy[indexes, 1]
    runs = report["compartment_row_counts"]
    assert sum(runs) == len(rows)
    assert len(runs) >= 3 and max(runs) >= 3
    for y, heading in zip(np.split(heights, np.cumsum(runs)[:-1]),
                          np.split(headings, np.cumsum(runs)[:-1]), strict=True):
        dy = np.diff(y)
        assert np.all(dy >= 0.) or np.all(dy <= 0.)
        assert np.all(np.abs(dy) <= 2 * spec.robot.blade_radius_m + 1e-9)
        assert np.all(heading[1:] * heading[:-1] < 0.)


def test_structured_sweep_records_first_cut_on_the_locked_target(mission, sweep):
    spec, _ = mission
    _, report, motion = sweep
    grid = build_target_grid(resolve_regions(spec), .01)
    measured = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    assert measured.sum() / grid.target_mask.sum() > .58
    assert sum(step["new_cut_area_m2"] for step in report["segment_cut"]) == pytest.approx(
        measured.sum() * grid.resolution_m ** 2)


def test_disc_map_retains_the_east_compartment_within_tight_headland(mission):
    from mower_pov.cases.structured_sweep import plan_structured_sweep

    spec, _ = mission
    shape = occupied_disc("vision-estimated-toy", (1.80, .10), .247)
    observed = replace(spec, regions=(*spec.regions, shape))
    _, report = plan_structured_sweep(observed)
    assert report["unrouted_lanes"] == ()
    assert len(report["work_lanes"]) == report["sweep_rows"]


def test_round_map_connectors_turn_smoothly_and_cut_only_productive_arc(mission):
    from mower_pov.cases.structured_sweep import plan_structured_sweep

    spec, _ = mission
    shape = occupied_disc("vision-estimated-toy", (1.80, .10), .237)
    legs, report = plan_structured_sweep(replace(spec, regions=(*spec.regions, shape)))
    arcs = [leg for leg in legs if leg.label == "sweep-transfer-arc"]
    assert len(arcs) >= 3
    assert 0 < sum(leg.blade_command for leg in arcs) < len(arcs)
    gain = sum(step["new_cut_area_m2"] for step in report["segment_cut"] if step["label"] == "sweep-transfer-arc")
    assert gain > .040
    motion = primitive_trace(spec.initial_pose, legs, spec.robot)
    assert motion.time_s[-1] < 220.
