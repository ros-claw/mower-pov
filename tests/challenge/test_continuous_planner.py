from dataclasses import replace

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.continuous_planner import ContinuousPlanner
from mower_pov.cases.contracts_v2 import BASE_ROBOT, STATIC_CLEARANCE_M, HeroSpec, RegionShape
from mower_pov.cases.coverage_v2 import swept_target_mask
from mower_pov.cases.hero_motion import RouteBuilder, primitive_trace


def _box(name, kind, x0, y0, x1, y1):
    return RegionShape(name, kind, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


@pytest.fixture
def spec():
    return HeroSpec(
        2, "fixture", 1, "closed_loop", BASE_ROBOT,
        (_box("grass", "grass", -.8, -.55, .8, .55),
         _box("fixed-target", "target", -.8, -.55, .8, .55),
         _box("drive", "drivable", -1.5, -1.2, 1.5, 1.2)),
        (0., 0., 0.), (-.83, -.42, 0.), "geometric", "fixture", 100,
        .98, None, STATIC_CLEARANCE_M,
    )


def _actual_cut(planner, motion):
    return swept_target_mask(motion, planner.grid, planner.spec.robot.blade_radius_m)


def _assert_clear(planner, motion):
    result = minimum_clearance(motion.xy, motion.yaw, motion.time_s, planner.regions,
                               planner.spec.robot, planner.spec.clearance_m, motion.cut_enabled)
    assert result.safe, result


@pytest.mark.parametrize("transform", [(0., 0., 0.), (1., -.5, .37)])
def test_primary_keeps_opening_and_recovery_completes_nominal_lawn(spec, transform):
    planner = ContinuousPlanner(replace(spec, transform=transform))
    route = RouteBuilder(spec.initial_pose)
    route.go(.83, -.42, .3, True, "show-first-pass")
    route.go(.83, -.105, .2, False, "turn")
    route.go(-.83, -.105, .3, True, "show-adjacent-pass")
    opening = tuple(route.segments)

    primary = planner.plan_primary(opening)
    assert primary.segments[:len(opening)] == opening
    start = planner.regions.initial_pose
    nominal = primitive_trace(start, primary.segments, spec.robot)
    _assert_clear(planner, nominal)
    before = _actual_cut(planner, nominal)
    assert 0.70 < np.count_nonzero(before) / np.count_nonzero(planner.grid.target_mask) < .98

    stop = (*nominal.xy[-1], nominal.yaw[-1])
    recovery = planner.plan_recovery(stop, before, elapsed_s=nominal.time_s[-1])
    assert recovery.segments
    assert all(value > 0 for value in recovery.predicted_new_cells)
    recovered = primitive_trace(stop, recovery.segments, spec.robot)
    _assert_clear(planner, recovered)
    after = before | _actual_cut(planner, recovered)
    assert np.count_nonzero(after) / np.count_nonzero(planner.grid.target_mask) > .98
    assert not planner.plan_recovery(stop, after).segments


def test_primary_takes_a_mostly_uncut_pass_even_if_it_finishes_the_lawn(spec):
    planner = ContinuousPlanner(spec)
    opening = RouteBuilder(spec.initial_pose)
    for stop, row in ((.83, -.42), (-.83, -.16), (.83, .085), (-.83, .175)):
        opening.go(opening.x, row, .2, False, "opening-turn")
        opening.go(stop, row, .3, True, "opening-cut")

    primary = planner.plan_primary(opening.segments)
    motion = primitive_trace(spec.initial_pose, primary.segments, spec.robot)

    assert primary.lane_ids
    assert np.all(_actual_cut(planner, motion)[planner.grid.target_mask])


def test_recovery_uses_a_short_perpendicular_strip_from_actual_residual(spec):
    planner = ContinuousPlanner(spec)
    grid = planner.grid
    removed = (grid.x_m >= .29) & (grid.x_m <= .36)
    actual = grid.target_mask.copy()
    actual[:, removed] = False
    initial = actual.copy()
    stop = (.33, -.60, np.pi / 2)

    recovery = planner.plan_recovery(stop, actual)

    assert recovery.lane_ids
    assert recovery.nominal_duration_s < 10
    np.testing.assert_array_equal(actual, initial)
    motion = primitive_trace(stop, recovery.segments, spec.robot)
    assert np.ptp(motion.xy[:, 0]) < .12
    assert np.all((actual | _actual_cut(planner, motion))[grid.target_mask])
    _assert_clear(planner, motion)


def test_recovery_reports_unreachable_and_unknown_on_fixed_target(spec):
    solid = _box("wall", "solid", -.1, -.35, .1, .35)
    planner = ContinuousPlanner(replace(spec, regions=(*spec.regions, solid)))
    actual = np.zeros_like(planner.grid.target_mask)
    areas = planner.uncovered_areas(actual)

    assert areas["proven_unreachable_area_m2"] > .10
    assert areas["unknown_area_m2"] > 1.
    assert sum(areas.values()) == pytest.approx(np.count_nonzero(planner.grid.target_mask) * .01 ** 2)
    assert not planner.plan_recovery(spec.initial_pose, actual, elapsed_s=spec.duration_s).segments


def test_only_interior_cutter_keepout_cells_are_proven_unreachable(spec):
    inside_only = _box("keepout", "cutter_forbidden", -.005, -.005, .015, .015)
    planner = ContinuousPlanner(replace(spec, regions=(*spec.regions, inside_only)))
    actual = np.zeros_like(planner.grid.target_mask)
    areas = planner.uncovered_areas(actual)

    assert areas["proven_unreachable_area_m2"] == pytest.approx(.01 ** 2)
