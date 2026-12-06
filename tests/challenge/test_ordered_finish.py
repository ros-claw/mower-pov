from dataclasses import replace
from pathlib import Path

import numpy as np

from mower_pov.cases.adaptive_perimeter import plan_adaptive_perimeter
from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.efficient_product import _return_to_dock
from mower_pov.cases.enclosed_course import _pose
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.product_dock import dock_measurement
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec
from mower_pov.cases.yard_navigation import occupied_disc


def _fixture():
    base = load_hero_spec(Path("scenarios/hero-video-v1/U07-yard-autonomy.json"))
    robot = replace(base.robot, blade_radius_m=.195)
    spec = replace(base, robot=robot, regions=(*base.regions,
                   occupied_disc("vision-estimated-toy", (1.789, .098), .237)))
    return spec, build_target_grid(resolve_regions(base), .01)


def test_ordered_finish_uses_a_short_closed_lap_and_dock_from_the_south():
    from mower_pov.cases.ordered_finish import plan_ordered_finish

    spec, grid = _fixture()
    pose = (-1.82, -.70, 0.)
    repair, planter, inner, outer, docking = plan_ordered_finish(spec, pose, grid, grid.target_mask)
    assert not (repair or planter or inner)
    lap = primitive_trace(pose, outer, spec.robot)
    first, last = np.flatnonzero(lap.cut_enabled)[[0, -1]]
    assert np.allclose(lap.xy[first], lap.xy[last], atol=.002)
    assert abs(lap.yaw[last] - lap.yaw[first]) > 6.26
    assert lap.xy[first, 1] < -.9
    motion = primitive_trace(pose, (*outer, *docking), spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(spec),
                             spec.robot, spec.clearance_m, motion.cut_enabled).safe
    assert dock_measurement(spec, motion)["contact"]

    previous = sum(plan_adaptive_perimeter(spec, pose, grid, grid.target_mask), ())
    north = _pose(primitive_trace(pose, previous, spec.robot))
    old = primitive_trace(pose, (*previous, *_return_to_dock(spec, north)), spec.robot)
    assert motion.time_s[-1] <= old.time_s[-1] - 15.


def test_ordered_finish_repairs_one_productive_local_strip():
    from mower_pov.cases.ordered_finish import plan_ordered_finish

    spec, grid = _fixture()
    x, y = grid.x_m, grid.y_m[:, None]
    deficit = grid.target_mask & (x > -2.10) & (x < -1.08) & (y > .56) & (y < .69)
    pose = (-2.22, .63, 0.)
    repair, _, inner, _, _ = plan_ordered_finish(spec, pose, grid, grid.target_mask & ~deficit)
    work = primitive_trace(pose, repair, spec.robot)
    cut = swept_target_mask(work, grid, spec.robot.blade_radius_m)
    assert (cut & deficit).sum() >= .9 * deficit.sum()
    assert len([part for part in repair if part.blade_command and part.kind == "line"]) == 1
    assert not inner


def test_planter_turns_reach_the_measured_corner_pockets_in_one_continuous_pass():
    from mower_pov.cases.ordered_finish import plan_ordered_finish

    spec, grid = _fixture()
    x, y = grid.x_m, grid.y_m[:, None]
    deficit = np.zeros_like(grid.target_mask)
    for a, side_x in ((-.98, -1), (-.58, 1)):
        for b, side_y in ((-.10, -1), (.16, 1)):
            dx, dy = side_x * (x - a), side_y * (y - b)
            deficit |= ((dx > .025) & (dy > .025) & (np.hypot(dx, dy) > .056)
                        & (np.hypot(dx, dy) < .135))
    deficit &= grid.target_mask
    pose = (-1.42, .40, 0.)
    repair, planter, _, _, _ = plan_ordered_finish(spec, pose, grid, grid.target_mask & ~deficit)
    finish = _pose(primitive_trace(pose, repair, spec.robot))
    motion = primitive_trace(finish, planter, spec.robot)
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    assert (cut & deficit).sum() >= .90 * deficit.sum()
    assert sum(part.kind == "arc" and part.blade_command for part in planter) == 4
    assert not any(part.kind == "pivot" and part.blade_command for part in planter)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(spec),
                             spec.robot, spec.clearance_m, motion.cut_enabled).safe


def test_close_row_endpoint_gets_a_short_blade_off_exit_before_turning():
    from mower_pov.cases.ordered_finish import plan_ordered_finish

    spec, grid = _fixture()
    pose = (1.265, .378, 0.)
    escape, _, _, outer, docking = plan_ordered_finish(spec, pose, grid, grid.target_mask)
    assert len(escape) == 1 and escape[0].kind == "reverse"
    assert not escape[0].blade_command and escape[0].amount <= .08
    motion = primitive_trace(pose, (*escape, *outer, *docking), spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(spec),
                             spec.robot, spec.clearance_m, motion.cut_enabled).safe
