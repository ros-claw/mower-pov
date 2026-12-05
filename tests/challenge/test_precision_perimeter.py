from pathlib import Path

import numpy as np

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.irregular_routes import boundary_edge_distances
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


def _setup():
    spec = load_hero_spec(Path("scenarios/hero-video-v1/U05-efficient-mission.json"))
    lawn = resolve_regions(lawn_spec(spec))
    return spec, lawn, build_target_grid(lawn, .01), (-1.345, .324, 0.)


def test_planter_trims_four_mapped_faces_with_a_short_certified_route():
    from mower_pov.cases.precision_perimeter import plan_precision_work

    spec, lawn, grid, pose = _setup()
    work = plan_precision_work(spec, pose, grid, np.zeros_like(grid.target_mask))
    planter, _, _ = work
    cut_faces = [leg for leg in planter if leg.kind == "line" and leg.blade_command]
    assert {leg.label for leg in cut_faces} == {
        "precision-planter-south-cut", "precision-planter-east-cut",
        "precision-planter-north-cut", "precision-planter-west-cut",
    }
    motion = primitive_trace(pose, planter, spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, lawn, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    x, y = grid.x_m, grid.y_m[:, None]
    # Hand-picked strips beside the four planter faces, inside the blade reach.
    strips = (
        (x > -.95) & (x < -.61) & (y > -.27) & (y < -.24),
        (x > -.44) & (x < -.41) & (y > -.07) & (y < .13),
        (x > -.95) & (x < -.61) & (y > .30) & (y < .33),
        (x > -1.15) & (x < -1.12) & (y > -.07) & (y < .13),
    )
    assert all(np.all(cut[strip]) for strip in strips)
    assert not np.any(cut[:, grid.x_m > .4])
    assert sum(leg.amount for leg in cut_faces) < 3.55


def test_no_inner_circuit_for_an_already_cut_infield_and_outer_reaches_north_and_south():
    from mower_pov.cases.precision_perimeter import plan_precision_work

    spec, lawn, grid, pose = _setup()
    distances = boundary_edge_distances(lawn, grid).min(axis=0)
    covered = grid.target_mask & (distances > .24)
    planter, inner, outer = plan_precision_work(spec, pose, grid, covered)
    assert not planter
    assert not inner
    motion = primitive_trace(pose, outer, spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, lawn, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe
    reached_south_gap = motion.xy[motion.cut_enabled, 1].min() + 1.30 - spec.robot.blade_radius_m
    reached_north_gap = 1.35 - motion.xy[motion.cut_enabled, 1].max() - spec.robot.blade_radius_m
    assert .105 <= reached_south_gap < .110
    assert .105 <= reached_north_gap < .110
    assert np.cos(motion.yaw[-1]) < -.9999


def test_south_repair_uses_a_tangent_and_exits_the_turning_keepout():
    from mower_pov.cases.precision_perimeter import plan_precision_work

    spec, lawn, grid, _ = _setup()
    x, y = grid.x_m, grid.y_m[:, None]
    deficit = grid.target_mask & (x > .55) & (x < 1.42) & (y > -.89) & (y < -.83)
    pose = (.22, -.89, 0.)
    planter, inner, _ = plan_precision_work(spec, pose, grid, grid.target_mask & ~deficit)
    assert not planter
    assert sum(leg.blade_command and leg.kind == "line" for leg in inner) == 1
    motion = primitive_trace(pose, inner, spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, lawn, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    assert np.count_nonzero(cut & deficit) >= .95 * np.count_nonzero(deficit)
    assert np.ptp(motion.xy[motion.cut_enabled, 1]) < .001


def test_infield_recovery_cuts_a_missing_row_without_following_any_solid():
    from mower_pov.cases.precision_perimeter import plan_infield_repair

    spec, lawn, grid, _ = _setup()
    x, y = grid.x_m, grid.y_m[:, None]
    deficit = grid.target_mask & (x > -2.15) & (x < -1.60) & (y > .17) & (y < .42)
    pose = (-2.30, .30, 0.)
    work = plan_infield_repair(spec, pose, grid, grid.target_mask & ~deficit)
    assert sum(leg.blade_command and leg.kind == "line" for leg in work) == 1
    motion = primitive_trace(pose, work, spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, lawn, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    assert np.count_nonzero(cut & deficit) >= .95 * np.count_nonzero(deficit)
    assert np.ptp(motion.xy[motion.cut_enabled, 1]) < .001
