from dataclasses import replace
from pathlib import Path

import numpy as np

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.contracts_v2 import RegionShape
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.enclosed_course import _pose
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.irregular_routes import boundary_edge_distances
from mower_pov.cases.precision_perimeter import plan_precision_work
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


def _mapped_fixture(resolution=.01):
    spec = load_hero_spec(Path("scenarios/hero-video-v1/U06-precision-mission.json"))
    mapped = RegionShape("vision-estimated-toy", "solid",
                         ((1.48, -.22), (2.12, -.22), (2.12, .42), (1.48, .42)))
    lawn = resolve_regions(lawn_spec(spec))
    known = replace(spec, regions=(*spec.regions, mapped))
    return known, resolve_regions(lawn_spec(known)), build_target_grid(lawn, resolution)


def test_a_persistent_toy_allows_a_closed_clear_outer_lap_and_improved_edge_band():
    from mower_pov.cases.adaptive_perimeter import plan_adaptive_perimeter

    spec, regions, grid = _mapped_fixture()
    edge = boundary_edge_distances(regions, grid).min(axis=0) < .25
    pose = (-1.345, .324, 0.)
    covered = grid.target_mask & ~edge
    baseline = plan_precision_work(spec, pose, grid, covered)
    planter, inner, outer = plan_adaptive_perimeter(spec, pose, grid, covered)
    assert not planter
    motion = primitive_trace(pose, (*inner, *outer), spec.robot)
    certificate = minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions, spec.robot,
                                    spec.clearance_m, motion.cut_enabled)
    assert certificate.safe and certificate.lower_bound_m >= .035 - 1e-10
    outside = primitive_trace(_pose(primitive_trace(pose, inner, spec.robot)), outer, spec.robot)
    onset, end = np.flatnonzero(outside.cut_enabled)[[0, -1]]
    assert np.allclose(outside.xy[onset], outside.xy[end], atol=.002)
    assert np.isclose(outside.yaw[end] - outside.yaw[onset], 2 * np.pi, atol=.02)
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    old = swept_target_mask(primitive_trace(pose, sum(baseline, ()), spec.robot), grid,
                           spec.robot.blade_radius_m)
    assert np.count_nonzero(cut & edge) > np.count_nonzero(old & edge) + 350
    assert .105 <= motion.xy[motion.cut_enabled, 1].min() + 1.30 - spec.robot.blade_radius_m < .108
    assert .105 <= 1.35 - motion.xy[motion.cut_enabled, 1].max() - spec.robot.blade_radius_m < .108


def test_eastern_residual_uses_a_short_lawn_aligned_strip_with_safe_staging():
    from mower_pov.cases.adaptive_perimeter import plan_adaptive_perimeter

    spec, regions, grid = _mapped_fixture()
    x, y = grid.x_m, grid.y_m[:, None]
    deficit = grid.target_mask & (x > 2.25) & (x < 2.43) & (y > -.52) & (y < .48)
    pose = (2.10, -.75, 0.)
    _, inner, _ = plan_adaptive_perimeter(spec, pose, grid, grid.target_mask & ~deficit)
    motion = primitive_trace(pose, inner, spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    assert np.count_nonzero(cut & deficit) >= .70 * np.count_nonzero(deficit)
    assert np.ptp(motion.xy[motion.cut_enabled, 0]) < .01
    assert sum(leg.blade_command and leg.kind == "line" for leg in inner) == 1


def test_lap_with_a_disc_estimate_leaves_a_certified_westbound_dock_approach():
    from mower_pov.cases.adaptive_perimeter import plan_adaptive_perimeter
    from mower_pov.cases.efficient_product import _return_to_dock
    from mower_pov.cases.yard_navigation import occupied_disc

    spec = load_hero_spec(Path("scenarios/hero-video-v1/U06-precision-mission.json"))
    grid = build_target_grid(resolve_regions(spec), .01)
    known = replace(spec, regions=(*spec.regions, occupied_disc("vision-estimated-toy", (1.80, .10), .237)))
    pose = (-1.345, .324, 0.)
    covered = grid.target_mask & (grid.y_m[:, None] > -.7) & (grid.y_m[:, None] < .65)
    phases = plan_adaptive_perimeter(known, pose, grid, covered)
    finish = _pose(primitive_trace(pose, sum(phases, ()), spec.robot))
    dock = _return_to_dock(known, finish)
    motion = primitive_trace(finish, dock, spec.robot)
    assert np.allclose(motion.xy[-1], spec.initial_pose[:2], atol=.002)
    assert np.cos(motion.yaw[-1]) < -.9999
    assert not np.any(motion.cut_enabled)


def test_crossyard_repair_cuts_the_missing_horizontal_strip_under_a_persistent_disc():
    from mower_pov.cases.adaptive_perimeter import plan_crossyard_repair
    from mower_pov.cases.yard_navigation import occupied_disc

    spec = load_hero_spec(Path("scenarios/hero-video-v1/U06-precision-mission.json"))
    grid = build_target_grid(resolve_regions(spec), .01)
    known = replace(spec, regions=(*spec.regions, occupied_disc("vision-estimated-toy", (1.789, .098), .237)))
    regions = resolve_regions(lawn_spec(known))
    x, y = grid.x_m, grid.y_m[:, None]
    deficit = grid.target_mask & (x > 1.32) & (x < 2.16) & (y > -.46) & (y < -.265)
    pose = (2.305, -.505, -np.pi / 2)
    legs = plan_crossyard_repair(known, pose, grid, grid.target_mask & ~deficit)
    assert sum(leg.blade_command and leg.kind == "line" for leg in legs) == 1
    motion = primitive_trace(pose, legs, spec.robot)
    assert minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    assert np.count_nonzero(cut & deficit) >= .90 * np.count_nonzero(deficit)
    active = motion.xy[motion.cut_enabled]
    assert np.ptp(active[:, 1]) < .001
    assert active[-1, 0] < active[0, 0]
