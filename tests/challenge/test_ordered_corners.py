from dataclasses import replace
from pathlib import Path

import numpy as np

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec
from mower_pov.cases.structured_sweep import _SweepCourse


def test_corner_patch_cuts_with_a_straight_approach_and_exits_blade_off():
    from mower_pov.cases.ordered_corners import plan_corner_patches

    spec = lawn_spec(load_hero_spec(Path("scenarios/hero-video-v1/U08-ordered-mowing.json")))
    regions = resolve_regions(spec)
    grid = build_target_grid(regions, .01)
    x, y = grid.x_m, grid.y_m[:, None]
    missed = grid.target_mask & (x > -2.85) & (x < -2.47) & (y > -1.25) & (y < -1.01)
    pose = (-2.22, -.70, np.pi)
    onward = (-1.90, -.87, 0.)
    legs, exit_pose = plan_corner_patches(
        _SweepCourse(spec), regions, spec, pose, grid, missed, onward, .025,
    )

    cut = [leg for leg in legs if leg.blade_command]
    assert [leg.kind for leg in cut] == ["line"]
    assert legs[-1].kind == "reverse" and not legs[-1].blade_command
    trace = primitive_trace(pose, legs, spec.robot)
    covered = swept_target_mask(trace, grid, spec.robot.blade_radius_m)
    assert np.count_nonzero(covered & missed) * grid.resolution_m ** 2 >= .027
    assert np.allclose(exit_pose[:2], trace.xy[-1])
    assert minimum_clearance(trace.xy, trace.yaw, trace.time_s, regions, spec.robot,
                             spec.clearance_m, trace.cut_enabled).safe


def test_corner_patch_skips_work_when_the_coverage_target_is_already_met():
    from mower_pov.cases.ordered_corners import plan_corner_patches

    start = (-2.22, -.70, np.pi)
    assert plan_corner_patches(None, None, None, start, None, None, None, 0.) == ((), start)
