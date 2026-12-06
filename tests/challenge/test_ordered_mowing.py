from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec
from mower_pov.cases.yard_navigation import occupied_disc


@pytest.fixture(scope="module")
def registered_lawn():
    source = load_hero_spec(Path("scenarios/hero-video-v1/U07-yard-autonomy.json"))
    mapped = occupied_disc("vision-estimated-toy", (1.789, .098), .237)
    return source, mapped


@pytest.fixture(scope="module", params=(.14, .195, .204), ids=("legacy", "wide", "u08"))
def ordered(request, registered_lawn):
    from mower_pov.cases.ordered_mowing import plan_ordered_mowing

    source, mapped = registered_lawn
    robot = replace(source.robot, blade_radius_m=request.param)
    spec = replace(source, robot=robot, regions=(*source.regions, mapped))
    legs, info = plan_ordered_mowing(spec)
    return spec, legs, info, primitive_trace(spec.initial_pose, legs, robot)


def test_ordered_route_preserves_dock_opening_and_certifies_registered_obstacle(ordered, registered_lawn):
    spec, _, info, motion = ordered
    source, _ = registered_lawn
    grid = build_target_grid(resolve_regions(source), .01)
    assert info["first_cut_pose"] == pytest.approx((-2.614, -.78, 0.))
    assert info["target_id"] == grid.target_id
    assert info["work_lanes"][0]["start_xy_m"] == pytest.approx((-2.614, -.78))
    assert info["work_lanes"][0]["end_xy_m"][0] > 1.6
    assert info["unrouted_lanes"] == ()
    clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(spec), spec.robot,
                                  spec.clearance_m, motion.cut_enabled)
    assert clearance.safe, clearance
    cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    area = np.count_nonzero(cut) * grid.resolution_m ** 2
    assert area >= (8.4 if spec.robot.blade_radius_m == .14 else 9.1)
    assert sum(row["new_cut_area_m2"] for row in info["segment_cut"]) == pytest.approx(area)


def test_compartment_stripes_keep_adjacent_lane_order(ordered):
    spec, _, info, _ = ordered
    starts = np.stack([row["start_xy_m"] for row in info["work_lanes"]])
    ends = np.stack([row["end_xy_m"] for row in info["work_lanes"]])
    groups = np.cumsum(info["compartment_row_counts"])[:-1]
    for lane_starts, lane_ends in zip(np.split(starts, groups), np.split(ends, groups), strict=True):
        assert np.allclose(lane_starts[:, 1], lane_ends[:, 1], atol=1e-8)
        assert np.all(np.abs(np.diff(lane_starts[:, 1])) <= 2 * spec.robot.blade_radius_m + 1e-8)
        heading = np.sign(lane_ends[:, 0] - lane_starts[:, 0])
        assert np.all(heading[1:] * heading[:-1] < 0.)


def test_wide_route_reserves_the_north_perimeter_and_limits_pivots(ordered):
    spec, _, info, motion = ordered
    if spec.robot.blade_radius_m == .14:
        return
    assert info["row_pitch_m"] == pytest.approx(.386)
    assert max(info["lane_center_y_m"]) <= .82
    assert info["in_place_yaw_rad"] < np.deg2rad(750.)
    assert info["sweep_blade_off_transfer_distance_m"] < 1.5
    assert motion.time_s[-1] < 155.
