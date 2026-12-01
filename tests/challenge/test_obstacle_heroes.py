from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.hero_motion import RouteBuilder, map_motion, primitive_trace
from mower_pov.cases.obstacle_heroes import certify_gap_rejection, plan_obstacle_hero
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"


def _clearance(spec, regions, motion):
    return minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions,
                             spec.robot, spec.clearance_m, motion.cut_enabled)


def _load(directory, name):
    return load_hero_spec(SCENARIOS / directory / f"{name}.json")


def _plan(spec, regions):
    return plan_obstacle_hero(spec, regions, build_reference(spec, regions, ()))


def test_hose_proxy_blocks_direct_cut_but_detour_rejoins_at_cutting_speed():
    spec = _load("hero-video-v1", "H04-hose-rejoin")
    regions = resolve_regions(spec)
    direct = RouteBuilder(spec.initial_pose)
    direct.go(1.45, direct.y, .24, True, "direct")
    unsafe = map_motion(primitive_trace(spec.initial_pose, direct.segments, spec.robot), spec.transform)
    assert not _clearance(spec, regions, unsafe).safe

    plan = _plan(spec, regions)
    assert plan.outcome == "COMPLETED"
    assert _clearance(spec, regions, plan.motion).safe
    stages = {stage.label: stage for stage in plan.motion.segments}

    def speed(name):
        stage = stages[name]
        during = (plan.motion.time_s >= stage.start_s) & (plan.motion.time_s <= stage.end_s)
        return plan.motion.v_mps[during].max()

    assert speed("hose-bypass") < speed("hose-approach")
    assert speed("hose-bypass") < speed("hose-resume")
    after_rejoin = plan.motion.time_s > stages["hose-resume"].start_s + 1
    assert np.any(plan.motion.cut_enabled & after_rejoin)
    assert plan.motion.xy[-1, 1] == pytest.approx(regions.initial_pose[1])


def test_open_and_just_wide_enough_aisles_are_traversed_under_speed_limit():
    for directory, name in (("hero-video-v1", "H05-gap-decision"),
                            ("hero-regression-v1", "H05-gap-critical")):
        spec = _load(directory, name)
        regions = resolve_regions(spec)
        plan = _plan(spec, regions)
        assert plan.certificate is None
        assert plan.outcome == "COMPLETED"
        assert _clearance(spec, regions, plan.motion).safe
        aisle = ((plan.motion.xy[:, 0] - spec.transform[0] > 0) &
                 (plan.motion.xy[:, 0] - spec.transform[0] < 1.2))
        assert np.any(aisle)
        assert 0 < plan.motion.v_mps[aisle].max() <= .15
        assert plan.motion.xy[-1, 0] - spec.transform[0] > 1.2 + .25


def test_too_narrow_aisle_proves_rejection_and_records_approach_then_stop():
    spec = _load("hero-regression-v1", "H05-gap-rejection")
    regions = resolve_regions(spec)
    certificate = certify_gap_rejection(spec)
    assert certificate.opening_m == pytest.approx(.48)
    assert certificate.minimum_required_m == pytest.approx(.49)
    assert 0 < certificate.section_x_m < 1.2
    assert certificate.deficit_m == pytest.approx(.01)

    plan = _plan(spec, regions)
    assert plan.outcome == "SAFE_REJECTION"
    assert plan.certificate == certificate
    motion = plan.motion
    assert _clearance(spec, regions, motion).safe
    assert motion.xy[-1, 0] - motion.xy[0, 0] > .25
    assert motion.xy[:, 0].max() - spec.transform[0] + .25 + .035 < 0
    tail = motion.time_s >= motion.time_s[-1] - 1.8
    assert np.all(motion.v_mps[tail] == 0) and np.all(motion.omega_radps[tail] == 0)
    assert not np.any(motion.cut_enabled)

    # There is no blocked cross-section proof if drivable ground continues around the rails.
    open_sides = replace(spec, regions=tuple(
        replace(region, polygon_xy_m=((-1.25, -1.), (2.35, -1.), (2.35, 1.), (-1.25, 1.)))
        if region.kind == "drivable" else region for region in spec.regions
    ))
    assert certify_gap_rejection(open_sides) is None


def test_angled_approach_aligns_before_entering_the_aisle():
    spec = _load("hero-regression-v1", "H05-gap-angled")
    regions = resolve_regions(spec)
    plan = _plan(spec, regions)
    assert plan.outcome == "COMPLETED"
    assert _clearance(spec, regions, plan.motion).safe
    assert abs(plan.motion.yaw[0]) > .2
    cross_section = (plan.motion.xy[:, 0] > 0) & (plan.motion.xy[:, 0] < 1.2)
    assert np.all(abs(plan.motion.yaw[cross_section]) < 1e-9)


def test_hose_endpoint_clearance_is_checked_between_video_frames():
    spec = _load("hero-regression-v1", "H04-hose-endpoint")
    regions = resolve_regions(spec)
    points = np.array(next(region.polygon_xy_m for region in regions.regions if region.id == "hose-01-r12"))
    end_corner = points[points.sum(axis=1).argmin()]
    diagonal = np.array([1, 1]) / np.sqrt(2)
    tangent = np.array([1, -1]) / np.sqrt(2)
    middle = end_corner - [.25, .21] - .0349 * diagonal
    xy = middle + np.array([-.005, .005])[:, None] * tangent
    frame_times = np.array([0., 1 / 30])

    def judge(positions):
        return minimum_clearance(positions, np.zeros(2), frame_times, regions, spec.robot, spec.clearance_m)

    assert all(judge(np.array([point, point])).safe for point in xy)
    crossing = judge(xy)
    assert crossing.status == "violation"
    assert 0 < crossing.time_s < 1 / 30
    assert crossing.object_id == "hose-01-r12"
