"""Route and geometry evidence for the hose and fixed-aisle challenges."""

from dataclasses import asdict, dataclass, replace
from math import acos, hypot, sin

import numpy as np

from ..policies.edge_coverage import NoHeroPlan
from .boundary_geometry import minimum_clearance
from .contracts_v2 import HeroSpec, WORLD_HZ
from .coverage_v2 import swept_target_mask
from .hero_motion import MotionTrace, RouteBuilder, Segment, SegmentRecord, map_motion, primitive_trace
from .regions import RegionSet
from .resolve import canonical_digest


AISLE_SPEED_MPS = .15
_NORTH_RAIL_ID = "toy-gap-north"
_SOUTH_RAIL_ID = "toy-gap-south"


@dataclass(frozen=True)
class Aisle:
    entrance_x_m: float
    exit_x_m: float
    low_y_m: float
    high_y_m: float

    @property
    def center_y_m(self):
        return (self.low_y_m + self.high_y_m) / 2


@dataclass(frozen=True)
class GapCertificate:
    method: str
    opening_m: float
    minimum_required_m: float
    deficit_m: float
    clearance_m: float
    section_x_m: float
    overlap_length_m: float
    barrier_ids: tuple[str, str]


@dataclass(frozen=True)
class ObstaclePlan:
    segments: tuple[Segment, ...]
    identity: str
    considered: int
    feasible: int
    motion: MotionTrace
    outcome: str
    certificate: GapCertificate | None = None


def _rectangle_bounds(region):
    x, y = zip(*region.polygon_xy_m)
    x0, y0, x1, y1 = min(x), min(y), max(x), max(y)
    corners = {(x0, y0), (x1, y0), (x1, y1), (x0, y1)}
    if len(corners) != 4 or set(region.polygon_xy_m) != corners:
        raise ValueError(f"{region.id} must be a local axis-aligned rectangle")
    return x0, y0, x1, y1


def _aisle_rails(spec):
    solids = {region.id: region for region in spec.regions if region.kind == "solid"}
    return tuple(_rectangle_bounds(solids[rail_id]) for rail_id in (_SOUTH_RAIL_ID, _NORTH_RAIL_ID))


def gap_opening(spec: HeroSpec) -> Aisle:
    """Locate the aperture from the parallel solid faces in local scene coordinates."""
    south, north = _aisle_rails(spec)
    entrance, exit = max(south[0], north[0]), min(south[2], north[2])
    if entrance >= exit or south[3] >= north[1]:
        raise ValueError("the aisle needs overlapping rails with a positive opening")
    return Aisle(entrance, exit, south[3], north[1])


def certify_gap_rejection(spec: HeroSpec) -> GapCertificate | None:
    """Prove an inscribed chassis disc cannot cross the aisle's middle section."""
    try:
        aisle = gap_opening(spec)
        south, north = _aisle_rails(spec)
        drivable = next(region for region in spec.regions if region.kind == "drivable")
        yard = _rectangle_bounds(drivable)
    except (KeyError, ValueError, StopIteration):
        return None
    opened = aisle.high_y_m - aisle.low_y_m
    chassis_diameter = min(spec.robot.length_m, spec.robot.width_m)
    required = chassis_diameter + 2 * spec.clearance_m
    length = aisle.exit_x_m - aisle.entrance_x_m
    section = (aisle.entrance_x_m + aisle.exit_x_m) / 2
    if (opened >= required - 1e-10 or length < required or south[1] > yard[1] or north[3] < yard[3]
            or not yard[0] < section < yard[2]):
        return None
    # Every oriented chassis contains this disc. At the section a center in either
    # side rail collides, and any center in the opening is within half its width of a rail.
    return GapCertificate("inscribed_chassis_disc_at_parallel_section", opened, required, required - opened,
                          spec.clearance_m, section, length, (_SOUTH_RAIL_ID, _NORTH_RAIL_ID))


def _bounds(spec, region_kind):
    x, y = zip(*(point for region in spec.regions if region.kind == region_kind
                 for point in region.polygon_xy_m))
    return min(x), min(y), max(x), max(y)


def _hose_candidates(spec):
    hoses = [np.array(region.polygon_xy_m) for region in spec.regions
             if region.kind == "solid" and region.id.startswith("hose-")]
    if not hoses:
        raise NoHeroPlan("hose bypass requires a hose solid")
    vertices = np.concatenate(hoses)
    lane_y = spec.initial_pose[1]
    target_end = _bounds(spec, "target")[2]
    robot = spec.robot
    section_reach = hypot(robot.length_m, robot.width_m) / 2 + spec.clearance_m
    low, high = vertices[:, 1].min(), vertices[:, 1].max()
    for side, edge in ((-1, low), (1, high)):
        bypass_y = edge + side * (robot.width_m / 2 + spec.clearance_m + .024)
        offset = side * (bypass_y - lane_y)
        if offset <= 0:
            continue
        lower, upper = sorted((lane_y, bypass_y))
        nearby = np.concatenate([poly for poly in hoses if poly[:, 1].min() <= upper + section_reach
                                 and poly[:, 1].max() >= lower - section_reach])
        x0, x1 = nearby[:, 0].min(), nearby[:, 0].max()
        radius = max(.22, offset / 1.24)
        angle = acos(1 - offset / (2 * radius))
        advance = 2 * radius * sin(angle)
        for separation in (.14, .25):
            approach_x = x0 - separation - advance
            rejoin_x = x1 + separation
            if approach_x <= spec.initial_pose[0] + .08 or rejoin_x + advance + .18 >= target_end:
                continue
            route = RouteBuilder(spec.initial_pose)
            route.go(approach_x, lane_y, .27, True, "hose-approach")
            route.arc(radius, side * angle, "hose-offset")
            route.arc(radius, -side * angle, "hose-offset-straighten")
            route.go(rejoin_x, bypass_y, .15, True, "hose-bypass")
            route.arc(radius, -side * angle, "hose-rejoin")
            route.arc(radius, side * angle, "hose-rejoin-straighten")
            route.go(target_end + .04, lane_y, .26, True, "hose-resume")
            yield tuple(replace(segment, speed_limit=min(segment.speed_limit, .17 / radius))
                        if segment.kind == "arc" else segment for segment in route.segments)


def _gap_route(spec, aisle, certificate):
    route = RouteBuilder(spec.initial_pose)
    # The approach completes before the front of the chassis can reach either rail.
    stage_x = aisle.entrance_x_m - spec.robot.length_m / 2 - spec.clearance_m - .095
    route.go(stage_x, aisle.center_y_m, .21, False, "gap-stop" if certificate else "gap-approach")
    if certificate:
        route.pivot(0., "gap-stop-align")
    else:
        beyond = aisle.exit_x_m + spec.robot.length_m / 2 + .07
        route.go(beyond, aisle.center_y_m, AISLE_SPEED_MPS, True, "gap-traverse")
        route.go(beyond + .30, aisle.center_y_m, .20, True, "gap-exit")
    return tuple(route.segments)


def _rejection_hold(motion):
    ticks = 2 * WORLD_HZ
    time_s = np.arange(len(motion.time_s) + ticks) / WORLD_HZ

    def hold(array):
        return np.concatenate((array, np.repeat(array[-1:], ticks, axis=0)))

    stopped = SegmentRecord("hold", "gap-hold", motion.time_s[-1], time_s[-1])
    return MotionTrace(time_s, hold(motion.xy), hold(motion.yaw), hold(motion.v_mps),
                       hold(motion.omega_radps), hold(motion.blade_command), hold(motion.rotor_fraction),
                       (*motion.segments, stopped))


def obstacle_reference_motion(spec: HeroSpec) -> MotionTrace | None:
    """Build a conservative witness independently of the tested bypass and traverse."""
    route = RouteBuilder(spec.initial_pose)
    if spec.task == "hose":
        # The short, pre-obstacle run proves only its own coverage. The independent
        # reference leaves unproven cells beyond the hose classified as unknown.
        x0, _, _, _ = _bounds(spec, "solid")
        ends_before = x0 - spec.robot.length_m / 2 - spec.clearance_m - .16
        if ends_before <= route.x:
            return None
        route.go(ends_before, route.y, .18, True, "reference-hose-approach")
    elif spec.task == "gap":
        if certify_gap_rejection(spec) is not None:
            return None
        aisle = gap_opening(spec)
        # A centered translation with a separate approach and earlier exit is a
        # constructive lower bound. Independent swept checks still validate it.
        route.go(aisle.entrance_x_m - .52, aisle.center_y_m, .13, False, "reference-align")
        route.go(aisle.exit_x_m + .20, aisle.center_y_m, .11, True, "reference-traverse")
    else:
        raise ValueError(f"unsupported obstacle task {spec.task}")
    return map_motion(primitive_trace(spec.initial_pose, route.segments, spec.robot), spec.transform)


def plan_obstacle_hero(spec: HeroSpec, regions: RegionSet, reference) -> ObstaclePlan:
    certificate = None
    if spec.task == "hose":
        options = _hose_candidates(spec)
    elif spec.task == "gap":
        aisle = gap_opening(spec)
        certificate = certify_gap_rejection(spec)
        options = (_gap_route(spec, aisle, certificate),)
    else:
        raise ValueError(f"unsupported obstacle task {spec.task}")
    best = None
    tested = feasible = 0
    for segments in options:
        tested += 1
        motion = map_motion(primitive_trace(spec.initial_pose, segments, spec.robot), spec.transform)
        if certificate:
            motion = _rejection_hold(motion)
        if motion.time_s[-1] > spec.duration_s:
            continue
        clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions,
                                      spec.robot, spec.clearance_m, motion.cut_enabled)
        if not clearance.safe:
            continue
        feasible += 1
        cut = swept_target_mask(motion, reference.grid, spec.robot.blade_radius_m)
        score = (int(cut.sum()), -float(motion.time_s[-1]))
        if best is None or score > best[0]:
            best = score, segments, motion
    if best is None:
        raise NoHeroPlan(f"no certified {spec.task} path in {tested} candidates")
    _, segments, motion = best
    outcome = "SAFE_REJECTION" if certificate else "COMPLETED"
    identity = canonical_digest({"geometry": regions.geometry_id, "segments": [asdict(s) for s in segments],
                                 "outcome": outcome, "certificate": asdict(certificate) if certificate else None})
    return ObstaclePlan(segments, identity, tested, feasible, motion, outcome, certificate)
