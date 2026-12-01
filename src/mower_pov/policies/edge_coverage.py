"""Plan pole-free static edge passes and connected corner manoeuvres."""

from dataclasses import asdict, dataclass
from math import pi

from ..cases.boundary_geometry import minimum_clearance
from ..cases.coverage_v2 import swept_target_mask
from ..cases.hero_motion import MotionTrace, RouteBuilder, Segment, map_motion, primitive_trace
from ..cases.regions import exterior_landmark
from ..cases.resolve import canonical_digest


class NoHeroPlan(ValueError):
    pass


@dataclass(frozen=True)
class TaskPlan:
    segments: tuple[Segment, ...]
    identity: str
    considered: int
    feasible: int
    motion: MotionTrace


def _bounds(spec, kind):
    pts = [point for r in spec.regions if r.kind == kind for point in r.polygon_xy_m]
    if not pts:
        raise NoHeroPlan(f"no {kind} region to plan around")
    x, y = zip(*pts)
    return min(x), min(y), max(x), max(y)


def _edge_candidates(spec):
    x0, y0, x1, _ = _bounds(spec, "target")
    for offset in (.05, .04, .06):
        row_y = y0 + offset
        route = RouteBuilder(spec.initial_pose)
        if abs(row_y - route.y) > 1e-9:
            route.go(x0 - .23, row_y, .20, False, "approach")
        route.go(x1 + .11, row_y, .25, True, "edge-cut")
        route.pivot(pi, "turn-to-review", blade=True)
        route.go(x1 - .30, row_y, .21, False, "edge-review")
        yield tuple(route.segments)


def _corner_candidates(spec):
    _, gy0, gx1, _ = _bounds(spec, "grass")
    x0, _, _, y1 = _bounds(spec, "target")
    for offset, back_off in ((.10, 0.), (.08, 0.), (.12, 0.), (.14, 0.), (.10, .10)):
        route = RouteBuilder(spec.initial_pose)
        stage_x = gx1 - .25
        route.go(stage_x, route.y, .25, True, "first-pass")
        if back_off:
            route.reverse(back_off, "corner-back-off")
        route.go(route.x, gy0 - .18, .17, False, "transfer-south")
        route.go(x0 + offset, gy0 - .18, .27, False, "transfer-west")
        route.go(x0 + offset, y1 + .13, .30, True, "corner-patch")
        route.pivot(route.yaw - pi, "corner-review", blade=True)
        yield tuple(route.segments)


def _outside_candidates(spec):
    x, y = zip(*exterior_landmark(spec).polygon_xy_m)
    bx, by, top = min(x), min(y), max(y)
    for radius in (.285, .27, .31):
        route = RouteBuilder(spec.initial_pose)
        if abs(route.y - (by - radius)) > 1e-9:
            route.go(route.x, by - radius, .12, False, "approach")
        route.go(bx, by - radius, .24, True, "south-face-cut")
        route.arc(radius, -pi / 2, "outside-arc")
        route.go(bx - radius, top + .16, .24, True, "west-face-cut")
        yield tuple(route.segments)


def plan_edge_coverage(spec, regions, reference) -> TaskPlan:
    variants = {"edge":_edge_candidates, "corner":_corner_candidates, "outside":_outside_candidates}
    best = None
    tested = feasible = 0
    for segments in variants[spec.task](spec):
        tested += 1
        motion = map_motion(primitive_trace(spec.initial_pose, segments, spec.robot), spec.transform)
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
    identity = canonical_digest({"geometry":regions.geometry_id, "segments":[asdict(p) for p in segments]})
    return TaskPlan(segments, identity, tested, feasible, motion)
