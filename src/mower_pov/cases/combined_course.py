"""Coverage lanes and shared obstacle-aware connectors for the H08 comparison."""

from dataclasses import asdict
from functools import cache
from heapq import heappop, heappush
from itertools import pairwise
from math import atan2, ceil, copysign, cos, dist, hypot, pi, sin

import numpy as np

from ..controller import SPIN_DOWN_S, SPIN_UP_S
from ..policies.edge_coverage import NoHeroPlan, TaskPlan
from .contracts_v2 import WORLD_HZ
from .hero_motion import RouteBuilder, Segment, _segment_motion, map_motion, primitive_trace
from .resolve import canonical_digest


_SHARED_OPENING_LANES = 5
_MAX_EXACT_SUFFIX_LANES = 8


def _bounds(spec, kind):
    points = np.asarray([p for r in spec.regions if r.kind == kind for p in r.polygon_xy_m])
    return (*points.min(axis=0), *points.max(axis=0))


def _blocking_boxes(spec):
    # This radius admits any yaw along a connector, including rest-to-rest pivots.
    body = hypot(spec.robot.length_m, spec.robot.width_m) / 2 + spec.clearance_m + .004
    boxes = []
    for region in spec.regions:
        if region.kind in {"solid", "cutter_forbidden"}:
            xy = np.asarray(region.polygon_xy_m)
            padding = body if region.kind == "solid" else spec.robot.blade_radius_m + .004
            row = (*tuple(xy.min(axis=0) - padding), *tuple(xy.max(axis=0) + padding))
            if any(a <= row[0] and b <= row[1] and c >= row[2] and d >= row[3] for a,b,c,d in boxes):
                continue
            boxes.append(row)
    return tuple(boxes)


def combined_candidates(spec):
    """Fixed horizontal stripe fragments, including the lawn's two long edges."""
    x0, y0, x1, y1 = _bounds(spec, "target")
    passes = int(np.ceil((y1 - y0 - .20) / .23)) + 1
    boxes = sorted(_blocking_boxes(spec))
    jobs = []
    for y in np.linspace(y0 + .10, y1 - .10, passes):
        left, right = x0 - .08, x1 + .08
        cuts = [(a, c) for a, b, c, d in boxes if b < y < d]
        for start, stop in cuts + [(right, right)]:
            before = min(right, start - .002)
            if before - left >= .24:
                jobs.append(((round(float(left), 9), float(y)), (round(float(before), 9), float(y))))
            left = max(left, stop + .002)
    return tuple(jobs)


def _enters_box(a, b, box):
    """Open rectangle intersection, allowing a connector along its conservative border."""
    enter, leave = 0., 1.
    for i in (0, 1):
        lower, upper = box[i] + 1e-8, box[i + 2] - 1e-8
        delta = b[i] - a[i]
        if abs(delta) < 1e-12:
            if not lower < a[i] < upper:
                return False
        else:
            times = sorted(((lower - a[i]) / delta, (upper - a[i]) / delta))
            enter = max(enter, times[0])
            leave = min(leave, times[1])
            if enter >= leave:
                return False
    return enter < leave


def _connect(start, goal, boxes, drive):
    if dist(start, goal) < 1e-8:
        return ()
    if not any(_enters_box(start, goal, box) for box in boxes):
        return (goal,)
    xmin, ymin, xmax, ymax = drive
    nodes = [start, goal]
    for x0, y0, x1, y1 in boxes:
        nodes.extend((x, y) for x in (x0, x1) for y in (y0, y1)
                     if xmin < x < xmax and ymin < y < ymax
                     and not any(a + 1e-8 < x < c - 1e-8 and b + 1e-8 < y < d - 1e-8
                                 for a, b, c, d in boxes))
    queue = [(0., 0, ())]
    visited = set()
    while queue:
        length, here, route = heappop(queue)
        if here == 1:
            return tuple(nodes[index] for index in route)
        if here in visited:
            continue
        visited.add(here)
        for then, target in enumerate(nodes):
            if then not in visited and not any(_enters_box(nodes[here], target, box) for box in boxes):
                heappush(queue, (length + dist(nodes[here], target), then, (*route, then)))
    raise NoHeroPlan("combined course connector crosses blocking geometry")


def _drive(spec):
    x0, y0, x1, y1 = _bounds(spec, "drivable")
    pad = hypot(spec.robot.length_m, spec.robot.width_m) / 2 + spec.clearance_m + .004
    return x0 + pad, y0 + pad, x1 - pad, y1 - pad


def _append_lane(route, index, connector, stop):
    for point in connector:
        route.go(*point, .26, False, f"transfer-{index + 1:02d}")
    route.go(*stop, .29, True, f"lane-{index + 1:02d}")


def _headland_turn(pose, entry, stop, boxes, drive):
    x, y, yaw = pose
    dy = entry[1] - y
    forward = copysign(1., cos(yaw))
    if (abs(sin(yaw)) > 1e-9 or abs(entry[0] - x) > 1e-9 or abs(dy) < 1e-9
            or (stop[0] - entry[0]) * forward >= 0.):
        return None
    radius = abs(dy) / 2
    left, right = sorted((x, x + forward * radius))
    bottom, top = sorted((y, entry[1]))
    xmin, ymin, xmax, ymax = drive
    if (not (xmin <= left and right <= xmax and ymin <= bottom and top <= ymax)
            or any(left < c and a < right and bottom < d and b < top for a, b, c, d in boxes)):
        return None
    return radius, copysign(pi, dy * forward)


def _lane_options(pose, index, entry, stop, connect, boxes, drive):
    try:
        connector = connect(pose[:2], entry)
    except NoHeroPlan:
        return
    line = RouteBuilder(pose)
    _append_lane(line, index, connector, stop)
    yield sum(dist(a, b) for a, b in pairwise((pose[:2], *connector))), line

    # The entire forward semicircle lies in its bounding box, checked against
    # the same chassis-expanded obstacles and inset ground as the point route.
    if turn := _headland_turn(pose, entry, stop, boxes, drive):
        radius, angle = turn
        curve = RouteBuilder(pose)
        curve.segments.append(Segment("arc", angle, .8, False, f"transfer-{index + 1:02d}", radius))
        curve.x, curve.y = entry
        curve.yaw += angle
        _append_lane(curve, index, (), stop)
        yield pi * radius, curve


def _greedy_lanes(route, remaining, connect, boxes, drive, limit):
    for _ in range(limit):
        pose = route.x, route.y, route.yaw
        choices = []
        for index, endpoints in remaining.items():
            for start, stop in (endpoints, endpoints[::-1]):
                for length, step in _lane_options(pose, index, start, stop, connect, boxes, drive):
                    choices.append((length, index, stop, step))
        if not choices:
            break
        _, index, _, step = min(choices, key=lambda choice: choice[:3])
        route.segments.extend(step.segments)
        route.x, route.y, route.yaw = step.x, step.y, step.yaw
        del remaining[index]


def _lane_ticks(segments, robot, starts_with_blade):
    """Count the same acceleration, pivot and blade-envelope ticks as the replay."""
    elapsed = 0
    active = starts_with_blade
    for segment in segments:
        if segment.blade_command != active:
            active = segment.blade_command
            elapsed += ceil((SPIN_UP_S if active else SPIN_DOWN_S) * WORLD_HZ)
        xy, _, _, _ = _segment_motion((0., 0., 0.), segment, robot)
        elapsed += len(xy) - 1
    return elapsed


def _shortest_suffix(route, remaining, connect, boxes, drive, robot):
    """Find the minimum-duration path through the remaining directed lanes."""
    directions = tuple((index, start, stop) for index, endpoints in remaining.items()
                       for start, stop in (endpoints, endpoints[::-1]))
    exits = [(*stop, atan2(stop[1] - start[1], stop[0] - start[0])) for _, start, stop in directions]
    opening = len(exits)
    exits.append((route.x, route.y, route.yaw))
    links = {}
    for source, pose in enumerate(exits):
        starts_with_blade = bool(route.segments and route.segments[-1].blade_command) if source == opening else True
        for target, (index, entry, exit_point) in enumerate(directions):
            if source != opening and directions[source][0] == index:
                continue
            options = [(_lane_ticks(step.segments, robot, starts_with_blade), tuple(step.segments))
                       for _, step in _lane_options(pose, index, entry, exit_point, connect, boxes, drive)]
            if options:
                links[source, target] = min(options, key=lambda option: option[0])

    @cache
    def best(source, mask):
        if not mask:
            return 0, ()
        choices = []
        for target, (index, _, _) in enumerate(directions):
            bit = 1 << index
            if mask & bit and (source, target) in links:
                tail = best(target, mask ^ bit)
                if tail is not None:
                    choices.append((links[source, target][0] + tail[0], (target, *tail[1])))
        return min(choices, default=None)

    result = best(opening, sum(1 << index for index in remaining))
    if result is None:
        return None
    segments = []
    source = opening
    for target in result[1]:
        segments.extend(links[source, target][1])
        source = target
    return segments


def _choose_route(spec, policy, candidates):
    boxes = _blocking_boxes(spec)
    drive = _drive(spec)
    route = RouteBuilder(spec.initial_pose)
    remaining = dict(enumerate(candidates))

    @cache
    def connect(start, goal):
        return _connect(start, goal, boxes, drive)

    # Both policies replay the same opening around the gate-triggered actors.
    opening_lanes = max(_SHARED_OPENING_LANES, len(candidates) - _MAX_EXACT_SUFFIX_LANES)
    _greedy_lanes(route, remaining, connect, boxes, drive, opening_lanes)
    if remaining and policy == "joint" and len(remaining) <= _MAX_EXACT_SUFFIX_LANES:
        suffix = _shortest_suffix(route, remaining, connect, boxes, drive, spec.robot)
        if suffix is not None:
            route.segments.extend(suffix)
            remaining.clear()
    _greedy_lanes(route, remaining, connect, boxes, drive, len(remaining))
    return tuple(route.segments), len(candidates) - len(remaining)


def plan_combined(spec, policy="joint"):
    if policy not in {"joint", "sequential"}:
        raise ValueError("unknown combined course policy")
    candidates = combined_candidates(spec)
    segments, completed = _choose_route(spec, policy, candidates)
    if not completed:
        raise NoHeroPlan("no accessible H08 coverage lanes")
    motion = map_motion(primitive_trace(spec.initial_pose, segments, spec.robot), spec.transform)
    plan_id = canonical_digest({"policy": policy, "jobs": candidates,
                                "segments": [asdict(segment) for segment in segments]})
    return TaskPlan(segments, plan_id, len(candidates), completed, motion)


def combined_reference_motions(spec):
    """Witness straight test probes sampled independently of the candidate lanes."""
    boxes = _blocking_boxes(spec)
    drive = _drive(spec)
    x0, y0, x1, y1 = _bounds(spec, "target")
    probes = [((x, y0 - .04), (x, y1 + .04)) for x in np.linspace(x0 + .18, x1 - .18, 8)]
    probes += [((x0 - .04, y), (x1 + .04, y)) for y in np.linspace(y0 + .14, y1 - .14, 7)]
    for start, end in probes:
        if any(_enters_box(start, end, box) for box in boxes):
            continue
        try:
            approach = _connect(spec.initial_pose[:2], start, boxes, drive)
        except NoHeroPlan:
            continue
        route = RouteBuilder(spec.initial_pose)
        for waypoint in approach:
            route.go(*waypoint, .20, False, "independent-approach")
        route.go(*end, .19, True, "independent-probe")
        yield map_motion(primitive_trace(spec.initial_pose, route.segments, spec.robot), spec.transform)
