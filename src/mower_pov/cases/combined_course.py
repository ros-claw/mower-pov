"""Coverage lanes and shared obstacle-aware connectors for the H08 comparison."""

from dataclasses import asdict
from heapq import heappop, heappush
from itertools import pairwise
from math import dist, hypot

import numpy as np

from ..policies.edge_coverage import NoHeroPlan, TaskPlan
from .hero_motion import RouteBuilder, map_motion, primitive_trace
from .resolve import canonical_digest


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


def _choose_route(spec, policy, candidates):
    boxes = _blocking_boxes(spec)
    drive = _drive(spec)
    route = RouteBuilder(spec.initial_pose)
    remaining = dict(enumerate(candidates))
    completed = 0
    while remaining:
        origin = route.x, route.y
        choices = []
        for index, endpoints in remaining.items():
            for start, stop in (endpoints, endpoints[::-1]):
                try:
                    connector = _connect(origin, start, boxes, drive)
                except NoHeroPlan:
                    continue
                cost = sum(dist(a, b) for a, b in pairwise((origin, *connector)))
                # A paired comparison holds routes and fits constant. The joint
                # score also prices entry to a second lane before selecting one.
                if policy == "joint" and len(remaining) > 1:
                    lookahead = min(dist(stop, point) for k, pair in remaining.items()
                                    if k != index for point in pair)
                    cost += .85 * lookahead
                choices.append((cost, index, stop, connector))
        if not choices:
            break
        _, index, stop, connector = min(choices)
        for point in connector:
            route.go(*point, .26, False, f"transfer-{index + 1:02d}")
        route.go(*stop, .29, True, f"lane-{index + 1:02d}")
        completed += 1
        del remaining[index]
    return tuple(route.segments), completed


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
