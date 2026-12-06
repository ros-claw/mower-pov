"""Dock-aligned mowing lanes grouped by connected work compartments."""

from dataclasses import fields, replace
from functools import lru_cache
from heapq import heappop, heappush
from itertools import groupby
from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np

from .boundary_geometry import minimum_clearance
from .coverage_v2 import build_target_grid, swept_target_mask
from .efficient_routes import _Pass, _capsule, _horizontal_spans, _link, _turn_arc
from .hero_motion import RouteBuilder, Segment, map_motion, primitive_trace
from .irregular_routes import _Course, _intersects_box
from .product_routes import lawn_spec
from .regions import resolve_regions


_OBSERVED_TOY_ID = "vision-estimated-toy"


class _SweepCourse(_Course):
    """Keep square planter offsets and use a circular envelope for a mapped disc."""

    def __init__(self, spec):
        mapped = next((shape for shape in spec.regions if shape.id == _OBSERVED_TOY_ID
                       and shape.kind == "solid" and len(shape.polygon_xy_m) > 4), None)
        self.circle = None
        if mapped is None:
            super().__init__(spec)
            return
        super().__init__(replace(spec, regions=tuple(shape for shape in spec.regions if shape is not mapped)))
        vertices = np.asarray(mapped.polygon_xy_m)
        center = vertices.mean(axis=0)
        radius = float(np.linalg.norm(vertices - center, axis=1).max())
        self.circle = center, radius, spec.clearance_m
        expanded = radius + self.rotation_inset
        directions = np.arange(16) * (pi / 8)
        orbit = center + (expanded / cos(pi / 16) + .002) * np.column_stack((np.cos(directions), np.sin(directions)))
        self.waypoints += tuple(point for point in orbit
                                if np.all(point @ self.normals.T >= self.offset + self.rotation_inset)
                                and not any(np.all(lower < point) and np.all(point < upper)
                                            for lower, upper in self.keepouts))

    def rows(self, height):
        spans = super().rows(height)
        if self.circle is None:
            return spans
        center, radius, clearance = self.circle
        dy = abs(height - center[1])
        lateral = max(0., dy - self.robot.width_m / 2)
        safe = radius + clearance + .001
        if lateral >= safe:
            return spans
        # The axial chassis reaches beyond the cutter. Choose endpoints that
        # can both finish the straight pass and turn in the visibility graph.
        straight = self.robot.length_m / 2 + sqrt(safe ** 2 - lateral ** 2)
        turn = sqrt(max(0., (radius + self.rotation_inset) ** 2 - dy ** 2))
        half = max(straight, turn) + .002
        below, above = center[0] - half, center[0] + half
        return [((low, height), (high, height)) for start, end in spans
                for low, high in ((start[0], min(end[0], below)), (max(start[0], above), end[0]))
                if high - low > .04]

    def path(self, start, stop):
        if self.circle is None:
            return super().path(start, stop)
        center, radius, _ = self.circle
        required = (radius + self.rotation_inset) ** 2
        points = tuple(map(np.asarray, (start, stop, *self.waypoints)))
        queue, visited = [(0., 0, ())], set()
        while queue:
            length, index, via = heappop(queue)
            if index == 1:
                return tuple(points[item] for item in via)
            if index in visited:
                continue
            visited.add(index)
            a = points[index]
            for other, b in enumerate(points):
                if other in visited or any(_intersects_box(a, b, *box) for box in self.keepouts):
                    continue
                delta = b - a
                squared = delta @ delta
                u = np.clip((center - a) @ delta / squared, 0., 1.) if squared else 0.
                closest = center - a - u * delta
                if closest @ closest >= required - 1e-10:
                    heappush(queue, (length + hypot(*delta), other, (*via, other)))
        raise ValueError("no contained link clears the mapped prop")


def _compartments(spans):
    """Track row spans up to an obstacle's split or merge."""
    levels = [tuple(row) for _, row in groupby(range(len(spans)), key=lambda i: spans[i].start[1])]
    successor, predecessor = {}, {}
    for below, above in zip(levels, levels[1:]):
        joins = [(a, b) for a in below for b in above
                 if max(spans[a].start[0], spans[b].start[0]) + .04 < min(spans[a].end[0], spans[b].end[0])]
        for a, b in joins:
            if sum(i == a for i, _ in joins) == sum(j == b for _, j in joins) == 1:
                successor[a], predecessor[b] = b, a
    groups = []
    for i in range(len(spans)):
        if i not in predecessor:
            chain = [spans[i]]
            while i in successor:
                i = successor[i]
                chain.append(spans[i])
            groups.append(tuple(chain))
    return tuple(groups)


def _serpentine(rows, heading):
    return tuple(row if (i + heading) % 2 == 0 else _Pass(row.end, row.start, pi)
                 for i, row in enumerate(rows))


def _compartment_order(course, groups, grid):
    """Pick transfer endpoints while keeping each compartment's sweep contiguous."""
    choices = [(_serpentine(groups[0], 0),)]
    choices.extend(tuple(dict.fromkeys(_serpentine(direction, heading)
                                       for direction in (group, group[::-1]) for heading in range(2)))
                   for group in groups[1:])
    group_masks = tuple(np.logical_or.reduce([_capsule(grid, row.start, row.end, course.robot.blade_radius_m)
                                             for row in group]) & grid.target_mask for group in groups)
    visited = np.logical_or.reduce(group_masks)

    @lru_cache(maxsize=None)
    def covered_area(remaining):
        covered = np.logical_or.reduce([mask for i, mask in enumerate(group_masks) if not (remaining >> i) & 1])
        return np.count_nonzero(covered) * grid.resolution_m ** 2

    @lru_cache(maxsize=None)
    def link(previous, following):
        try:
            return _link(course, previous, following, grid, visited)
        except ValueError:
            return None

    # Search over compartment entrances, keeping lane order fixed inside each.
    # Infield arc/turn costs are constant for a given entrance and exit.
    states = [(0., (1 << len(groups)) - 2, ((0, 0),))]
    for _ in range(1, len(groups)):
        candidates = {}
        for cost, remaining, order in states:
            previous = choices[order[-1][0]][order[-1][1]][-1]
            for i, variants in enumerate(choices):
                bit = 1 << i
                if not remaining & bit:
                    continue
                for j, rows in enumerate(variants):
                    transfer = link(previous, rows[0])
                    inner = tuple(link(a, b) for a, b in zip(rows, rows[1:]))
                    if transfer is None or any(item is None for item in inner):
                        continue
                    # Favour short transitions and keep entire parallel runs together.
                    cross_lane = abs(previous.end[1] - rows[0].start[1])
                    price = transfer.cost_s + sum(item.cost_s for item in inner) + 2. * cross_lane
                    key = (remaining ^ bit, i, j)
                    record = (cost + price, remaining ^ bit, (*order, (i, j)))
                    if key not in candidates or record < candidates[key]:
                        candidates[key] = record
        if not candidates:
            # A narrow pocket can lack a certified connection in the turning
            # graph even though its horizontal work poses can fit.
            break
        states = sorted(candidates.values(), key=lambda state: (state[0] - 4. * covered_area(state[1]), state))[:64]
    _, remaining, order = min(states, key=lambda state: (-covered_area(state[1]), state))
    chosen = tuple(choices[i][j] for i, j in order)
    rows = tuple(row for group in chosen for row in group)
    connections = tuple(link(a, b) for a, b in zip(rows, rows[1:]))
    if any(item is None for item in connections):
        raise ValueError("cannot connect neighboring work lanes")
    omitted = tuple(group for i, group in enumerate(groups) if (remaining >> i) & 1)
    return rows, connections, tuple(map(len, chosen)), omitted


def _dock_compartment(course, groups):
    """Keep the eastbound entry, separating later rows if its first turn is pinched."""
    first, *remaining = groups
    sweep = _serpentine(first, 0)
    for i, (a, b) in enumerate(zip(sweep, sweep[1:]), start=1):
        try:
            course.path(a.end, b.start)
        except ValueError:
            return (first[:i], first[i:], *remaining)
    return groups


def _start_at_dock(spec, course):
    route = RouteBuilder(spec.initial_pose)
    route.hold(1.5, "docked")
    route.hold(.85, "wake")
    route.reverse(.40, "undock-reverse")
    route.pivot(0., "undock-turn")
    east_facing = course.normals[:, 0] > 1e-9
    support = (abs(course.normals[:, 0]) * course.robot.length_m
               + abs(course.normals[:, 1]) * course.robot.width_m) / 2
    entry = float(np.max((course.offset[east_facing] + support[east_facing]
                          + spec.clearance_m + .001
                          - course.normals[east_facing, 1] * route.y) / course.normals[east_facing, 0]))
    route.go(entry, route.y, .23, False, "cut-entry")
    return route


def _travel(legs, *, blade_off_only=False):
    return sum(leg.amount if leg.kind == "line" else abs(leg.amount) * leg.radius_m
               for leg in legs if leg.kind in {"line", "arc"} and (not blade_off_only or not leg.blade_command))


def _smoothed_link(previous, following, link, course, regions, spec, grid, covered):
    if link.adjacent or sum(leg.kind == "line" for leg in link.legs) < 3:
        return link
    center, circle_radius, clearance_m = course.circle
    origin, target = np.asarray(previous.end), np.asarray(following.start)
    a, b = origin - center, target - center
    distance_a, distance_b = hypot(*a), hypot(*b)
    wide = circle_radius + course.rotation_inset + .0006
    close = circle_radius + spec.robot.width_m / 2 + clearance_m + .004
    if min(distance_a, distance_b) > wide + .10:
        return link
    pose = (*origin, previous.yaw)
    original_time = primitive_trace(pose, link.legs, spec.robot).time_s[-1]
    best_cost = original_time
    best = link.legs
    best_gain = None
    angle_a, angle_b = atan2(a[1], a[0]), atan2(b[1], b[0])
    for radius in (close, (close + wide) / 2, wide):
        if radius >= min(distance_a, distance_b):
            continue
        for sign in (-1, 1):
            entry = angle_a + sign * acos(radius / distance_a)
            exit = angle_b - sign * acos(radius / distance_b)
            sweep = sign * ((sign * (exit - entry)) % (2 * pi))
            if not .015 < abs(sweep) < .95 * pi:
                continue
            route = RouteBuilder(pose)
            route.go(*(center + radius * np.array((cos(entry), sin(entry)))), .30, False, "sweep-transfer")
            route.arc(radius, sweep, "sweep-transfer-arc")
            turn = len(route.segments) - 1
            route.segments[turn] = replace(route.segments[turn], blade_command=False)
            route.go(*target, .30, False, "sweep-transfer")
            route.pivot(following.yaw, "sweep-transfer-heading")
            candidate = primitive_trace(pose, route.segments, spec.robot)
            if candidate.time_s[-1] >= original_time or not minimum_clearance(
                    candidate.xy, candidate.yaw, candidate.time_s, regions, spec.robot, clearance_m).safe:
                continue
            if candidate.time_s[-1] < best_cost:
                best, best_cost, best_gain = tuple(route.segments), candidate.time_s[-1], None
            route.segments[turn] = replace(route.segments[turn], blade_command=True)
            active = primitive_trace(pose, route.segments, spec.robot)
            cells = swept_target_mask(active, grid, spec.robot.blade_radius_m)
            gain = int(np.count_nonzero(cells & ~covered))
            area = gain * grid.resolution_m ** 2
            cost = active.time_s[-1] - 20. * area
            if (area >= .03 and np.count_nonzero(cells & covered) < 2 * gain
                    and active.time_s[-1] < original_time and cost < best_cost
                    and minimum_clearance(active.xy, active.yaw, active.time_s, regions,
                                          spec.robot, clearance_m, active.cut_enabled).safe):
                best, best_cost, best_gain = tuple(route.segments), cost, cells
    if best_gain is not None:
        covered |= best_gain
    return replace(link, legs=best, distance_m=_travel(best))


def _finished_route(route, works, links, spec, regions, course, grid):
    works, links = list(works), list(links)
    for i, link in enumerate(links):
        if link.adjacent:
            turn = _turn_arc(works[i], works[i + 1], regions, spec)
            if turn is not None:
                end, start, arc = turn
                links[i] = replace(link, legs=(arc,), distance_m=arc.radius_m * pi)
                works[i] = replace(works[i], end=end)
                works[i + 1] = replace(works[i + 1], start=start)
    if course.circle is not None:
        covered = np.logical_or.reduce([_capsule(grid, row.start, row.end, spec.robot.blade_radius_m)
                                        for row in works]) & grid.target_mask
        links = [_smoothed_link(a, b, link, course, regions, spec, grid, covered)
                 for a, b, link in zip(works, works[1:], links)]
    legs = list(route.segments)
    for i, work in enumerate(works):
        if i:
            legs.extend(links[i - 1].legs)
        legs.append(Segment("line", work.length, .30, True, f"sweep-row-{i + 1:02d}"))
    return tuple(legs), works, links


def _marginal_cut(motion, grid, radius):
    covered = np.zeros_like(grid.target_mask)
    result = []
    enabled = motion.cut_enabled
    for record in motion.segments:
        first, last = np.searchsorted(motion.time_s, (record.start_s, record.end_s))
        indices = slice(first, last + 1)
        if not enabled[indices].any():
            continue
        subset = replace(motion, segments=(), **{field.name: getattr(motion, field.name)[indices]
                                                 for field in fields(motion) if field.name != "segments"})
        cells = swept_target_mask(subset, grid, radius)
        count = int(np.count_nonzero(cells & ~covered))
        result.append({"label": record.label, "start_s": record.start_s, "end_s": record.end_s,
                       "new_cut_area_m2": count * grid.resolution_m ** 2})
        covered |= cells
    return tuple(result)


def plan_structured_sweep(spec, *, target_regions=None):
    """Return a certified opening and an adjacent-lane route through known geometry."""
    local = replace(spec, transform=(0., 0., 0.), actors=(), events=(),
                    regions=tuple(shape for shape in spec.regions if shape.kind != "trigger"))
    lawn = lawn_spec(local)
    regions = resolve_regions(lawn)
    course = _SweepCourse(lawn)
    course.cut_inset = course.rotation_inset + .001
    route = _start_at_dock(local, course)
    spans = _horizontal_spans(course, route.y)
    if not spans or abs(spans[0].start[1] - route.y) > 1e-9 or spans[0].end[0] <= route.x:
        raise ValueError("no clear horizontal work lane remains at the dock entrance")
    first = replace(spans[0], start=(route.x, route.y))
    planning_grid = build_target_grid(regions, .02)
    compartments = _dock_compartment(course, _compartments((first, *spans[1:])))
    works, links, counts, omitted = _compartment_order(course, compartments, planning_grid)
    legs, works, links = _finished_route(route, works, links, local, regions, course, planning_grid)
    motion = primitive_trace(local.initial_pose, legs, local.robot)
    clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(local),
                                  local.robot, local.clearance_m, motion.cut_enabled)
    if not clearance.safe:
        raise ValueError(f"structured lane route failed continuous clearance near {clearance.object_id}")
    cut_start = np.flatnonzero(motion.cut_enabled)[0]
    clearance = minimum_clearance(motion.xy[cut_start:], motion.yaw[cut_start:], motion.time_s[cut_start:],
                                  regions, local.robot, local.clearance_m, motion.cut_enabled[cut_start:])
    if not clearance.safe:
        raise ValueError(f"structured lane work left the lawn near {clearance.object_id}")

    # Register work on the original grass target, even after observed occupancy is added to navigation.
    if target_regions is None:
        target_regions = resolve_regions(replace(spec, regions=tuple(shape for shape in local.regions
                                                                    if shape.id != _OBSERVED_TOY_ID)))
    scoring_grid = build_target_grid(target_regions, .01)
    scoring_motion = map_motion(motion, spec.transform)
    work_records = []
    for record in scoring_motion.segments:
        if record.label.startswith("sweep-row-"):
            first, last = np.searchsorted(scoring_motion.time_s, (record.start_s, record.end_s))
            work_records.append({"label": record.label, "start_s": record.start_s, "end_s": record.end_s,
                                 "start_xy_m": tuple(scoring_motion.xy[first]), "end_xy_m": tuple(scoring_motion.xy[last])})
    return legs, {
        "first_cut_pose": (route.x, route.y, route.yaw),
        "row_pitch_m": 2 * course.robot.blade_radius_m - .004,
        "sweep_rows": len(works),
        "row_pairs_adjacent": sum(item.adjacent for item in links),
        "sweep_cut_distance_m": float(sum(row.length for row in works)),
        "sweep_transfer_distance_m": sum(item.distance_m for item in links),
        "sweep_blade_off_transfer_distance_m": sum(_travel(item.legs, blade_off_only=True) for item in links),
        "compartment_row_counts": counts,
        "unrouted_lanes": tuple((row.start, row.end) for group in omitted for row in group),
        "lane_center_y_m": tuple(row.start[1] for row in works),
        "lane_headings": tuple(int(round(cos(row.yaw))) for row in works),
        "work_lanes": tuple(work_records),
        "segment_cut": _marginal_cut(scoring_motion, scoring_grid, local.robot.blade_radius_m),
        "target_id": scoring_grid.target_id,
    }
