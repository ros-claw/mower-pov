"""Dock-aligned coverage with connected, parallel rows around fixed obstacles."""

from dataclasses import dataclass, replace
from math import copysign, hypot, pi

import numpy as np

from ..controller import SPIN_DOWN_S, SPIN_UP_S
from .boundary_geometry import minimum_clearance
from .coverage_v2 import build_target_grid
from .hero_motion import RouteBuilder, Segment, primitive_trace
from .irregular_routes import _Course, _axis_time
from .product_routes import lawn_spec
from .regions import resolve_regions


@dataclass(frozen=True)
class _Pass:
    start: tuple[float, float]
    end: tuple[float, float]
    yaw: float

    @property
    def length(self):
        return abs(self.end[0] - self.start[0])


@dataclass(frozen=True)
class _Link:
    legs: tuple[Segment, ...]
    distance_m: float
    cost_s: float
    adjacent: bool


def _horizontal_spans(course, dock_y):
    # A 4 mm overlap closes seams while avoiding duplicate parallel cuts.
    pitch = 2 * course.robot.blade_radius_m - .004
    north = (course.normals[:, 1] < -.999999)
    north_limit = float(np.min((course.offset[north] + course.cut_inset) / course.normals[north, 1]))
    heights = np.arange(dock_y, north_limit, pitch).tolist()
    if north_limit - heights[-1] > pitch / 2:
        heights.append(north_limit)
    return tuple(_Pass(start, end, 0.) for y in heights for start, end in course.rows(y))


def _capsule(grid, start, end, radius):
    """Cells reachable by a straight center path carrying the blade disc."""
    x = grid.x_m[None, :] - start[0]
    y = grid.y_m[:, None] - start[1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    projected = np.clip((x * dx + y * dy) / (dx * dx + dy * dy), 0., 1.)
    return (x - dx * projected) ** 2 + (y - dy * projected) ** 2 <= radius ** 2


def _link(course, previous, following, grid, covered):
    route = RouteBuilder((*previous.end, previous.yaw))
    path = course.path(previous.end, following.start)
    dx, dy = np.subtract(following.start, previous.end)
    distance = hypot(dx, dy)
    adjacent = bool(len(path) == 1 and previous.yaw != following.yaw
                    and .08 < abs(dy) <= 2 * course.robot.blade_radius_m
                    and distance <= .42)
    label = "sweep-turn" if adjacent else "sweep-transfer"
    course.connect(route, following.start, label, keep_cutting=adjacent)
    route.pivot(following.yaw, label + "-heading", adjacent)

    robot = course.robot
    seconds = 0.
    travelled = 0.
    for leg in route.segments:
        if leg.kind == "pivot":
            seconds += _axis_time(abs(leg.amount), robot.max_omega_radps, robot.max_alpha_radps2)
        else:
            seconds += _axis_time(leg.amount, robot.max_speed_mps, robot.max_accel_mps2)
            travelled += leg.amount
    if adjacent:
        cells = _capsule(grid, previous.end, following.start, robot.blade_radius_m) & grid.target_mask
        useful = np.count_nonzero(cells & ~covered) * grid.resolution_m ** 2
        repeated = np.count_nonzero(cells & covered) * grid.resolution_m ** 2
        cutting_rate = 2 * robot.blade_radius_m * robot.max_speed_mps
        seconds += (.25 * repeated - useful) / cutting_rate
        # A paired reversal retains the sweep direction across the next lane.
        seconds -= 2.
    elif route.segments:
        seconds += SPIN_DOWN_S + SPIN_UP_S
    return _Link(tuple(route.segments), travelled, seconds, adjacent)


def _sweep_order(course, spans, grid):
    """Search the ordered lane orientations by transfer and modeled re-cut cost."""
    passes = tuple(item for row in spans for item in
                   (row, _Pass(row.end, row.start, pi)))
    covered = np.logical_or.reduce([_capsule(grid, row.start, row.end, course.robot.blade_radius_m)
                                    for row in spans])
    links = {}
    for i, previous in enumerate(passes):
        if i == 1:
            continue
        for j, following in enumerate(passes[2:], start=2):
            if i // 2 != j // 2:
                try:
                    links[i, j] = _link(course, previous, following, grid, covered)
                except ValueError:
                    continue

    # Keep the least-cost paths across distinct remaining sets and headings.
    # Sweep times themselves are fixed because each feasible span is visited.
    pending = (1 << len(spans)) - 2
    beam = [(0., pending, (0,))]
    while beam[0][1]:
        next_paths = {}
        for cost, pending, order in beam:
            for following in range(2, len(passes)):
                bit = 1 << (following // 2)
                if pending & bit and (order[-1], following) in links:
                    remaining = pending ^ bit
                    next_cost = cost + links[order[-1], following].cost_s
                    candidate = (next_cost, remaining, (*order, following))
                    key = (remaining, following)
                    if key not in next_paths or candidate < next_paths[key]:
                        next_paths[key] = candidate
        beam = sorted(next_paths.values())[:96]
        if not beam:
            raise ValueError("parallel lanes cannot all be connected inside verified free space")
    return tuple(passes[i] for i in beam[0][2]), tuple(
        links[i, j] for i, j in zip(beam[0][2], beam[0][2][1:]))


def _turn_arc(previous, following, regions, spec):
    """Fit a single forward U-turn at a straight span's end."""
    direction = 1 if previous.yaw == 0. else -1
    end_x, end_y = previous.end
    start_x, start_y = following.start
    radius = abs(start_y - end_y) / 2
    delta = copysign(pi, direction * (start_y - end_y))
    arc = Segment("arc", delta, spec.robot.max_omega_radps, True, "sweep-turn-arc", radius)
    headland = direction * min(direction * end_x, direction * start_x)
    for retreat in np.arange(0., .121, .02):
        x = float(headland - direction * retreat)
        if max(abs(x - end_x), abs(x - start_x)) > .17:
            break
        if min(previous.length - abs(x - end_x), following.length - abs(x - start_x)) < .30:
            break
        motion = primitive_trace((x, end_y, previous.yaw), (arc,), spec.robot)
        clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions,
                                      spec.robot, spec.clearance_m, motion.cut_enabled)
        if clearance.safe:
            return (x, end_y), (x, start_y), arc
    return None


def plan_sweep(spec):
    """Return the dock departure and actor-independent parallel lawn sweep."""
    local = replace(spec, transform=(0., 0., 0.))
    lawn = lawn_spec(local)
    static_lawn = replace(lawn, actors=(), events=(),
                          regions=tuple(region for region in lawn.regions if region.kind != "trigger"))
    regions = resolve_regions(static_lawn)
    course = _Course(static_lawn)
    course.cut_inset = course.rotation_inset + .001

    route = RouteBuilder(local.initial_pose)
    route.hold(1.5, "docked")
    route.hold(.85, "wake")
    route.reverse(.40, "undock-reverse")
    route.pivot(0., "undock-turn")

    # The horizontal chassis can cross the west lawn edge before a pivot
    # would fit there. The first cut uses this earlier, straight-ahead entry.
    east_facing = course.normals[:, 0] > 1e-9
    support = (abs(course.normals[:, 0]) * course.robot.length_m
               + abs(course.normals[:, 1]) * course.robot.width_m) / 2
    entry_x = float(np.max((course.offset[east_facing] + support[east_facing]
                           + spec.clearance_m + .001
                           - course.normals[east_facing, 1] * route.y)
                          / course.normals[east_facing, 0]))
    route.go(entry_x, route.y, .23, False, "cut-entry")
    spans = _horizontal_spans(course, route.y)
    first = replace(spans[0], start=(entry_x, route.y))
    # The first span enters tangent from the apron, so its western end is
    # unavailable to the planner as a turn or a return target.
    grid = build_target_grid(regions, .02)
    ordered, connections = _sweep_order(course, (first, *spans[1:]), grid)
    ordered, connections = list(ordered), list(connections)
    for i, link in enumerate(connections):
        if link.adjacent:
            turn = _turn_arc(ordered[i], ordered[i + 1], regions, spec)
            if turn is not None:
                end, start, arc = turn
                connections[i] = replace(link, legs=(arc,), distance_m=arc.radius_m * pi)
                ordered[i] = replace(ordered[i], end=end)
                ordered[i + 1] = replace(ordered[i + 1], start=start)

    legs = list(route.segments)
    for index, work in enumerate(ordered):
        if index:
            legs.extend(connections[index - 1].legs)
        legs.append(Segment("line", work.length, .30, True, f"sweep-row-{index + 1:02d}"))
    return tuple(legs), {
        "first_cut_pose": (entry_x, route.y, 0.),
        "row_pitch_m":2 * course.robot.blade_radius_m - .004,
        "sweep_rows": len(ordered),
        "row_pairs_adjacent": sum(link.adjacent for link in connections),
        "sweep_cut_distance_m": float(sum(work.length for work in ordered)),
        "sweep_transfer_distance_m": sum(link.distance_m for link in connections),
        "sweep_blade_off_transfer_distance_m": sum(link.distance_m for link in connections
                                                    if not link.adjacent),
    }
