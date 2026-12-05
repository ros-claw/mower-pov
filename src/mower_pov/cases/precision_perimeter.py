"""Clearance-certified trimming for the U05 lawn and its mapped planter."""

from dataclasses import replace
from math import acos, atan2, hypot, sqrt

import numpy as np

from .boundary_geometry import minimum_clearance
from .coverage_v2 import swept_target_mask
from .efficient_edges import _contour, _lap, _outer_contour
from .enclosed_course import _pose
from .hero_motion import RouteBuilder, primitive_trace
from .irregular_routes import _Course, _transfer_time, boundary_edge_distances
from .product_routes import lawn_spec
from .regions import resolve_regions


_PLANTER_ID = "brick-raised-planter-island"
# Clearance above the parallel chassis minimum, around the octagon from south.
# The three-part curves let the chassis rotate gradually beside the long sides.
# Each corner specifies an entry (radius, angle), middle radius, and exit.
_EDGE_PAD_M = (.004900, .026981, .026981, .034975, .034975, .004037, .039366, .012129)
_EDGE_CORNERS = (
    (((2.52704, .233885),), .16448, ((7.28669, .141945),)),
    (((7.31801, .081530),), 1.02423, ((.0324, .048830),)),
    ((), .96778, ()),
    ((), .96716, ((.05611, .132371),)),
    ((), .68562, ()),
    ((), .68523, ((9.29747, .084825),)),
    (((9.28554, .090184),), .57864, ()),
    ((), .57959, ((2.52934, .167327),)),
)
_INNER_INSETS_M = (.368, .405, .445, .485, .525)


def _safe(motion, regions, spec):
    return minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe


def _tangent_start(course, outer, north, clearance_m):
    """Enter the north side blade-off with two arcs and keep the dock heading."""
    tangent = outer.outgoing[north]
    advance = course.tangents[north]
    inward = course.normals[north]
    end = outer.incoming[(north + 1) % len(outer.angles)]
    edge_inset = tangent @ inward - course.offset[north]
    offset = course.rotation_inset + .006 - edge_inset
    if offset <= 0:
        raise ValueError("the north tangent does not need an outward merge")
    pose = (*(tangent + .04 * advance + offset * inward), outer.angles[north])
    route = RouteBuilder(pose)
    first = .62
    half_length, half_width = course.robot.length_m / 2, course.robot.width_m / 2
    # Bound the loss from the rectangular body's rotation as the north edge
    # approaches tangency, leaving room for continuous clearance certification.
    pad = edge_inset - half_width - clearance_m - .0007
    second = (half_length ** 2 - pad ** 2) / (2 * pad) - half_width
    angle = acos(1 - offset / (first + second))
    route.arc(first, -angle, "precision-outer-entry-out")
    route.arc(second, angle, "precision-outer-entry-align")
    route.segments[:] = [replace(segment, blade_command=False) for segment in route.segments]
    start = (route.x, route.y)
    if (end - start) @ advance < .025:
        raise ValueError("the outward merge does not fit on the north tangent")
    _lap(route, outer, start, north, "precision-outer")
    return pose, tuple(route.segments)


def _outer_plan(course, regions, spec, grid):
    north = int(np.argmin(course.normals[:, 1]))
    base = spec.robot.width_m / 2 + spec.clearance_m
    with_tighter_edges = _contour(course, base + np.asarray(_EDGE_PAD_M), _EDGE_CORNERS)
    for contour in (with_tighter_edges, _outer_contour(course, spec)):
        try:
            pose, legs = _tangent_start(course, contour, north, spec.clearance_m)
        except ValueError:
            continue
        motion = primitive_trace(pose, legs, spec.robot)
        if _safe(motion, regions, spec):
            return pose, legs, swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    raise ValueError("no certified outer contour fits the cutting lawn")


def _clear_stage(course, point):
    return not any(np.all(lower < point) and np.all(point < upper)
                   for lower, upper in course.keepouts)


def _planter_route(course, pose, lower, upper, inset, start, direction):
    box_low, box_high = lower - inset, upper + inset
    corners = np.array((box_low, (box_high[0], box_low[1]), box_high,
                        (box_low[0], box_high[1])))
    sides = ("south", "east", "north", "west")
    order = (start + np.arange(5) * direction) % 4
    depart = corners[order[1]] - corners[start]
    arrive = corners[start] - corners[order[-2]]
    stage_dist = course.rotation_inset + .006 - inset
    enter = corners[start] - stage_dist * depart / np.linalg.norm(depart)
    leave = corners[start] + stage_dist * arrive / np.linalg.norm(arrive)
    if not (_clear_stage(course, enter) and _clear_stage(course, leave)):
        raise ValueError("the planter trim needs clear staging points")
    route = RouteBuilder(pose)
    course.connect(route, enter, "precision-planter-entry")
    route.go(*corners[start], .25, False, "precision-planter-approach")
    for begin, end in zip(order[:-1], order[1:], strict=True):
        delta = corners[end] - corners[begin]
        side = sides[begin if direction == 1 else end]
        route.pivot(atan2(delta[1], delta[0]), f"precision-planter-{side}-turn", True)
        route.go(*corners[end], .30, True, f"precision-planter-{side}-cut")
    route.go(*leave, .25, False, "precision-planter-exit")
    return tuple(route.segments)


def _planter_bounds(regions):
    planter = next((shape for shape in regions.regions
                    if shape.id == _PLANTER_ID and shape.kind == "solid"), None)
    if planter is None:
        return None
    vertices = np.asarray(planter.polygon_xy_m)
    return vertices.min(axis=0), vertices.max(axis=0)


def _distance_to_box(grid, lower, upper):
    dx = np.maximum(lower[0] - grid.x_m, grid.x_m - upper[0]).clip(min=0.)
    dy = np.maximum(lower[1] - grid.y_m, grid.y_m - upper[1]).clip(min=0.)
    return np.hypot(dx, dy[:, None])


def _planter_plan(course, regions, spec, pose, grid, covered):
    bounds = _planter_bounds(regions)
    if bounds is None:
        return (), pose, covered
    lower, upper = bounds
    robot = spec.robot
    # At the square's corner a pivot can point a chassis corner at the planter.
    inset = max(robot.width_m / 2 + spec.clearance_m + .002,
                (hypot(robot.length_m, robot.width_m) / 2 + spec.clearance_m + .002) / sqrt(2))
    distance = _distance_to_box(grid, lower, upper)
    near = (distance >= inset - robot.blade_radius_m) & (distance <= inset + .035)
    remainder = grid.target_mask & ~covered & near
    if np.count_nonzero(remainder) * grid.resolution_m ** 2 < .018:
        return (), pose, covered

    options = []
    for start in range(4):
        for direction in (1, -1):
            try:
                legs = _planter_route(course, pose, lower, upper, inset, start, direction)
            except ValueError:
                continue
            motion = primitive_trace(pose, legs, robot)
            options.append((motion.time_s[-1], legs, motion))
    for _, legs, motion in sorted(options, key=lambda row: row[0]):
        if _safe(motion, regions, spec):
            cells = swept_target_mask(motion, grid, robot.blade_radius_m)
            if np.count_nonzero(cells & remainder) * grid.resolution_m ** 2 >= .018:
                return legs, _pose(motion), covered | cells
    raise ValueError("no certified trim reaches all four sides of the mapped planter")


def _span(course, edge, inset):
    """Clip a tangent line to the rotation-safe portions of the lawn."""
    direction = course.tangents[edge]
    origin = (course.offset[edge] + inset) * course.normals[edge]
    delta = course.normals @ direction
    limit = course.offset + course.rotation_inset - course.normals @ origin
    positive, negative = delta > 1e-10, delta < -1e-10
    if np.any(limit[~(positive | negative)] > 1e-9):
        return None
    start = np.max(limit[positive] / delta[positive]) + .002
    stop = np.min(limit[negative] / delta[negative]) - .002
    return (origin, direction, start, stop) if stop > start else None


def _straight_windows(course, origin, direction, start, stop):
    """Remove along-track spans where a straight chassis sweep could enter a solid."""
    normal = direction[::-1] * (-1, 1)
    clearance = course.side_clearance - course.robot.width_m / 2 - .002
    width = course.robot.width_m / 2 + clearance
    length = course.robot.length_m / 2 + clearance
    blocked = []
    for low, high in course.obstacles:
        corners = np.array((low, (high[0], low[1]), high, (low[0], high[1]))) - origin
        lateral = corners @ normal
        if lateral.min() - width < 0. < lateral.max() + width:
            axial = corners @ direction
            blocked.append((axial.min() - length, axial.max() + length))
    for low, high in sorted(blocked):
        if start < low:
            yield start, min(stop, low)
        start = max(start, high)
        if start >= stop:
            return
    yield start, stop


def _strip_options(course, points, cell_area, radius, lanes, min_area):
    for edge, inset in lanes:
        span = _span(course, edge, inset)
        if span is None:
            continue
        origin, direction, start, stop = span
        relative = points - origin
        t = relative @ direction
        normal = np.abs(relative @ course.normals[edge])
        for low, high in _straight_windows(course, origin, direction, start, stop):
            valid = np.hypot(t - np.clip(t, low, high), normal) <= radius
            positions = np.sort(t[valid])
            # A hole longer than a blade diameter merits a separate candidate.
            for patch in np.split(positions, np.flatnonzero(np.diff(positions) > 2 * radius) + 1):
                area = len(patch) * cell_area
                if area < min_area:
                    continue
                a, b = np.clip((patch[0] - .025, patch[-1] + .025), low, high)
                if b - a >= .08:
                    yield edge, area, origin + a * direction, origin + b * direction


def _strip_stage(course, point, direction):
    """Extend the tangent past any turning keepout before changing heading."""
    positive, negative = direction > 1e-10, direction < -1e-10
    advancing = positive | negative
    for lower, upper in course.keepouts:
        if np.all(lower < point) and np.all(point < upper):
            limit = np.where(positive, upper, lower)
            travel = np.min((limit[advancing] - point[advancing]) / direction[advancing])
            point = point + (travel + .003) * direction
    if _clear_stage(course, point) and np.all(point @ course.normals.T >= course.offset + course.rotation_inset):
        return point
    return None


def _repair_plan(course, regions, spec, pose, grid, remaining, lanes, prefix, min_area, min_gain_per_s):
    radius = spec.robot.blade_radius_m
    cell_area = grid.resolution_m ** 2
    chosen = []
    pass_number = 1
    while np.any(remaining):
        row, col = np.nonzero(remaining)
        points = np.column_stack((grid.x_m[col], grid.y_m[row]))
        options = []
        for edge, area, low, high in _strip_options(course, points, cell_area, radius, lanes, min_area):
            tangent = course.tangents[edge]
            past_low = _strip_stage(course, low, -tangent)
            past_high = _strip_stage(course, high, tangent)
            if past_low is None or past_high is None:
                continue
            for entry, start, end, exit in ((past_low, low, high, past_high), (past_high, high, low, past_low)):
                heading = atan2(end[1] - start[1], end[0] - start[0])
                try:
                    travel = _transfer_time(course, pose, (*entry, heading))
                except ValueError:
                    continue
                work = np.linalg.norm(exit - entry) / .30 + 2.
                if area / (travel + work) >= min_gain_per_s:
                    options.append((area / (travel + work), edge, entry, start, end, exit))
        for _, edge, entry, start, end, exit in sorted(options, key=lambda row: row[0], reverse=True):
            label = f"{prefix}-{edge + 1:02d}-{pass_number:02d}"
            route = RouteBuilder(pose)
            course.connect(route, entry, label + "-entry")
            route.go(*start, .30, False, label + "-approach")
            route.go(*end, .30, True, label + "-cut")
            route.go(*exit, .30, False, label + "-exit")
            motion = primitive_trace(pose, route.segments, spec.robot)
            new = swept_target_mask(motion, grid, radius) & remaining
            gain = np.count_nonzero(new) * cell_area
            if gain >= min_area and gain / motion.time_s[-1] >= min_gain_per_s and _safe(motion, regions, spec):
                remaining &= ~new
                pose = _pose(motion)
                chosen.extend(route.segments)
                pass_number += 1
                break
        else:
            break
    return tuple(chosen), pose


def _planning_inputs(spec, grid, covered):
    if covered.shape != grid.target_mask.shape or covered.dtype != bool or np.any(covered & ~grid.target_mask):
        raise ValueError("perimeter planning needs a covered mask on the turf grid")
    spec = lawn_spec(spec)
    return spec, resolve_regions(spec), _Course(spec)


def plan_infield_repair(spec, pose, grid, covered):
    """Repair productive missing interior row spans before finishing either perimeter."""
    spec, regions, course = _planning_inputs(spec, grid, covered)
    band = boundary_edge_distances(regions, grid).min(axis=0)
    remaining = grid.target_mask & ~covered & (band >= .58)
    planter = _planter_bounds(regions)
    if planter is not None:
        remaining &= _distance_to_box(grid, *planter) > .32
    lanes = []
    for axis in (0, 1):
        edge = int(np.argmax(course.normals[:, axis]))
        inward = course.points @ course.normals[edge] - course.offset[edge]
        lanes.extend((edge, inset) for inset in np.arange(.53, inward.max() - .47, .055))
    legs, _ = _repair_plan(course, regions, spec, pose, grid, remaining, lanes,
                           "precision-recovery", .025, .004)
    return legs


def plan_precision_work(spec, pose, grid, covered):
    """Return mapped planter trim, worthwhile boundary strips, and the outer lap."""
    spec, regions, course = _planning_inputs(spec, grid, covered)
    stage, orbit, outside = _outer_plan(course, regions, spec, grid)
    planter, pose, covered = _planter_plan(course, regions, spec, pose, grid, covered.copy())
    band = boundary_edge_distances(regions, grid).min(axis=0)
    remaining = grid.target_mask & ~(covered | outside) & (band >= .245) & (band < .64)
    lanes = tuple((edge, inset) for edge in range(len(course.normals)) for inset in _INNER_INSETS_M)
    inner, pose = _repair_plan(course, regions, spec, pose, grid, remaining, lanes,
                               "precision-inner", .018, .003)
    route = RouteBuilder(pose)
    course.connect(route, stage[:2], "precision-outer-entry-transit")
    route.pivot(stage[2], "precision-outer-entry-heading")
    outer = tuple(route.segments) + orbit
    if not _safe(primitive_trace(pose, outer, spec.robot), regions, spec):
        raise ValueError("no certified connection to the outer contour")
    return planter, inner, outer
