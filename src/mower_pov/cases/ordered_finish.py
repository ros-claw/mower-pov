"""Productive residual work, one perimeter pass, and an orderly docking exit."""

from dataclasses import replace
from math import acos, atan2, cos, pi, sin, sqrt

import numpy as np

from .adaptive_perimeter import _CORNERS, _PAD_M, _close_orbit
from .coverage_v2 import swept_target_mask
from .efficient_edges import _contour, _lap
from .efficient_product import _return_to_dock
from .enclosed_course import _pose
from .hero_motion import RouteBuilder, primitive_trace
from .irregular_routes import _transfer_time, boundary_edge_distances
from .ordered_corners import plan_corner_patches
from .precision_perimeter import (
    _distance_to_box,
    _planter_bounds,
    _planning_inputs,
    _safe,
    _strip_options,
    _strip_stage,
)
from .product_dock import FULL_STOP_REVEAL_DELAY_S, LATCH_OFFSET_M, REVEAL_S
from .regions import resolve_regions
from .structured_sweep import _SweepCourse


def _arcs_without_cutting(route, parts):
    for radius, turn, label in parts:
        route.arc(radius, turn, label)
        route.segments[-1] = replace(route.segments[-1], blade_command=False)


def _southern_orbit(course, regions, lawn, spec, grid):
    """Close eastbound on the south edge, with a direct blade-off dock bend."""
    south = int(np.argmax(course.normals[:, 1]))
    half_length = spec.robot.length_m / 2
    half_width = spec.robot.width_m / 2
    inset = half_width + spec.clearance_m + np.asarray(_PAD_M)
    contour = _contour(course, inset, _CORNERS)
    offset = course.rotation_inset + .002 - inset[south]
    stage = (contour.outgoing[south] - .45 * course.tangents[south]
             + offset * course.normals[south])
    start = (*stage, contour.angles[south])
    pad = _PAD_M[south] - .00032
    lead = (half_length ** 2 - pad ** 2) / (2 * pad) - half_width
    first, middle, shoulder = .40, 2.50, .04
    angle = acos((first + middle * cos(shoulder) + lead * (1 - cos(shoulder)) - offset)
                 / (first + middle))
    orbit = RouteBuilder(start)
    _arcs_without_cutting(orbit, ((first, -angle, "precision-outer-entry-away"),
                                (middle, angle - shoulder, "precision-outer-entry-merge"),
                                (lead, shoulder, "precision-outer-entry-align")))
    _lap(orbit, contour, (orbit.x, orbit.y), south, "precision-outer")
    motion = primitive_trace(start, orbit.segments, spec.robot)
    if not _safe(motion, regions, lawn):
        raise ValueError("no certified south entry to the edge pass")
    finish = _pose(motion)
    dock = RouteBuilder(finish)
    bend = .30
    _arcs_without_cutting(dock, ((lead, shoulder, "return-merge-in"),
                               (middle, bend - shoulder, "return-merge-shoulder")))
    dock_x, dock_y, _ = spec.initial_pose
    final_radius = (dock_y - dock.y) / (1 + cos(bend))
    _arcs_without_cutting(dock, ((final_radius, pi - bend, "return-merge-align"),))
    dock.go(dock_x + LATCH_OFFSET_M, dock_y, .23, False, "dock-approach")
    dock.go(dock_x, dock_y, .085, False, "dock-forward")
    dock.hold(FULL_STOP_REVEAL_DELAY_S + REVEAL_S + .35, "charging-idle")
    returning = primitive_trace(finish, dock.segments, spec.robot)
    if not _safe(returning, resolve_regions(spec), spec):
        raise ValueError("no certified south exit to the charging apron")
    outside = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    return start, tuple(orbit.segments), outside, tuple(dock.segments)


def _finish_options(course, regions, lawn, spec, grid):
    try:
        yield _southern_orbit(course, regions, lawn, spec, grid)
    except ValueError:
        pass
    try:
        stage, orbit, cut = _close_orbit(course, regions, lawn, grid)
        stop = _pose(primitive_trace(stage, orbit, spec.robot))
        yield stage, orbit, cut, _return_to_dock(spec, stop)
    except ValueError:
        pass


def _rounded_planter_route(course, pose, bounds, inset, start, sense):
    lower, upper = bounds
    corners = np.array((lower, (upper[0], lower[1]), upper, (lower[0], upper[1])))
    sides = ("south", "east", "north", "west")
    order = (start + sense * np.arange(5)) % 4
    route = RouteBuilder(pose)
    for index, (a, b) in enumerate(zip(order[:-1], order[1:], strict=True)):
        direction = corners[b] - corners[a]
        direction /= np.linalg.norm(direction)
        outward = sense * direction[::-1] * (1, -1)
        side = sides[a if sense == 1 else b]
        if index == 0:
            tangent = corners[a] + inset * outward
            entry = tangent - (course.rotation_inset + .005) * direction
            course.connect(route, entry, "precision-planter-entry")
            route.go(*tangent, .25, False, "precision-planter-approach")
        route.go(*(corners[b] + inset * outward), .30, True, f"precision-planter-{side}-cut")
        # The tangent rectangle stays outside the corner's radial support line.
        # Transition out on the last tangent once the cutter covers the join.
        turn = pi / 2 if index < 3 else pi / 3
        route.arc(inset, sense * turn, f"precision-planter-{side}-corner")
    heading = np.array((cos(route.yaw), sin(route.yaw)))
    leave = _turn_stage(course, np.array((route.x, route.y)), heading)
    if leave is None:
        raise ValueError("no tangent exit from the rounded planter turn")
    route.go(*leave, .25, False, "precision-planter-exit")
    return tuple(route.segments)


def _planter_work(course, regions, spec, pose, grid, remaining, stage):
    bounds = _planter_bounds(regions)
    if bounds is None:
        return (), pose, np.zeros_like(remaining)
    robot = spec.robot
    inset = robot.width_m / 2 + spec.clearance_m + .001
    distance = _distance_to_box(grid, *bounds)
    nearby = remaining & (distance <= inset + .045)
    cell_area = grid.resolution_m ** 2
    best = None
    if np.count_nonzero(nearby) * cell_area >= .013:
        for start in range(4):
            for direction in (1, -1):
                try:
                    legs = _rounded_planter_route(course, pose, bounds, inset, start, direction)
                    motion = primitive_trace(pose, legs, robot)
                    onward = _transfer_time(course, _pose(motion), stage)
                except ValueError:
                    continue
                cut = swept_target_mask(motion, grid, robot.blade_radius_m)
                gain = np.count_nonzero(cut & nearby) * cell_area
                key = (gain / (motion.time_s[-1] + onward), gain)
                if gain >= .013 and (best is None or key > best[0]) and _safe(motion, regions, spec):
                    approach = next(part for part in motion.segments if part.label == "precision-planter-approach")
                    index = int(np.searchsorted(motion.time_s, approach.start_s - 1e-9))
                    best = key, legs, _pose(motion, index), cut
    return best[1:] if best is not None else ((), pose, np.zeros_like(remaining))


def _turn_stage(course, point, direction):
    """Retain the measured circular turning envelope while extending the tangent."""
    stage = _strip_stage(course, point, direction)
    if stage is None or course.circle is None:
        return stage
    center, radius, _ = course.circle
    relative = stage - center
    required = radius + course.rotation_inset
    if relative @ relative >= required ** 2:
        return stage
    projection = relative @ direction
    advance = -projection + sqrt(projection ** 2 + required ** 2 - relative @ relative) + .003
    return _strip_stage(course, stage + advance * direction, direction)


def _leave_for_transfer(course, regions, lawn, pose, stage):
    """Leave a safe tangent before requesting a turn through the route graph."""
    def can_turn(at):
        if np.any(np.asarray(at[:2]) @ course.normals.T < course.offset + course.rotation_inset):
            return False
        try:
            course.path(at[:2], stage[:2])
        except ValueError:
            return False
        return True

    if can_turn(pose):
        return (), pose
    for distance in (.04, .08, .12, .17, .23, .31):
        for reverse in (False, True):
            route = RouteBuilder(pose)
            if reverse:
                route.reverse(distance, "precision-recovery-ordered-exit")
            else:
                route.go(pose[0] + distance * cos(pose[2]), pose[1] + distance * sin(pose[2]),
                         .20, False, "precision-recovery-ordered-exit")
            finish = (route.x, route.y, route.yaw)
            if can_turn(finish) and _safe(primitive_trace(pose, route.segments, lawn.robot), regions, lawn):
                return tuple(route.segments), finish
    raise ValueError("no straight blade-off exit from the finishing row")


def _charged_repair(course, regions, spec, pose, grid, remaining, lanes, onward, label):
    """Charge each new cut for its added travel to the next required stage."""
    selected = []
    radius = spec.robot.blade_radius_m
    cell_area = grid.resolution_m ** 2
    while np.count_nonzero(remaining) * cell_area >= .027:
        row, col = np.nonzero(remaining)
        points = np.column_stack((grid.x_m[col], grid.y_m[row]))
        try:
            direct_time = _transfer_time(course, pose, onward)
        except ValueError:
            break
        options = []
        for edge, gain, lower, upper in _strip_options(course, points, cell_area, radius, lanes, .027):
            direction = course.tangents[edge]
            low = _turn_stage(course, lower, -direction)
            high = _turn_stage(course, upper, direction)
            if low is None or high is None:
                continue
            for enter, start, stop, leave in ((low, lower, upper, high), (high, upper, lower, low)):
                delta = stop - start
                yaw = atan2(delta[1], delta[0])
                try:
                    travel = _transfer_time(course, pose, (*enter, yaw))
                    tail = _transfer_time(course, (*leave, yaw), onward)
                except ValueError:
                    continue
                work = np.linalg.norm(leave - enter) / .30 + 2.
                cost = max(4., travel + work + tail - direct_time)
                if gain / cost >= .004:
                    options.append((gain / cost, enter, start, stop, leave, tail))
        for _, enter, start, stop, leave, tail in sorted(options, key=lambda option: option[0], reverse=True):
            builder = RouteBuilder(pose)
            prefix = f"{label}-{len(selected) + 1:02d}"
            course.connect(builder, enter, prefix + "-entry")
            builder.go(*start, .28, False, prefix + "-approach")
            builder.go(*stop, .30, True, prefix + "-cut")
            builder.go(*leave, .28, False, prefix + "-exit")
            motion = primitive_trace(pose, builder.segments, spec.robot)
            cut = swept_target_mask(motion, grid, radius) & remaining
            gain = np.count_nonzero(cut) * cell_area
            charged = max(4., motion.time_s[-1] + tail - direct_time)
            if gain >= .027 and gain / charged >= .004 and _safe(motion, regions, spec):
                selected.extend(builder.segments)
                remaining &= ~cut
                pose = _pose(motion)
                break
        else:
            break
    return tuple(selected), pose


def _lanes(course):
    lanes = []
    for axis in (0, 1):
        side = int(np.argmax(course.normals[:, axis]))
        extent = (course.points @ course.normals[side]).max() - course.offset[side]
        lanes.extend((side, inset) for inset in np.arange(.37, extent - .37, .04))
    return tuple(lanes)


def plan_ordered_finish(spec, pose, grid, covered):
    """Return repair, planter, inner, closed perimeter, and docking primitives."""
    lawn, regions, square_course = _planning_inputs(spec, grid, covered)
    course = _SweepCourse(lawn)
    # Straight work uses the conservative AABB bounds, while turning links
    # retain the circumscribed disc from the observed occupancy map.
    course.obstacles = square_course.obstacles
    radius = spec.robot.blade_radius_m
    distances = boundary_edge_distances(regions, grid).min(axis=0)
    residual = grid.target_mask & ~covered
    lanes = _lanes(course)
    minimum = spec.min_coverage * np.count_nonzero(grid.target_mask)
    best = None
    for stage, orbit, outside, dock in _finish_options(course, regions, lawn, spec, grid):
        pending = residual & ~outside
        try:
            escape, ready = _leave_for_transfer(course, regions, lawn, pose, stage)
        except ValueError:
            continue
        planter, approach, projected = _planter_work(course, regions, lawn, ready, grid, pending, stage)
        repair, current = _charged_repair(course, regions, lawn, ready, grid,
                                          pending & ~projected & (distances >= .47), lanes,
                                          approach if planter else stage, "precision-recovery-ordered")
        used = swept_target_mask(primitive_trace(ready, repair, spec.robot), grid, radius)
        if repair:
            planter, _, projected = _planter_work(course, regions, lawn, current, grid, pending & ~used, stage)
        after_planter = _pose(primitive_trace(current, planter, spec.robot))
        inner, after_inner = _charged_repair(course, regions, lawn, after_planter, grid,
                                             pending & ~(used | projected) & (distances < .55), lanes,
                                             stage, "precision-inner-ordered")
        inner_cut = swept_target_mask(primitive_trace(after_planter, inner, spec.robot), grid, radius)
        predicted = covered | outside | used | projected | inner_cut
        needed = (minimum - np.count_nonzero(predicted)) * grid.resolution_m ** 2
        if needed > 0.:
            corners, after_inner = plan_corner_patches(course, regions, lawn, after_inner, grid,
                                                       grid.target_mask & ~predicted, stage, needed)
            inner = (*inner, *corners)
        repair = (*escape, *repair)
        route = RouteBuilder(after_inner)
        try:
            course.connect(route, stage[:2], "precision-outer-entry-transit")
            route.pivot(stage[2], "precision-outer-entry-heading")
            outer = tuple(route.segments) + orbit
            work = primitive_trace(pose, (*repair, *planter, *inner, *outer), spec.robot)
            if not _safe(work, regions, lawn):
                continue
            returning = primitive_trace(_pose(work), dock, spec.robot)
        except ValueError:
            continue
        cut = swept_target_mask(work, grid, radius)
        final = np.count_nonzero(covered | cut)
        elapsed = work.time_s[-1] + returning.time_s[-1]
        coverage_gap = max(0., minimum - final)
        planter_gain = np.count_nonzero(projected & ~(covered | used)) * grid.resolution_m ** 2
        trim_missing = planter_gain <= .015
        key = (bool(coverage_gap) or trim_missing, coverage_gap, trim_missing, elapsed)
        if best is None or key < best[0]:
            best = key, (repair, planter, inner, outer, dock)
    if best is None:
        raise ValueError("no ordered finish reaches a certified perimeter and charging route")
    return best[1]
