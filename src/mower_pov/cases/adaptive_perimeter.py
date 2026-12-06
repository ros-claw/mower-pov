"""Measured close-edge passes with clearance for a persistent interior obstruction."""

from dataclasses import replace
from math import acos, atan2, cos, pi

import numpy as np

from .coverage_v2 import swept_target_mask
from .efficient_edges import _contour, _lap
from .enclosed_course import _pose
from .hero_motion import RouteBuilder, primitive_trace
from .irregular_routes import _transfer_time, boundary_edge_distances
from .precision_perimeter import (
    _INNER_INSETS_M,
    _outer_plan,
    _planter_plan,
    _planning_inputs,
    _repair_plan,
    _safe,
    _strip_options,
    _strip_stage,
)


# Tangent pads and corner curves around the same eight-sided lawn, starting
# on the south wall. The wider shoulders keep the chassis clear while moving
# between the short east tangents and the tighter north and south edges.
_PAD_M = (.00213045, .02094790, .02279340, .01865480, .02133834, .00201613, .03504652, .00699953)
_CORNERS = (
    (((4.554799, .10939181), (.869060, .29157782)), .090667,
     ((1.374291, .28770462), (18.374862, .04590227))),
    (((18.380619, .03053536), (3.389571, .09218624), (.924920, .15258741)), 1.304289, ()),
    (((1.304296, .21320814), (.667422, .13319040)), 1.177449, ()),
    ((), 1.177398, ((.730524, .14067130), (1.736878, .13144673), (.0169, .05084789))),
    (((1.497361, .24431240),), .368104, ((1.275536, .26145627),)),
    (((1.275596, .22794436),), .567493, ((2.270487, .14156769), (19.714364, .03551310))),
    (((19.714093, .03551971), (2.269905, .16348105)), .395681, ((.675944, .32822597),)),
    ((), .675121, ((1.605450, .10950773), (4.555360, .08472772))),
)


def _close_orbit(course, regions, spec, grid):
    """Join the tighter north tangent without turning the chassis into the edge."""
    north = int(np.argmin(course.normals[:, 1]))
    half_width = spec.robot.width_m / 2
    half_length = spec.robot.length_m / 2
    insets = half_width + spec.clearance_m + np.asarray(_PAD_M)
    try:
        contour = _contour(course, insets, _CORNERS)
        inward = course.normals[north]
        direction = course.tangents[north]
        depth = course.rotation_inset + .0021
        offset = depth - insets[north]
        stage = contour.outgoing[north] - .25 * direction + offset * inward
        pose = (*stage, contour.angles[north])
        first, middle, shoulder = .40, 2.50, .04
        # A long last arc eliminates the clearance loss as the rectangle aligns.
        pad = _PAD_M[north] - .00032
        last = (half_length ** 2 - pad ** 2) / (2 * pad) - half_width
        turn = acos((first + middle * cos(shoulder) + last * (1 - cos(shoulder)) - offset)
                    / (first + middle))
        route = RouteBuilder(pose)
        route.arc(first, -turn, "precision-outer-entry-away")
        route.arc(middle, turn - shoulder, "precision-outer-entry-merge")
        route.arc(last, shoulder, "precision-outer-entry-align")
        route.segments[:] = [replace(leg, blade_command=False) for leg in route.segments]
        _lap(route, contour, (route.x, route.y), north, "precision-outer")
        # The ordinary dock merge needs more clearance to start turning. Move
        # inward after the measured lap closes, with the blade stopped.
        follow = .62
        exit_turn = acos(1 - .009 / (last + follow))
        route.arc(last, exit_turn, "precision-outer-exit-inward")
        route.arc(follow, -exit_turn, "precision-outer-exit-align")
        route.segments[-2:] = [replace(leg, blade_command=False) for leg in route.segments[-2:]]
    except ValueError:
        return _outer_plan(course, regions, spec, grid)
    motion = primitive_trace(pose, route.segments, spec.robot)
    if _safe(motion, regions, spec):
        return pose, tuple(route.segments), swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    return _outer_plan(course, regions, spec, grid)


def _east_stages(course, point, direction, inward, entering):
    """Find rotation-safe staging, with an arc onto the tangent if needed."""
    away = -direction if entering else direction
    straight = _strip_stage(course, point, away)
    if straight is not None:
        yield straight, straight, 0.
    for radius in (.16, .20, .24, .28, .34, .40):
        displacement = radius * (inward + away)
        stage = _strip_stage(course, point + displacement, away)
        if stage is not None:
            yield stage, stage - displacement, radius


def _east_repair(course, regions, spec, pose, grid, remaining):
    """Recover the narrow strip beyond a detected obstacle from the lawn tangent."""
    edge = int(np.argmin(course.normals[:, 0]))
    tangent = course.tangents[edge]
    inward = course.normals[edge]
    radius = spec.robot.blade_radius_m
    cell_area = grid.resolution_m ** 2
    lanes = tuple((edge, inset) for inset in np.arange(.47, .706, .012))
    selected = []
    pass_number = 1
    while np.count_nonzero(remaining) * cell_area >= .025:
        row, col = np.nonzero(remaining)
        points = np.column_stack((grid.x_m[col], grid.y_m[row]))
        choices = []
        for _, gain, lower, upper in _strip_options(course, points, cell_area, radius, lanes, .025):
            for start, stop, direction in ((lower, upper, tangent), (upper, lower, -tangent)):
                entries = tuple(_east_stages(course, start, direction, inward, True))
                exits = tuple(_east_stages(course, stop, direction, inward, False))
                yaw = atan2(direction[1], direction[0])
                outward = atan2(-inward[1], -inward[0])
                for entry, align, first in entries:
                    try:
                        travel = _transfer_time(course, pose, (*entry, outward if first else yaw))
                    except ValueError:
                        continue
                    for _, leave_align, last in exits:
                        translation = np.linalg.norm(leave_align - align)
                        distance = translation + (first + last) * pi / 2
                        rate = gain / (travel + distance / .28 + 2.)
                        if rate >= .003:
                            choices.append((rate, start, stop, entry, first, leave_align, last, outward))
        for _, start, stop, entry, first, leave, last, outward in sorted(
            choices, key=lambda candidate: candidate[0], reverse=True,
        ):
            route = RouteBuilder(pose)
            label = f"precision-inner-east-{pass_number:02d}"
            course.connect(route, entry, label + "-entry")
            direction = stop - start
            turn = np.sign(np.linalg.det(np.array((-inward, direction)))) * pi / 2
            if first:
                route.pivot(outward, label + "-entry-heading")
                route.arc(first, turn, label + "-entry-arc")
                route.segments[-1] = replace(route.segments[-1], blade_command=False)
            route.go(*start, .28, False, label + "-approach")
            route.go(*stop, .28, True, label + "-cut")
            route.go(*leave, .28, False, label + "-exit")
            if last:
                route.arc(last, turn, label + "-exit-arc")
                route.segments[-1] = replace(route.segments[-1], blade_command=False)
            motion = primitive_trace(pose, route.segments, spec.robot)
            new = swept_target_mask(motion, grid, radius) & remaining
            gain = np.count_nonzero(new) * cell_area
            if gain >= .025 and gain / motion.time_s[-1] >= .003 and _safe(motion, regions, spec):
                selected.extend(route.segments)
                remaining &= ~new
                pose = _pose(motion)
                pass_number += 1
                break
        else:
            break
    return tuple(selected), pose


def plan_adaptive_perimeter(spec, pose, grid, covered):
    """Return mapped planter, selective inner repairs, and a closed outer cut."""
    spec, regions, course = _planning_inputs(spec, grid, covered)
    stage, orbit, outside = _close_orbit(course, regions, spec, grid)
    planter, pose, covered = _planter_plan(course, regions, spec, pose, grid, covered)
    distances = boundary_edge_distances(regions, grid)
    band = distances.min(axis=0)
    east = int(np.argmin(course.normals[:, 0]))
    remaining = grid.target_mask & ~(covered | outside)
    east_deficit = remaining & (distances[east] >= .245) & (distances[east] <= .72)
    side_repair, east_finish = _east_repair(course, regions, spec, pose, grid, east_deficit)
    if side_repair:
        motion = primitive_trace(pose, side_repair, spec.robot)
        remaining &= ~swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    lanes = tuple((edge, inset) for edge in range(len(course.normals)) for inset in _INNER_INSETS_M)
    repairs, finish = _repair_plan(course, regions, spec, east_finish, grid,
                                   remaining & (band >= .245) & (band < .64),
                                   lanes, "precision-inner", .018, .003)
    route = RouteBuilder(finish)
    course.connect(route, stage[:2], "precision-outer-entry-transit")
    route.pivot(stage[2], "precision-outer-entry-heading")
    outer = tuple(route.segments) + orbit
    if not _safe(primitive_trace(finish, outer, spec.robot), regions, spec):
        raise ValueError("no certified connection to the adaptive outer contour")
    return planter, (*side_repair, *repairs), outer


def plan_crossyard_repair(spec, pose, grid, covered):
    """Find a productive horizontal lane across the lower infield before planter work."""
    spec, regions, course = _planning_inputs(spec, grid, covered)
    south = int(np.argmax(course.normals[:, 1]))
    east = int(np.argmin(course.normals[:, 0]))
    distances = boundary_edge_distances(regions, grid)
    remaining = grid.target_mask & ~covered & (distances[east] < 2.25)
    remaining &= (distances[south] >= .76) & (distances[south] <= 1.07)
    lanes = tuple((south, inset) for inset in np.arange(.890, .926, .007))
    legs, _ = _repair_plan(course, regions, spec, pose, grid, remaining, lanes,
                           "precision-recovery-crossyard", .025, .004)
    return legs
