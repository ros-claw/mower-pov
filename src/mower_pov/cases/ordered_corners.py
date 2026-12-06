"""Short, clearance-checked cuts for pockets missed by a rounded perimeter."""

from math import atan2, pi

import numpy as np

from .coverage_v2 import swept_target_mask
from .enclosed_course import _pose
from .hero_motion import RouteBuilder, primitive_trace
from .irregular_routes import _transfer_time
from .precision_perimeter import _safe


_MIN_GAIN_M2 = .024


def _approaches(course, spec, points, cell_area):
    robot = spec.robot
    wall = course.offset
    normals = course.normals
    pivot_limit = wall + course.rotation_inset + .003
    directions = np.column_stack((np.cos(np.arange(144)*pi/72),
                                  np.sin(np.arange(144)*pi/72)))
    across = directions[:, ::-1] * [-1, 1]
    support = (abs(directions @ normals.T)*robot.length_m/2
               + abs(across @ normals.T)*robot.width_m/2)
    travel = -directions @ normals.T
    required = wall + support + spec.clearance_m + .0009
    for corner, vertex in enumerate(course.points):
        neighboring = [(corner - 1) % len(normals), corner]
        inverse = np.linalg.inv(normals[neighboring])
        endpoints = required[:, neighboring] @ inverse.T
        nearby = points[np.linalg.norm(points - vertex, axis=1) < .94]
        choices = []
        for end, direction, lateral, slide, limit in zip(
            endpoints, directions, across, travel, required, strict=True,
        ):
            if np.any(end @ normals.T < limit - 1e-9):
                continue
            needed = pivot_limit - end @ normals.T
            advancing = slide > 1e-9
            if np.any(needed[~advancing] > 0.):
                continue
            retreat = max(.14, float(np.max(needed[advancing]/slide[advancing], initial=0.)))
            if retreat > .58:
                continue
            start = end - retreat*direction
            if np.any(start @ normals.T < pivot_limit - 1e-9):
                continue
            longitudinal = (end - nearby) @ direction
            distance = np.hypot(longitudinal - np.clip(longitudinal, 0., retreat),
                                (end - nearby) @ lateral)
            gain = np.count_nonzero(distance <= robot.blade_radius_m)*cell_area
            if gain >= _MIN_GAIN_M2:
                choices.append((gain, start, end, atan2(direction[1], direction[0])))
        yield from sorted(choices, key=lambda row: row[0], reverse=True)[:12]


def plan_corner_patches(course, regions, spec, pose, grid, remaining, stage, needed_area_m2):
    """Visit only worthwhile corner pockets, while charging travel to the outer lap."""
    if needed_area_m2 <= 0.:
        return (), pose
    cell_area = grid.resolution_m ** 2
    picked = []
    while needed_area_m2 > 0.:
        row, col = np.nonzero(remaining)
        points = np.column_stack((grid.x_m[col], grid.y_m[row]))
        try:
            direct = _transfer_time(course, pose, stage)
        except ValueError:
            break
        ranked = []
        for gain, start, end, yaw in _approaches(course, spec, points, cell_area):
            try:
                entry = _transfer_time(course, pose, (*start, yaw))
                tail = _transfer_time(course, (*start, yaw), stage)
            except ValueError:
                continue
            length = np.linalg.norm(end - start)
            cost = max(4., entry + tail - direct + length*(1/.22 + 1/.12) + 2.5)
            ranked.append((min(needed_area_m2, gain)/cost, start, end, yaw))
        for _, start, end, yaw in sorted(ranked, key=lambda row: row[0], reverse=True):
            route = RouteBuilder(pose)
            label = "precision-inner-corner"
            try:
                course.connect(route, start, label + "-entry")
            except ValueError:
                continue
            route.pivot(yaw, label + "-align")
            route.go(*end, .22, True, label + "-cut")
            route.reverse(np.linalg.norm(end - start), label + "-retreat")
            motion = primitive_trace(pose, route.segments, spec.robot)
            cut = swept_target_mask(motion, grid, spec.robot.blade_radius_m) & remaining
            gain = np.count_nonzero(cut)*cell_area
            if gain >= _MIN_GAIN_M2 and _safe(motion, regions, spec):
                picked.extend(route.segments)
                remaining = remaining & ~cut
                needed_area_m2 -= gain
                pose = _pose(motion)
                break
        else:
            break
    return tuple(picked), pose
