"""Two blade-on laps with clearance-preserving turns around the U04 lawn."""

from dataclasses import dataclass, replace
from math import acos, pi, radians

import numpy as np

from .boundary_geometry import minimum_clearance
from .coverage_v2 import swept_target_mask
from .hero_motion import RouteBuilder, primitive_trace
from .irregular_routes import _Course
from .product_routes import lawn_spec
from .regions import resolve_regions


# Measured from the minimum parallel chassis inset, beginning at the south
# side and following the octagon counter-clockwise. A narrow inset needs a
# wide turn at tangency before the tighter middle of the corner can begin.
_OUTER_PAD_M = (.0058, .029, .031, .030, .030, .0058, .039, .0175)
_INNER_INSETS_M = (.395, .420, .448, .474)
_INNER_REFERENCE_INSET_M = .420
_INNER_REFERENCE_RADIUS_M = .47


@dataclass(frozen=True)
class _Contour:
    incoming: np.ndarray
    outgoing: np.ndarray
    angles: np.ndarray
    arcs: tuple[tuple[tuple[float, float], ...], ...]


def _contour(course, insets, corner_arcs):
    angles = np.arctan2(course.tangents[:, 1], course.tangents[:, 0])
    turns = (angles - np.roll(angles, 1)) % (2 * pi)
    offsets = course.offset + insets
    incoming, outgoing, arcs = [], [], []
    for i, (turn, parts) in enumerate(zip(turns, corner_arcs, strict=True)):
        before, radius, after = parts
        sweep = turn - sum(angle for _, angle in (*before, *after))
        if sweep <= 0:
            raise ValueError("corner shoulders exceed the boundary turn")
        arcs.append((*before, (radius, sweep), *after))
        start = RouteBuilder((0., 0., angles[i - 1]))
        for radius, angle in arcs[-1]:
            start.arc(radius, angle, "")
        tangents = course.tangents[[i - 1, i]].T
        lead, departure = np.linalg.solve(tangents, (start.x, start.y))
        joint = np.linalg.solve(course.normals[[i - 1, i]], offsets[[i - 1, i]])
        incoming.append(joint - lead * tangents[:, 0])
        outgoing.append(joint + departure * tangents[:, 1])
    incoming, outgoing = np.asarray(incoming), np.asarray(outgoing)
    if np.any(np.sum((np.roll(incoming, -1, axis=0) - outgoing) * course.tangents, axis=1) <= .005):
        raise ValueError("adjacent perimeter turns overlap")
    return _Contour(incoming, outgoing, angles, tuple(arcs))


def _outer_contour(course, spec):
    def shoulder(pad, angle):
        # On a circular arc departing a wall tangent, the maximum loss of
        # clearance from chassis rotation is hypot(r + width/2, length/2)
        # minus (r + width/2). Reserve 0.6 mm for rollout certification.
        margin = pad - .0006
        half_length = spec.robot.length_m / 2
        radius = (half_length ** 2 - margin ** 2) / (2 * margin) - spec.robot.width_m / 2
        return ((radius, radians(angle)),)

    long = _OUTER_PAD_M[0]
    west = _OUTER_PAD_M[-1]
    arcs = (
        (shoulder(west, 15.47), .22, shoulder(long, 8.60)),
        (shoulder(long, 5.73), .88, ()),
        ((), .88, ()),
        ((), .84, ()),
        ((), .84, ()),
        ((), .84, shoulder(long, 5.73)),
        (shoulder(long, 6.31), .64, ()),
        ((), .62, shoulder(west, 11.46)),
    )
    return _contour(course, spec.robot.width_m / 2 + spec.clearance_m + np.asarray(_OUTER_PAD_M), arcs)


def _lap(route, contour, start, north, prefix):
    count = len(contour.angles)
    for step in range(count):
        edge = (north + step) % count
        corner = (edge + 1) % count
        route.go(*contour.incoming[corner], .30, True, f"{prefix}-edge-{edge + 1:02d}")
        for index, (radius, angle) in enumerate(contour.arcs[corner], 1):
            route.arc(radius, angle, f"{prefix}-corner-{corner + 1:02d}-{index}")
    route.go(*start, .30, True, f"{prefix}-close")


def _inner_lap(course, contour, north, pose):
    # Close the inner lap near the east end of the north tangent. This leaves
    # enough westbound tangent distance for the gradual shift to the outside.
    start = contour.outgoing[north] + .09 * course.tangents[north]
    route = RouteBuilder(pose)
    course.connect(route, start, "efficient-inner-entry-transit")
    route.pivot(contour.angles[north], "efficient-inner-entry-align")
    _lap(route, contour, start, north, "efficient-inner")
    return route


def _outer_lap(course, contour, north, pose):
    route = RouteBuilder(pose)
    merge_out, merge_in = .62, 5.8
    tangent = contour.outgoing[north]
    offset = float((np.asarray(pose[:2]) - tangent) @ course.normals[north])
    angle = acos(1 - offset / (merge_out + merge_in))
    route.arc(merge_out, -angle, "efficient-outer-entry-out")
    route.arc(merge_in, angle, "efficient-outer-entry-align")
    route.segments[:] = [replace(leg, blade_command=False) for leg in route.segments]
    start = (route.x, route.y)
    finish = contour.incoming[(north + 1) % len(contour.angles)]
    direction = course.tangents[north]
    if not 0 < (np.asarray(start) - tangent) @ direction < (finish - tangent) @ direction:
        raise ValueError("perimeter transfer does not fit the north tangent")
    _lap(route, contour, start, north, "efficient-outer")
    return tuple(route.segments)


def _certified(motion, regions, spec):
    return minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions, spec.robot,
                             spec.clearance_m, motion.cut_enabled).safe


def plan_edges(spec, pose, grid, covered):
    """Choose the inner lap by its remaining cutter contact and close the outer lap north."""
    if covered.shape != grid.target_mask.shape or covered.dtype != bool or np.any(covered & ~grid.target_mask):
        raise ValueError("perimeter planning needs a covered mask on the turf grid")
    spec = lawn_spec(spec)
    regions = resolve_regions(spec)
    course = _Course(spec)
    north = int(np.argmin(course.normals[:, 1]))
    outside = _outer_contour(course, spec)
    radius = spec.robot.blade_radius_m
    candidates = []
    outer_cut = None
    for inset in _INNER_INSETS_M:
        # Deeper insets shorten the sides. Reduce the turn radius in step
        # with the inset so the corner on the short northwest side still fits.
        arc_radius = _INNER_REFERENCE_RADIUS_M + _INNER_REFERENCE_INSET_M - inset
        inner_corners = (((), arc_radius, ()),) * len(course.normals)
        contour = _contour(course, inset, inner_corners)
        route = _inner_lap(course, contour, north, pose)
        inner = tuple(route.segments)
        outer_start = (route.x, route.y, route.yaw)
        outer = _outer_lap(course, outside, north, outer_start)
        # The outer orbit is identical for every alternative except for its
        # start along the north tangent. Score its footprint once.
        if outer_cut is None:
            outer_cut = swept_target_mask(primitive_trace(outer_start, outer, spec.robot), grid, radius)
        motion = primitive_trace(pose, inner, spec.robot)
        new = swept_target_mask(motion, grid, radius) & ~covered & ~outer_cut
        candidates.append((int(np.count_nonzero(new)), -motion.time_s[-1], inner, outer, motion, outer_start))
    for _, _, inner, outer, motion, outer_start in sorted(candidates, key=lambda row: row[:2], reverse=True):
        if _certified(motion, regions, spec) and _certified(primitive_trace(outer_start, outer, spec.robot), regions, spec):
            return inner, outer
    raise ValueError("no continuously clear pair of perimeter laps")
