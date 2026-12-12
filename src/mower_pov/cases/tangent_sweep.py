"""Dock-aligned sweep with a longitudinal narrow pass and westbound finish."""

from dataclasses import replace
from math import acos, cos, pi, sin

import numpy as np

from .adaptive_perimeter import _CORNERS, _PAD_M
from .coverage_v2 import build_target_grid, swept_target_mask
from .efficient_edges import _contour, _lap
from .efficient_routes import _Link, _link
from .hero_motion import RouteBuilder, map_motion, primitive_trace
from .ordered_finish import _arcs_without_cutting
from .ordered_mowing import _certified_sweep, _join_work, _work_lanes, plan_ordered_mowing
from .precision_perimeter import _planter_bounds, _safe
from .product_dock import FULL_STOP_REVEAL_DELAY_S, LATCH_OFFSET_M, REVEAL_S
from .product_routes import lawn_spec
from .regions import resolve_regions
from .structured_sweep import _SweepCourse, _compartments, _serpentine, _start_at_dock, _travel


def _turn_rates(legs, robot):
    # Tight-radius turns have headroom for a faster heading change. The
    # primitive controller also enforces wheelbase-centre speed and acceleration.
    return tuple(replace(leg, speed_limit=robot.max_omega_radps)
                 if leg.kind == "arc" else leg for leg in legs)


def _narrow_pass(course, regions, spec, upper, lower):
    """Bridge two work blocks by sweeping along the narrow compartment."""
    center, radius, clearance = course.circle
    depth = center[1] - (radius + clearance + spec.robot.width_m / 2 + .006)
    exit_y = lower.start[1]
    turn = center[1] - depth
    shift = exit_y - depth
    for offset in (.12, .09, .06, .03, .0):
        x = center[0] + turn + offset
        for entry in (.53, .60, .64):
            start = (x - entry, upper.end[1])
            route = RouteBuilder((*start, upper.yaw))
            route.arc(entry, -pi / 2, "sweep-turn-east")
            route.go(x, center[1], .30, True, "sweep-east-strip")
            route.arc(turn, -pi / 2, "sweep-turn-south")
            route.go(center[0] - .13, depth, .30, True, "sweep-transfer-tangent")
            angle = acos(1 - shift / (2 * turn))
            route.arc(turn, -angle, "sweep-transfer-in")
            route.arc(turn, angle, "sweep-transfer-out")
            legs = _turn_rates(route.segments, spec.robot)
            motion = primitive_trace((*start, upper.yaw), legs, spec.robot)
            if _safe(motion, regions, spec):
                return (replace(upper, end=start), replace(lower, start=(route.x, route.y)),
                        _Link(legs, _travel(legs), motion.time_s[-1], False))
    raise ValueError("no safe tangent fits the narrow eastern compartment")


def _bridge(course, before, after):
    """Lift clear of the island and turn back over the adjacent uncut row."""
    # Reserve the overlap of the north row and the descending strip. The
    # blade stays parked for both turns and the crossing between them.
    center, _, clearance = course.circle
    shoulder = course.robot.width_m / 2 + clearance
    start = (before.end[0] + .055, before.end[1])
    finish = (center[0] + shoulder + .165, after.start[1])
    turn = .05
    bridge = RouteBuilder((*start, before.yaw))
    bridge.arc((finish[1] - start[1]) / 2 + turn, -pi, "sweep-transfer-lift")
    bridge.go(finish[0], bridge.y, course.robot.max_speed_mps, False, "sweep-transfer")
    bridge.arc(turn, -pi, "sweep-transfer-rejoin")
    transfer = _turn_rates((replace(leg, blade_command=False) for leg in bridge.segments), course.robot)
    motion = primitive_trace((*start, before.yaw), transfer, course.robot)
    return (replace(before, end=start), replace(after, start=finish),
            _Link(transfer, _travel(transfer), motion.time_s[-1], False))


def plan_tangent_sweep(spec):
    """Plan on the local lawn, using a mapped obstruction only after discovery."""
    local = replace(spec, transform=(0., 0., 0.), actors=(), events=(),
                    regions=tuple(shape for shape in spec.regions if shape.kind != "trigger"))
    lawn = lawn_spec(local)
    regions = resolve_regions(lawn)
    course = _SweepCourse(lawn)
    if course.circle is None:
        return plan_ordered_mowing(spec)
    course.cut_inset = course.rotation_inset + .001
    opening = _start_at_dock(local, course)
    lanes, pitch = _work_lanes(course, opening.y, local.clearance_m)
    groups = _compartments(lanes)
    if tuple(map(len, groups)) != (2, 3, 3, 3, 2):
        raise ValueError("the tangent sweep needs two open headlands around three work blocks")
    south, west, middle, east, north = groups
    if max(lane.length for lane in east) > 2 * local.robot.blade_radius_m:
        raise ValueError("the eastern work block is wider than a single longitudinal swath")
    first = replace(south[0], start=(opening.x, opening.y))
    # Two open entry rows, the west pair, a north pass, the east strip,
    # three central rows, then the long return and last western row.
    initial = _serpentine((first, south[1], *west[:2]), 0)
    low, mid, high = _serpentine(middle, 1)
    across, last = _serpentine((north[0], west[-1]), 1)
    last = replace(last, end=(last.end[0] - local.robot.track_m / 2, last.end[1]))
    top, low, tangent = _narrow_pass(course, regions, local, north[-1], low)
    high, across, shuttle = _bridge(course, high, across)
    rows = (*initial, top, low, mid, high, across, last)
    turns = {top: tangent, high: shuttle}
    grid = build_target_grid(regions, .02)
    links = [turns.get(a) or _link(course, a, b, grid, grid.target_mask)
             for a, b in zip(rows, rows[1:])]
    legs, work, links = _join_work(opening, rows, links, local, course, regions, grid)
    return _certified_sweep(spec, local, regions, opening, legs, work, links, (4, 1, 3, 2), (), pitch)


def _westbound_lap(course, spec, route):
    """Enter and leave the south tangent facing the charging apron."""
    south = int(np.argmax(course.normals[:, 1]))
    half_width = spec.robot.width_m / 2
    inset = half_width + spec.clearance_m + np.asarray(_PAD_M)
    contour = _contour(course, inset, _CORNERS)
    offset = course.rotation_inset + .002 - inset[south]
    entry_y = contour.outgoing[south, 1] + offset
    shoulder, middle, first = .04, 2.5, .40
    pad = _PAD_M[south] - .00032
    lead = ((spec.robot.length_m / 2) ** 2 - pad ** 2) / (2 * pad) - half_width

    def shift(distance):
        return acos((first + middle * cos(shoulder) + lead * (1 - cos(shoulder)) - distance)
                    / (first + middle))

    angle = shift(offset)
    run = (first + middle) * sin(angle) + (lead - middle) * sin(shoulder)
    join_x = contour.outgoing[south, 0] + .18
    route.go(join_x + run, route.y, .30, False, "precision-outer-entry-transit")
    _arcs_without_cutting(route, (
        ((route.y - entry_y) / 2, -pi, "precision-outer-entry-reversal"),
        (first, angle, "precision-outer-entry-away"),
        (middle, shoulder - angle, "precision-outer-entry-merge"),
        (lead, -shoulder, "precision-outer-entry-align"),
    ))
    start = route.x, route.y
    lap = RouteBuilder((*start, contour.angles[south]))
    _lap(lap, contour, start, south, "precision-outer")
    # Opposite traversal of the same certified curve reverses signed
    # curvature. Every line and arc still drives forward.
    reverse = [replace(leg, amount=-leg.amount) if leg.kind == "arc" else leg
               for leg in reversed(lap.segments)]
    reverse[0] = replace(reverse[0], label="precision-outer-start")
    reverse[-1] = replace(reverse[-1], label="precision-outer-close")
    dock_x, dock_y, _ = spec.initial_pose
    angle = shift(dock_y - route.y)
    dock = RouteBuilder((*start, route.yaw))
    _arcs_without_cutting(dock, (
        (lead, -shoulder, "return-merge-in"),
        (middle, shoulder - angle, "return-merge-shoulder"),
        (first, angle, "return-merge-align"),
    ))
    dock.go(dock_x + LATCH_OFFSET_M, dock_y, .23, False, "dock-approach")
    dock.go(dock_x, dock_y, .085, False, "dock-forward")
    dock.hold(FULL_STOP_REVEAL_DELAY_S + REVEAL_S + .35, "charging-idle")
    return (*_turn_rates(route.segments, spec.robot), *reverse), tuple(dock.segments)


def _repair(work, course, grid, pending, lower, south):
    """Follow the missing western rows only where grass remains uncut."""
    radius = course.robot.blade_radius_m
    pitch = 2 * radius - .004
    west = int(np.argmax(course.normals[:, 0]))
    west_turn = course.offset[west] + course.rotation_inset + .108
    row = work.y - pitch
    western = (grid.x_m >= west_turn) & (grid.x_m <= lower[0] - course.rotation_inset)
    skipped = western & pending & (abs(grid.y_m[:, None] - row) <= radius + pitch)
    if skipped.sum() * grid.resolution_m ** 2 < .035:
        # No meaningful deferral. Bend straight to the planter tangent.
        _arcs_without_cutting(work, ((radius, -pi / 2, "precision-planter-entry"),))
        work.go(work.x, south + radius, .24, False, "precision-planter-entry")
        _arcs_without_cutting(work, ((radius, pi / 2, "precision-planter-entry"),))
        return ()

    work.arc(pitch / 2, -pi, "precision-recovery-turn")
    work.go(west_turn, row, .30, True, "precision-recovery-cut")
    work.arc(pitch / 2, pi, "precision-recovery-turn")
    # Position the S-bend so the cutter reaches the foot of the interrupted
    # strip while the chassis aligns parallel to the planter's south face.
    shift = 2 * radius
    angle = acos(1 - (work.y - south) / (2 * shift))
    end = lower[0] - (radius - .02)
    bend_x = end - 2 * shift * sin(angle)
    missing = np.nonzero(skipped & (abs(grid.y_m[:, None] - work.y) < radius))[1]
    resume = min(grid.x_m[missing.min()] - .02, bend_x) if missing.size else bend_x
    if resume - west_turn >= .25:
        work.segments[-1] = replace(work.segments[-1], blade_command=False)
        work.go(resume, work.y, .30, False, "precision-recovery-crossing")
    work.go(bend_x, work.y, .30, True, "precision-recovery-cut")
    work.arc(shift, -angle, "precision-recovery-bend")
    work.arc(shift, angle, "precision-recovery-merge")
    repair = _turn_rates(work.segments, course.robot)
    work.segments.clear()
    return repair


def plan_tangent_finish(spec, pose, grid, covered):
    """Recover deferred cuts, hug the planter, circle the lawn and dock."""
    if covered.shape != grid.target_mask.shape or covered.dtype != bool or np.any(covered & ~grid.target_mask):
        raise ValueError("tangent planning needs a covered mask on the turf grid")
    lawn = lawn_spec(spec)
    regions = resolve_regions(lawn)
    course = _SweepCourse(lawn)
    lower, upper = _planter_bounds(regions)
    rim = spec.robot.width_m / 2 + spec.clearance_m + .001
    south = lower[1] - rim
    work = RouteBuilder(pose)
    repair = _repair(work, course, grid, grid.target_mask & ~covered, lower, south)
    work.go(lower[0], south, .30, True, "precision-planter-approach")
    for point, side in zip(((upper[0], south), (upper[0] + rim, upper[1]),
                            (lower[0], upper[1] + rim), (lower[0] - rim, lower[1])),
                           ("south", "east", "north", "west"), strict=True):
        work.go(*point, .30, True, f"precision-planter-{side}-cut")
        work.arc(rim, pi / 2, f"precision-planter-{side}-corner")
    planter = _turn_rates(work.segments, spec.robot)
    work.segments.clear()
    outer, dock = _westbound_lap(course, spec, work)
    cutting = primitive_trace(pose, (*repair, *planter, *outer), spec.robot)
    returning = primitive_trace((*cutting.xy[-1], cutting.yaw[-1]), dock, spec.robot)
    if not _safe(cutting, regions, lawn) or not _safe(returning, resolve_regions(spec), spec):
        raise ValueError("tangent finish did not certify the lawn and charging apron")
    return repair, planter, (), outer, dock


def assess_inner_lap(spec, grid, final):
    """Audit the marginal yield of an extra inner lap without replaying it as work."""
    from .efficient_edges import _INNER_REFERENCE_INSET_M, _INNER_REFERENCE_RADIUS_M

    lawn = lawn_spec(replace(spec, transform=(0., 0., 0.)))
    course = _SweepCourse(lawn)
    inset = _INNER_REFERENCE_INSET_M
    corners = (((), _INNER_REFERENCE_RADIUS_M, ()),) * len(course.normals)
    contour = _contour(course, inset, corners)
    north = int(np.argmin(course.normals[:, 1]))
    point = contour.outgoing[north] + .09 * course.tangents[north]
    start = (*point, contour.angles[north])
    lap = RouteBuilder(start)
    _lap(lap, contour, point, north, "inner-estimate")
    preview = primitive_trace(start, lap.segments, spec.robot)
    projected = swept_target_mask(map_motion(preview, spec.transform), grid, spec.robot.blade_radius_m)
    return {
        "inset_m": inset,
        "lap_only_s": float(preview.time_s[-1]),
        "static_clearance_ok": _safe(preview, resolve_regions(lawn), lawn),
        "new_cut_m2": int(np.count_nonzero(projected & ~final)) * grid.resolution_m ** 2,
        "already_cut_m2": int(np.count_nonzero(projected & final)) * grid.resolution_m ** 2,
    }
