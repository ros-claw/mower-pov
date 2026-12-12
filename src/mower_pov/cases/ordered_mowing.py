"""Parallel work blocks and rounded headland turns for the docked yard."""

from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import copysign, cos, pi

import numpy as np

from .boundary_geometry import minimum_clearance
from .coverage_v2 import build_target_grid
from .efficient_routes import _Pass, _capsule, _link
from .hero_motion import Segment, map_motion, primitive_trace
from .product_routes import lawn_spec
from .regions import resolve_regions
from .structured_sweep import (
    _OBSERVED_TOY_ID,
    _SweepCourse,
    _compartments,
    _dock_compartment,
    _marginal_cut,
    _serpentine,
    _smoothed_link,
    _start_at_dock,
    _travel,
)


def _work_lanes(course, first_y, clearance):
    # Keep the measured headland turn envelope for wider cutters. The extra
    # cutting width overlaps each lane instead of spreading its centerline.
    radius = min(course.robot.blade_radius_m, .195)
    pitch = 2 * radius - .004
    north = course.normals[:, 1] < -.999999
    boundary = float(np.min(course.offset[north] / course.normals[north, 1]))
    limit = boundary - course.cut_inset
    # The closing perimeter pass covers inward from its tangent. Stop primary
    # lanes after they overlap that band without duplicating another whole row.
    overlap = boundary - course.robot.width_m / 2 - clearance - 2 * radius + .035
    heights = []
    y = first_y
    while y <= limit + 1e-10:
        heights.append(y)
        if y >= overlap:
            break
        y += pitch
    if heights and heights[-1] < overlap and limit - heights[-1] > .015:
        heights.append(limit)
    return tuple(_Pass(a, b, 0.) for y in heights for a, b in course.rows(y)), pitch


def _ordered_blocks(course, groups, grid, dock_x):
    choices = [(_serpentine(groups[0], 0),)]
    choices.extend(tuple(dict.fromkeys(_serpentine(direction, heading)
                                       for direction in (group, group[::-1]) for heading in range(2)))
                   for group in groups[1:])
    radius = course.robot.blade_radius_m
    scheduled = np.logical_or.reduce([_capsule(grid, lane.start, lane.end, radius)
                                      for group in groups for lane in group]) & grid.target_mask

    @lru_cache(maxsize=None)
    def link(a, b):
        try:
            return _link(course, a, b, grid, scheduled)
        except ValueError:
            return None

    @lru_cache(maxsize=None)
    def connect(a, b):
        motion = link(a, b)
        if motion is None:
            return float("inf")
        yaw = sum(abs(leg.amount) for leg in motion.legs if leg.kind == "pivot")
        changing_sides = abs(a.end[1] - b.start[1])
        return motion.cost_s + .8 * yaw + 1.1 * motion.distance_m + 1.5 * changing_sides

    # Connect whole adjacent-lane runs. Reversing a block only changes the
    # first lane and orientation, preserving its interior spiral-free order.
    options = tuple(tuple((lanes, sum(connect(a, b) for a, b in zip(lanes, lanes[1:])))
                          for lanes in variants) for variants in choices)
    states = [(0., (1 << len(groups)) - 2, ((0, 0),))]
    for _ in range(1, len(groups)):
        next_states = {}
        for elapsed, remaining, order in states:
            block, entry = order[-1]
            tail = options[block][entry][0][-1]
            for i, variants in enumerate(options):
                bit = 1 << i
                if not (remaining & bit):
                    continue
                for j, (lanes, inside) in enumerate(variants):
                    cost = elapsed + inside + connect(tail, lanes[0])
                    if not np.isfinite(cost):
                        continue
                    key = (remaining ^ bit, i, j)
                    proposal = (cost, remaining ^ bit, (*order, (i, j)))
                    if key not in next_states or proposal < next_states[key]:
                        next_states[key] = proposal
        if not next_states:
            break
        states = sorted(next_states.values())[:96]

    def finish(state):
        cost, remaining, order = state
        i, j = order[-1]
        terminal_x = options[i][j][0][-1].end[0]
        return remaining.bit_count(), cost + 5. * abs(terminal_x - dock_x), order

    _, remaining, placements = min(states, key=finish)
    blocks = tuple(choices[i][j] for i, j in placements)
    lanes = tuple(lane for block in blocks for lane in block)
    links = tuple(link(a, b) for a, b in zip(lanes, lanes[1:]))
    if any(item is None for item in links):
        raise ValueError("a selected block has no cuttable connection")
    omitted = tuple(group for i, group in enumerate(groups) if (remaining >> i) & 1)
    return lanes, links, tuple(map(len, blocks)), omitted


def _smooth_reversal(a, b, spec, regions):
    dy = b.start[1] - a.end[1]
    span = abs(dy)
    if (abs(a.yaw - b.yaw) < 1. or not .10 < span <= 2 * spec.robot.blade_radius_m + 1e-9
            or abs(b.start[0] - a.end[0]) > .48):
        return None
    heading = 1. if cos(a.yaw) > 0. else -1.
    angle = copysign(pi / 2, dy * heading)
    retreats = (.0, .035, .065, .10, .14, .175, .210, .25)
    candidates = sorted(product(retreats, repeat=2), key=lambda pair: (sum(pair), max(pair), pair))
    for left, right in candidates:
        if min(a.length - left, b.length - right) < .12:
            continue
        start = (a.end[0] - heading * left, a.end[1])
        end = (b.start[0] - heading * right, b.start[1])
        difference = heading * (end[0] - start[0])
        entry, exit = (span + difference) / 2, (span - difference) / 2
        if min(entry, exit) < .025:
            continue
        speed = spec.robot.max_omega_radps
        label = "sweep-turn-curve"
        arcs = ((Segment("arc", 2 * angle, speed, True, label, span / 2),)
                if abs(entry - exit) < 1e-8 else
                (Segment("arc", angle, speed, True, label, entry),
                 Segment("arc", angle, speed, True, label, exit)))
        motion = primitive_trace((*start, a.yaw), arcs, spec.robot)
        if minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions,
                             spec.robot, spec.clearance_m, motion.cut_enabled).safe:
            return start, end, arcs
    return None


def _join_work(opening, lanes, links, spec, course, regions, grid):
    lanes, links = list(lanes), list(links)
    for i, link in enumerate(links):
        corner = _smooth_reversal(lanes[i], lanes[i + 1], spec, regions)
        if corner is not None:
            end, start, arcs = corner
            lanes[i] = replace(lanes[i], end=end)
            lanes[i + 1] = replace(lanes[i + 1], start=start)
            links[i] = replace(link, legs=arcs, distance_m=_travel(arcs), adjacent=True)
    if course.circle is not None:
        covered = np.logical_or.reduce([_capsule(grid, row.start, row.end, spec.robot.blade_radius_m)
                                        for row in lanes]) & grid.target_mask
        links = [_smoothed_link(a, b, link, course, regions, spec, grid, covered)
                 for a, b, link in zip(lanes, lanes[1:], links)]
    legs = list(opening.segments)
    for i, lane in enumerate(lanes, start=1):
        if i > 1:
            legs.extend(links[i - 2].legs)
        legs.append(Segment("line", lane.length, spec.robot.max_speed_mps, True, f"sweep-row-{i:02d}"))
    return tuple(legs), lanes, links


def plan_ordered_mowing(spec):
    """Plan from known geometry, keeping the registered grass target fixed."""
    local = replace(spec, transform=(0., 0., 0.), actors=(), events=(),
                    regions=tuple(shape for shape in spec.regions if shape.kind != "trigger"))
    lawn = lawn_spec(local)
    regions = resolve_regions(lawn)
    course = _SweepCourse(lawn)
    course.cut_inset = course.rotation_inset + .001
    opening = _start_at_dock(local, course)
    lanes, pitch = _work_lanes(course, opening.y, local.clearance_m)
    if not lanes or lanes[0].start[1] != opening.y or lanes[0].end[0] <= opening.x:
        raise ValueError("no continuous work row is reachable from the dock")
    entry = replace(lanes[0], start=(opening.x, opening.y))
    groups = _dock_compartment(course, _compartments((entry, *lanes[1:])))
    grid = build_target_grid(regions, .02)
    work, links, counts, omitted = _ordered_blocks(course, groups, grid, local.initial_pose[0])
    legs, work, links = _join_work(opening, work, links, local, course, regions, grid)
    return _certified_sweep(spec, local, regions, opening, legs, work, links, counts, omitted, pitch)


def _certified_sweep(spec, local, regions, opening, legs, work, links, counts, omitted, pitch):
    motion = primitive_trace(local.initial_pose, legs, local.robot)
    whole = minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(local),
                              local.robot, local.clearance_m, motion.cut_enabled)
    first = np.flatnonzero(motion.cut_enabled)[0]
    lawn_only = minimum_clearance(motion.xy[first:], motion.yaw[first:], motion.time_s[first:], regions,
                                  local.robot, local.clearance_m, motion.cut_enabled[first:])
    if not (whole.safe and lawn_only.safe):
        failed = whole if not whole.safe else lawn_only
        raise ValueError(f"ordered mowing did not certify clearance at {failed.object_id}")

    original_target = replace(spec, regions=tuple(shape for shape in local.regions if shape.id != _OBSERVED_TOY_ID))
    target = build_target_grid(resolve_regions(original_target), .01)
    scoring = map_motion(motion, spec.transform)
    rows = []
    for record in scoring.segments:
        if record.label.startswith("sweep-row-"):
            a, b = np.searchsorted(scoring.time_s, (record.start_s, record.end_s))
            rows.append({"label": record.label, "start_s": record.start_s, "end_s": record.end_s,
                         "start_xy_m": tuple(scoring.xy[a]), "end_xy_m": tuple(scoring.xy[b])})
    return legs, {
        "first_cut_pose": (opening.x, opening.y, opening.yaw),
        "row_pitch_m": pitch,
        "sweep_rows": len(work),
        "row_pairs_adjacent": sum(link.adjacent for link in links),
        "sweep_cut_distance_m": sum(row.length for row in work),
        "sweep_transfer_distance_m": sum(link.distance_m for link in links),
        "sweep_blade_off_transfer_distance_m": sum(_travel(link.legs, blade_off_only=True) for link in links),
        "in_place_yaw_rad": sum(abs(leg.amount) for leg in legs if leg.kind == "pivot"),
        "compartment_row_counts": counts,
        "unrouted_lanes": tuple((row.start, row.end) for group in omitted for row in group),
        "lane_center_y_m": tuple(row.start[1] for row in work),
        "lane_headings": tuple(int(round(cos(row.yaw))) for row in work),
        "work_lanes": tuple(rows),
        "segment_cut": _marginal_cut(scoring, target, local.robot.blade_radius_m),
        "target_id": target.target_id,
    }
