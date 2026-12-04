"""Coverage-first production mission and safe return after fixed-clock encounters."""

from dataclasses import asdict, replace
from math import acos, ceil, pi

import numpy as np

from ..actors.triggers import prepare_actor_events
from ..policies.edge_coverage import NoHeroPlan, TaskPlan
from . import irregular_routes, product_routes
from .boundary_geometry import _segment_polygon_distance, minimum_clearance
from .continuous_episode import _append_recovery, _park_primary, _prefix_identical
from .contracts_v2 import WORLD_HZ
from .coverage_v2 import swept_target_mask
from .dynamic import replay_dynamic
from .enclosed_course import _area, _cut_until, _pose, _stop_time, boundary_distances
from .hero_motion import RouteBuilder, primitive_trace
from .product_course import _cut_lawn_clearance, _perimeter
from .product_dock import LATCH_OFFSET_M, FULL_STOP_REVEAL_DELAY_S, REVEAL_S, dock_measurement
from .regions import resolve_regions
from .resolve import canonical_digest


def static_inputs(spec):
    """The geometry planner has no actor, trigger, or observation schedule inputs."""
    regions = tuple(region for region in spec.regions if region.kind != "trigger")
    return replace(spec, regions=regions, actors=(), events=(), observation_faults=())


def actor_static_clearances(spec, regions):
    """Certify the scripted animal discs against the fixed solid geometry."""
    programs, actors, _ = prepare_actor_events(spec)
    solids = tuple(shape.polygon_xy_m for shape in regions.regions if shape.kind == "solid")
    results = {}
    for index, actor in enumerate(actors):
        scheduled = sorted((program for program in programs if program.actor_index == index),
                           key=lambda program: program.start_tick or 0)
        positions = np.array([actor.xy_m, actor.xy_m, *(
            goal for program in scheduled for goal,_ in program.waypoints
        )])
        nearest = min((_segment_polygon_distance(positions[:-1], positions[1:], polygon)[0].min()
                       for polygon in solids), default=max(regions.world_size))
        results[actor.id] = float(nearest - actor.radius_m)
    return results


def _certify(spec, pose, legs):
    motion = primitive_trace(pose, legs, spec.robot)
    clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, resolve_regions(spec),
                                  spec.robot, spec.clearance_m, motion.cut_enabled)
    return motion, clearance


def _return_to_dock(spec, pose):
    dock_x, dock_y, dock_yaw = spec.initial_pose
    if abs((pose[2]-pi+pi)%(2*pi)-pi) > 1e-7 or pose[1] <= .86:
        raise NoHeroPlan("return route needs a south-interior merge from the westbound north lap")
    best = None
    for lead in (0., .30, .66, 1.10):
        for first_radius in (7.2, 8.4, 9.2):
            follow_radius = .46
            turn = acos(1 - (pose[1]-.86)/(first_radius+follow_radius))
            route = RouteBuilder(pose)
            if lead:
                route.reverse(lead, "return-reposition")
            route.arc(first_radius, turn, "return-merge-in")
            route.arc(follow_radius, -turn, "return-merge-align")
            route.segments[-2:] = [replace(segment, blade_command=False) for segment in route.segments[-2:]]
            if route.x < -2.30:
                continue
            route.go(-2.30, .86, .28, False, "return-west")
            route.go(-2.30, dock_y, .28, False, "return-headland")
            route.pivot(dock_yaw, "dock-align")
            route.go(dock_x+LATCH_OFFSET_M, dock_y, .23, False, "dock-approach")
            route.go(dock_x, dock_y, .085, False, "dock-forward")
            route.hold(FULL_STOP_REVEAL_DELAY_S+REVEAL_S+.35, "charging-idle")
            result, clearance = _certify(spec, pose, route.segments)
            if clearance.safe and (best is None or result.time_s[-1] < best[0]):
                best = (result.time_s[-1], tuple(route.segments))
    if best is None:
        raise NoHeroPlan("no certified inward merge to the charging apron")
    return best[1]


def _residual_legs(spec, pose, grid, wanted, repair, *, min_gain_per_s=.002):
    """Take only verified obstacle-side sweeps with enough fresh ground to justify travel."""
    lawn = product_routes.lawn_spec(spec)
    course = irregular_routes._Course(lawn)
    course.cut_inset = course.rotation_inset + .005
    options = list(product_routes._trim_faces(course))
    remaining = wanted | repair
    selected = []
    for _ in range(len(options)):
        best = None
        for index, (name, staged, work) in enumerate(options):
            for side in (1,-1):
                try:
                    legs = product_routes._face_route(course, pose, name, staged[::side], work[::side])
                except ValueError:
                    continue
                candidate = primitive_trace(pose, legs, spec.robot)
                cut = swept_target_mask(candidate, grid, spec.robot.blade_radius_m)
                touched = _area(cut & remaining, grid)
                restored = _area(cut & repair, grid)
                seconds = candidate.time_s[-1]
                if touched < .014 or touched / seconds < min_gain_per_s and restored < .014:
                    continue
                _, clearance = _certify(lawn, pose, legs)
                if clearance.safe:
                    key = ((touched + restored) / seconds, touched)
                    if best is None or key > best[0]:
                        best = (key, index, legs, candidate, cut)
        if best is None:
            break
        _, index, legs, candidate, cut = best
        options.pop(index)
        selected.extend(legs)
        pose = _pose(candidate)
        remaining &= ~cut
        repair = repair & ~cut
    return tuple(selected)


def _main_segments(motion):
    return [part for part in motion.segments if part.label.startswith("sweep-row-")
            and part.kind == "line"]


def _first_cut(motion):
    index = np.flatnonzero(motion.cut_enabled)[0]
    step = np.linalg.norm(np.diff(motion.xy[:index+1],axis=0),axis=1)
    return float(motion.time_s[index]), float(step.sum())


def _avoid_empty_blade_passes(spec, pose, legs, covered, grid):
    """Coast along fully mown straight sections without taking away any cut."""
    radius = spec.robot.blade_radius_m
    registered = covered.copy()
    revised = []
    coast_m = 0.
    for leg in legs:
        motion = primitive_trace(pose, (leg,), spec.robot)
        cells = swept_target_mask(motion, grid, radius)
        if leg.blade_command and leg.kind == "line" and leg.amount >= .60 and not np.any(cells & ~registered):
            revised.append(replace(leg, blade_command=False))
            coast_m += leg.amount
        else:
            revised.append(leg)
            registered |= cells
        pose = _pose(motion)
    return tuple(revised), coast_m


def run_efficient_product(spec, regions, grid):
    from .efficient_edges import plan_edges
    from .efficient_routes import plan_sweep

    static = static_inputs(spec)
    primary_legs, planning = plan_sweep(static)
    nominal = _park_primary(primitive_trace(regions.initial_pose, primary_legs, spec.robot),
                            ceil(spec.rotor_stop_hold_s*WORLD_HZ))
    probe = replay_dynamic(spec, nominal, stop_when_complete=True)
    if probe.outcome != "COMPLETED":
        raise NoHeroPlan(f"parallel sweep ended {probe.outcome} at {probe.motion.time_s[-1]:.2f}s")

    radius = spec.robot.blade_radius_m
    primary_stop = _stop_time(probe)
    frozen = swept_target_mask(probe.motion, grid, radius)
    wanted = swept_target_mask(nominal, grid, radius)
    missed = wanted & ~frozen
    end_pose = _pose(nominal)
    planned_inner, planned_outer = plan_edges(static, end_pose, grid, frozen)
    projected = swept_target_mask(primitive_trace(end_pose, (*planned_inner, *planned_outer), spec.robot), grid, radius)
    useful_remaining = grid.target_mask & ~(frozen | projected)
    repairs = _residual_legs(static, end_pose, grid, useful_remaining, missed & ~projected)
    through_repair = primitive_trace(end_pose, repairs, spec.robot)
    if repairs:
        repaired_cut = frozen | swept_target_mask(through_repair, grid, radius)
        inner, outer = plan_edges(static, _pose(through_repair), grid, repaired_cut)
    else:
        repaired_cut = frozen
        inner, outer = planned_inner, planned_outer
    first = _pose(through_repair)
    working_inner, inner_coast = _avoid_empty_blade_passes(static, first, inner, repaired_cut, grid)
    actual_inner = primitive_trace(first, working_inner, spec.robot)
    inner_coverage = repaired_cut | swept_target_mask(actual_inner, grid, radius)
    working_outer, outer_coast = _avoid_empty_blade_passes(
        static, _pose(actual_inner), outer, inner_coverage, grid)
    through_edges = primitive_trace(end_pose, (*repairs, *working_inner, *working_outer), spec.robot)
    returning = _return_to_dock(static, _pose(through_edges))
    finishing = (*repairs, *working_inner, *working_outer, *returning)
    suffix = primitive_trace(end_pose, finishing, spec.robot)
    unified_nominal = _append_recovery(nominal, suffix)
    replay = replay_dynamic(spec, unified_nominal, stop_when_complete=True)
    if replay.outcome != "COMPLETED":
        raise NoHeroPlan(f"full coverage-first mission ended {replay.outcome} at {replay.motion.time_s[-1]:.2f}s")
    motion = replay.motion
    lawn = resolve_regions(product_routes.lawn_spec(static))
    distances = boundary_distances(grid, lawn)
    repair_pieces = [item for item in motion.segments if item.label.startswith("inner-trim-")]
    repair_start = repair_pieces[0].start_s if repair_pieces else primary_stop
    repair_end = repair_pieces[-1].end_s if repair_pieces else primary_stop
    repaired = _cut_until(motion, repair_end, grid, radius)
    first_lap, after_inner = _perimeter(motion, inner, grid, distances, repaired, radius)
    second_lap, after_outer = _perimeter(motion, outer, grid, distances, after_inner, radius)
    final = swept_target_mask(motion, grid, radius)
    safety = _cut_lawn_clearance(motion,lawn,spec)
    first_time, first_distance = _first_cut(motion)
    rows = _main_segments(motion)
    stationary_turns = sum(part.kind == "pivot" for part in motion.segments)
    stats = {
        "strategy":"coverage-first-parallel",
        "dock_pose":list(regions.initial_pose),
        "undock_s":next(item.start_s for item in motion.segments if item.label=="undock-reverse"),
        "work_start_s":first_time,
        "first_cut_distance_m":first_distance,
        "parallel_sweep":planning,
        "parallel_rows":[asdict(row) for row in rows],
        "stationary_turns":stationary_turns,
        "primary_stop_s":primary_stop,
        "recovery_start_s":repair_start,
        "recovery_done_s":repair_end,
        "obstacle_trim_start_s":repair_start,
        "obstacle_trim_done_s":repair_end,
        "inner_start_s":first_lap["start_s"],"inner_done_s":first_lap["end_s"],
        "trim_start_s":second_lap["start_s"],"trim_done_s":second_lap["end_s"],
        "return_start_s":next(item.start_s for item in motion.segments if item.label.startswith("return-")),
        "primary_cut_area_m2":_area(frozen,grid),
        "post_recovery_area_m2":_area(repaired,grid),
        "obstacle_trim_added_m2":_area(repaired & ~frozen,grid),
        "pending_dynamic_area_m2":_area(missed,grid),
        "dynamic_recovered_area_m2":_area(missed & final,grid),
        "inner_added_m2":first_lap["added_area_m2"],
        "outer_added_m2":second_lap["added_area_m2"],
        "final_cut_area_m2":_area(final,grid),
        "remaining_cut_after_perimeter_m2":_area(final & ~after_outer,grid),
        "prefix_identical":_prefix_identical(probe,replay,primary_stop),
        "nominal_route_sha256":canonical_digest([asdict(leg) for leg in primary_legs]),
        "actor_static_clearance_m":actor_static_clearances(spec, regions),
        "travelling_footprint_stayed_in_lawn_while_cutting":safety.safe,
        "cutting_lawn_clearance_m":safety.lower_bound_m,
        "inner_perimeter":first_lap,
        "outer_perimeter":second_lap,
        "already_cut_perimeter_coast_m":inner_coast + outer_coast,
        "docking":dock_measurement(spec, motion),
    }
    all_legs = (*primary_legs, *finishing)
    identity = canonical_digest({"task":spec.task,"segments":[asdict(item) for item in all_legs]})
    return TaskPlan(all_legs,identity,1,1,unified_nominal), replay, stats
