"""U04: observed detour, deferred cutting, two trim stages and dock contact."""

from dataclasses import asdict
from math import ceil, hypot
from functools import partial

import numpy as np

from ..policies.edge_coverage import NoHeroPlan, TaskPlan
from . import product_routes
from .boundary_geometry import minimum_clearance
from .continuous_episode import _append_recovery, _park_primary, _prefix_identical
from .contracts_v2 import WORLD_HZ
from .coverage_v2 import swept_target_mask
from .dynamic import replay_dynamic
from .enclosed_course import _area, _cut_until, _pose, _stop_time, boundary_distances
from .hero_motion import RouteBuilder, primitive_trace
from .irregular_routes import RESERVED_BAND_M
from .product_dock import departure_legs, dock_measurement, return_legs
from .regions import resolve_regions
from .resolve import canonical_digest


def revisit_allowed(observation, pending_trace, spec):
    """Open a deferred corridor only with a fresh, geometrically clear observation."""
    if observation.freshness != "fresh" or {x.id for x in observation.actor_estimates} != {
            actor.id for actor in spec.actors}:
        return False
    if any(abs(row.sample_time_s - observation.delivered_time_s) > 1/30 + 1e-9
           for row in observation.actor_estimates):
        return False
    body_radius = hypot(spec.robot.length_m,spec.robot.width_m)/2
    for actor in observation.actor_estimates:
        distance = np.linalg.norm(pending_trace.xy - actor.xy_m,axis=1).min()
        if distance <= body_radius + actor.radius_m + spec.animal_keepout_m + .006:
            return False
    return True


def _cut_lawn_clearance(motion,lawn,spec):
    active = motion.cut_enabled
    beginnings = np.flatnonzero(active & ~np.r_[False,active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:],False])
    results = []
    for i,j in zip(beginnings,ends,strict=True):
        span = slice(i,min(j+2,len(active)))
        results.append(minimum_clearance(motion.xy[span],motion.yaw[span],motion.time_s[span],
                                        lawn,spec.robot,spec.clearance_m))
    return min(results,key=lambda row:row.lower_bound_m)


def _perimeter(motion, legs, grid, distances, before, radius):
    labels = {leg.label for leg in legs if leg.blade_command}
    pieces = [piece for piece in motion.segments if piece.label in labels]
    start, end = pieces[0].start_s, pieces[-1].end_s
    a, b = (round(time*WORLD_HZ) for time in (start, end))
    orbit = motion.xy[a:b+1]
    closed = (np.linalg.norm(orbit[-1]-orbit[0]) < .002
              and abs(abs(motion.yaw[b]-motion.yaw[a])-2*np.pi) < .02)
    after = _cut_until(motion, end, grid, radius)
    new = after & ~before
    side = np.argmin(distances, axis=0)
    return {
        "start_s":start, "end_s":end, "closed":bool(closed),
        "length_m":float(np.linalg.norm(np.diff(orbit, axis=0), axis=1).sum()),
        "added_area_m2":_area(new, grid),
        "by_side_m2":{f"side-{i+1:02}":_area(new & (side == i), grid) for i in range(len(distances))},
    }, after


def run_product(spec,regions,grid):
    radius = spec.robot.blade_radius_m
    depart = departure_legs(spec)
    primary_legs = (*depart,*product_routes.interior_legs(spec))
    nominal = _park_primary(primitive_trace(regions.initial_pose,primary_legs,spec.robot),
                            ceil(spec.rotor_stop_hold_s*WORLD_HZ))
    detour = partial(product_routes.alternate_legs,spec)
    probe = replay_dynamic(spec,nominal,stop_when_complete=True,hedgehog_detour=detour)
    if probe.outcome != "COMPLETED" or len(probe.deferrals) != 1:
        raise NoHeroPlan(f"primary run ended {probe.outcome} with {len(probe.deferrals)} hedgehog detours")

    event, = probe.deferrals
    primary_stop = _stop_time(probe)
    frozen = swept_target_mask(probe.motion,grid,radius)
    lawn = resolve_regions(product_routes.lawn_spec(spec))
    distances = boundary_distances(grid,lawn)
    reserved = grid.target_mask & (distances.min(axis=0) < RESERVED_BAND_M)
    omitted = RouteBuilder(event.stop_pose)
    omitted.go(*event.skipped_end_pose[:2],.24,True,"deferred-footprint")
    wanted = primitive_trace(event.stop_pose,omitted.segments,spec.robot)
    pending = swept_target_mask(wanted,grid,radius) & ~reserved & ~frozen

    # The nominal yaw can differ by full turns from the executed detour.
    # Construct the suffix in the original representation; replay carries its
    # existing unwrapped offset across the join.
    end_pose = _pose(nominal)
    allowed = revisit_allowed(probe.checkpoint.observation,wanted,spec)
    patch = product_routes.recovery_legs(spec,end_pose,grid,pending) if allowed else ()
    patch_trace = primitive_trace(end_pose,patch,spec.robot)
    planned_cut = frozen | swept_target_mask(patch_trace,grid,radius)
    obstacle = product_routes.inner_trim_legs(spec,_pose(patch_trace),grid,planned_cut)
    through_obstacle = primitive_trace(end_pose,(*patch,*obstacle),spec.robot)
    inner = product_routes.inner_perimeter_legs(spec, _pose(through_obstacle))
    through_inner = primitive_trace(end_pose,(*patch,*obstacle,*inner),spec.robot)
    outer = product_routes.edge_legs(spec,_pose(through_inner))
    through_outer = primitive_trace(end_pose,(*patch,*obstacle,*inner,*outer),spec.robot)
    dock = return_legs(spec,_pose(through_outer))
    phases = (*patch,*obstacle,*inner,*outer,*dock)
    suffix = primitive_trace(end_pose,phases,spec.robot)
    unified_nominal = _append_recovery(nominal,suffix)
    replay = replay_dynamic(spec,unified_nominal,stop_when_complete=True,hedgehog_detour=detour)
    if replay.outcome != "COMPLETED":
        raise NoHeroPlan(f"product mission stopped at {replay.motion.time_s[-1]:.2f} s ({replay.outcome})")

    motion = replay.motion
    recovery_pieces = [item for item in motion.segments if item.label.startswith("recovery-")]
    obstacle_pieces = [item for item in motion.segments if item.label.startswith("inner-trim-")]
    recover_end = max((item.end_s for item in recovery_pieces), default=primary_stop)
    obstacle_start = obstacle_pieces[0].start_s if obstacle_pieces else recover_end
    obstacle_done = obstacle_pieces[-1].end_s if obstacle_pieces else recover_end
    recovered = _cut_until(motion,recover_end,grid,radius)
    around_obstacles = _cut_until(motion,obstacle_done,grid,radius)
    first_lap, inside_cut = _perimeter(motion, inner, grid, distances, around_obstacles, radius)
    second_lap, outside_cut = _perimeter(motion, outer, grid, distances, inside_cut, radius)
    inner_start,inner_done = first_lap["start_s"],first_lap["end_s"]
    outer_start,outer_done = second_lap["start_s"],second_lap["end_s"]
    final_cut = swept_target_mask(motion,grid,radius)
    related = next(row for row in replay.events if row.kind == "completed" and row.actor_id == event.actor_id)
    other_jobs_during_hold = bool(np.any((motion.time_s > event.time_s) & (motion.time_s < related.time_s)
                                       & motion.cut_enabled))
    body_cut = _cut_lawn_clearance(motion,lawn,spec)
    return_start = next(item.start_s for item in motion.segments if item.label.startswith("return-"))
    docking = dock_measurement(spec,motion)
    stats = {
        "dock_pose":list(regions.initial_pose),
        "undock_s":next(item.start_s for item in motion.segments if item.label=="undock-reverse"),
        "work_start_s":next(item.start_s for item in motion.segments if item.label=="interior-dog-row"),
        "primary_stop_s":primary_stop,"recovery_start_s":recovery_pieces[0].start_s if recovery_pieces else None,
        "recovery_done_s":recover_end,
        "obstacle_trim_start_s":obstacle_start,"obstacle_trim_done_s":obstacle_done,
        "inner_start_s":inner_start,"inner_done_s":inner_done,
        "trim_start_s":outer_start,"trim_done_s":outer_done,"return_start_s":return_start,
        "deferral":asdict(event),"still_occupied_when_departed":event.time_s < related.time_s,
        "other_cut_while_actor_still_present":other_jobs_during_hold,"hedgehog_exit_s":related.time_s,
        "revisit_observation_clear":allowed,"pending_dynamic_area_m2":_area(pending,grid),
        "dynamic_recovered_area_m2":_area(pending & recovered,grid),
        "primary_cut_area_m2":_area(frozen,grid),"post_recovery_area_m2":_area(recovered,grid),
        "obstacle_trim_added_m2":_area(around_obstacles & ~recovered,grid),
        "inner_added_m2":first_lap["added_area_m2"],
        "outer_added_m2":second_lap["added_area_m2"],"final_cut_area_m2":_area(final_cut,grid),
        "reserved_band_m":RESERVED_BAND_M,"reserved_band_area_m2":_area(reserved,grid),
        "reserved_band_cut_before_trim_m2":_area(reserved & around_obstacles,grid),
        "prefix_identical":_prefix_identical(probe,replay,primary_stop) and probe.deferrals == replay.deferrals,
        "travelling_footprint_stayed_in_lawn_while_cutting":body_cut.safe,
        "cutting_lawn_clearance_m":body_cut.lower_bound_m,
        "inner_perimeter":first_lap,"outer_perimeter":second_lap,
        "trim_loop_closed":second_lap["closed"],"trim_loop_length_m":second_lap["length_m"],
        "outer_trim_by_side_m2":second_lap["by_side_m2"],
        "after_outer_trim_mower_blade_off":bool(np.array_equal(outside_cut, final_cut)),
        "return_to_contact_s":docking["charging_start_s"]-return_start if docking["contact"] else None,
        "docking":docking,
    }
    all_legs = (*primary_legs,*phases)
    identity = canonical_digest({"task":spec.task,"segments":[asdict(item) for item in all_legs]})
    return TaskPlan(all_legs,identity,1,1,unified_nominal),replay,stats
