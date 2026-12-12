"""Continuous yard work driven by observations and measured remaining grass."""

from dataclasses import asdict, replace
from functools import partial
from math import ceil, hypot

import numpy as np

from ..policies.edge_coverage import NoHeroPlan, TaskPlan
from .continuous_episode import _append_recovery, _park_primary, _prefix_identical
from .contracts_v2 import WORLD_HZ
from .coverage_v2 import build_target_grid, swept_target_mask
from .dynamic import replay_dynamic
from .efficient_product import _cut_lawn_clearance, _first_cut, _return_to_dock, actor_static_clearances, static_inputs
from .enclosed_course import _area, _cut_until, _pose, _stop_time, boundary_distances
from .hero_motion import map_motion, primitive_trace
from .perception_product import MAP_ID, _facts
from .precision_perimeter import plan_infield_repair
from .product_course import _perimeter
from .product_dock import dock_measurement
from .product_routes import lawn_spec
from .regions import polygon_mask, resolve_regions, transform_point, world_to_local_transform
from .resolve import canonical_digest
from .yard_navigation import clear_registered_toy, occupied_disc, observed_departure


_SCAN_UNTIL_S = 16.8
_MAP_ALLOWANCE_M = .013


def _dog_response(replay, spec):
    ids = tuple(actor.id for actor in spec.actors if actor.kind == "dog")
    dogs = np.isin(replay.blocked_by,ids)
    mask = dogs & (replay.mode=="BRAKE")
    if not np.any(mask):
        return None
    motion = replay.motion
    first = np.flatnonzero(mask)[0]
    i = np.arange(len(mask))
    stopped = (i >= first) & dogs & (replay.mode=="WAIT") & (
        motion.rotor_fraction <= spec.rotor_stop_fraction) & (abs(motion.v_mps)+abs(motion.omega_radps) < 1e-8)
    if not np.any(stopped):
        return None
    settled = np.flatnonzero(stopped)[0]
    resume = np.flatnonzero((i>settled) & (replay.mode=="RESUME"))
    if not len(resume):
        return None
    return {"brake_s":float(motion.time_s[first]), "settled_s":float(motion.time_s[settled]),
            "resume_s":float(motion.time_s[resume[0]])}


def _measure_permanent_toy(spec, regions, sense, track, shape, replay, scan):
    toy = replay.actor_kinds.index("toy")
    recorded = replay.actor_xy_m[:, toy]
    error = hypot(track.x-recorded[scan, 0], track.y-recorded[scan, 1])
    grass, = (region for region in regions.regions if region.kind == "grass")
    # This runs after planning, using the physical prop only for judging.
    in_lawn = polygon_mask(recorded, grass.polygon_xy_m).all()
    path = replay.motion
    distances = np.linalg.norm(path.xy-recorded,axis=1)
    visible = np.array([row["tick"] for row in sense.toy_history
                        if abs(path.v_mps[row["tick"]]) > .10])
    closest = visible[np.argmin(distances[visible])] if len(visible) else scan
    return {
        "source":"synthetic-calibrated-rgb-depth",
        "initially_unmapped":all("toy" not in shape.id for shape in static_inputs(spec).regions),
        "first_seen_s":sense.toy_history[0]["time_s"],
        "handoff_s":scan/WORLD_HZ,
        "map_updates":sense.toy_history[::3],
        "sensor_examples":sense.toy_frames,
        "map_polygon_xy_m":shape.polygon_xy_m,
        "mapped_centre_m":[track.x,track.y],
        "mapper_centre_error_m":error,
        "estimated_footprint_contains_toy":error <= track.uncertainty,
        "toy_stayed_on_grass":bool(in_lawn),
        "toy_truth_travel_m":float(np.linalg.norm(np.diff(recorded,axis=0),axis=1).sum()),
        "closest_pass_s":float(path.time_s[closest]),
    }


def _route_intents(segments):
    reasons = (
        ("sweep-turn", "行尾调头"),
        ("sweep-east-strip", "纵向修剪窄草带"),
        ("sweep-transfer", "连接下一草行"),
        ("animal-", "避让后换行"),
        ("precision-recovery-", "回访漏割草带"),
        ("precision-inner-corner-retreat", "补割后退出"),
        ("precision-inner-corner-cut", "拐角补割"),
        ("precision-inner-corner-", "接近漏割拐角"),
        ("precision-outer-entry", "接外圈修边"),
    )
    intents = []
    for piece in segments:
        for prefix, label in reasons:
            if piece.label.startswith(prefix):
                intents.append({"start_s": piece.start_s, "end_s": piece.end_s, "label": label})
                break
    return intents


def run_yard_mission(spec, regions, grid):
    from .adaptive_perimeter import plan_adaptive_perimeter, plan_crossyard_repair
    from .structured_sweep import plan_structured_sweep
    from .yard_perception import YardPerception, classify_toy_route

    ordered = spec.task == "ordered-yard"
    plan_sweep = plan_structured_sweep
    if ordered:
        from .ordered_finish import plan_ordered_finish
        from .ordered_mowing import plan_ordered_mowing

        plan_sweep, plan_finish = plan_ordered_mowing, plan_ordered_finish
        if spec.planner == "tangent-sweep-v1":
            from .tangent_sweep import plan_tangent_finish, plan_tangent_sweep

            plan_sweep, plan_finish = plan_tangent_sweep, plan_tangent_finish
    known_static = static_inputs(spec)
    initial, _ = plan_sweep(known_static)
    initial_motion = primitive_trace(regions.initial_pose, initial, spec.robot)
    scan = round(_SCAN_UNTIL_S*WORLD_HZ)
    scout = YardPerception(spec, regions)
    discovery = replay_dynamic(spec, initial_motion, observer=scout, stop_tick=scan, wait_for_world=False)
    track = scout.toy_track
    if discovery.first_violation_s is not None or track is None or len(scout.toy_history) < 3:
        raise NoHeroPlan("unable to register a stable truck observation during normal entry mowing")
    if scan-track.last_seen_tick > WORLD_HZ:
        raise NoHeroPlan("the truck map must have a recent observed position")
    to_local = world_to_local_transform(spec.transform) if ordered and any(spec.transform) else None
    world_center = (track.x, track.y)
    local_center = world_center if to_local is None else transform_point(world_center, to_local)
    map_radius = track.radius + track.uncertainty + _MAP_ALLOWANCE_M
    shape = occupied_disc(MAP_ID, local_center, map_radius)
    known = replace(known_static, regions=(*known_static.regions, shape))
    primary_legs, planning = plan_sweep(known)
    if primary_legs == initial:
        raise NoHeroPlan("the observed lawn obstacle did not alter any planned work")
    primary = _park_primary(primitive_trace(regions.initial_pose, primary_legs, spec.robot),
                            ceil(spec.rotor_stop_hold_s*WORLD_HZ))
    dispatch = partial(_dispatch, known)
    route_observation = partial(clear_registered_toy,track,spec.robot,spec.clearance_m)
    main = replay_dynamic(spec, primary, observer=YardPerception(spec, regions),
                          hedgehog_dispatch=dispatch,route_observation=route_observation,
                          stop_when_complete=True,wait_for_world=False)
    if main.outcome != "COMPLETED":
        raise NoHeroPlan(f"structured primary ended {main.outcome} at {main.motion.time_s[-1]:.2f}s"
                         f" with first violation {main.first_violation_s}")
    first_phase_end = _stop_time(main)
    end = _pose(primary)
    radius = spec.robot.blade_radius_m
    frozen = swept_target_mask(main.motion, grid, radius)
    deferred = swept_target_mask(primary, grid, radius) & ~frozen
    if ordered:
        finish_spec, finish_pose, finish_grid, finish_cut = known, end, grid, frozen
        if to_local is not None:
            local = replace(known_static, transform=(0., 0., 0.))
            finish_spec = replace(local, regions=(*local.regions, shape))
            finish_pose = _pose(map_motion(primary, to_local))
            finish_grid = build_target_grid(resolve_regions(local), grid.resolution_m)
            finish_cut = swept_target_mask(map_motion(main.motion, to_local), finish_grid, radius)
        repairs, planter, inner, outer, docking = plan_finish(
            finish_spec, finish_pose, finish_grid, finish_cut,
        )
    else:
        crossyard = plan_crossyard_repair(known,end,grid,frozen)
        crossed = primitive_trace(end,crossyard,spec.robot)
        after_crossing = frozen | swept_target_mask(crossed,grid,radius)
        repairs = (*crossyard,*plan_infield_repair(known,_pose(crossed),grid,after_crossing))
        predicted = primitive_trace(end, repairs, spec.robot)
        projected = frozen | swept_target_mask(predicted, grid, radius)
        planter, inner, outer = plan_adaptive_perimeter(known, _pose(predicted), grid, projected)
        finished = primitive_trace(end, (*repairs,*planter,*inner,*outer), spec.robot)
        docking = _return_to_dock(known, _pose(finished))
    suffix = (*repairs,*planter,*inner,*outer,*docking)
    nominal = _append_recovery(primary,primitive_trace(end,suffix,spec.robot))
    sense = YardPerception(spec,regions)
    replay = replay_dynamic(spec,nominal,observer=sense,hedgehog_dispatch=dispatch,
                            route_observation=route_observation,stop_when_complete=True,wait_for_world=False)
    if replay.outcome != "COMPLETED":
        raise NoHeroPlan(f"full yard mission ended {replay.outcome} at {replay.motion.time_s[-1]:.2f}s"
                         f" with first violation {replay.first_violation_s}")
    motion = replay.motion
    rb, re = _facts(motion,"precision-recovery-",first_phase_end)
    pa, pb = _facts(motion,"precision-planter-",re)
    ia, ib = _facts(motion,"precision-inner-",pb)
    after_repair = _cut_until(motion,re,grid,radius)
    after_planter = _cut_until(motion,pb,grid,radius)
    after_inner = _cut_until(motion,ib,grid,radius)
    lawn = resolve_regions(lawn_spec(known_static))
    distances = boundary_distances(grid,lawn)
    outside, final_cut = _perimeter(motion,outer,grid,distances,after_inner,radius)
    final = swept_target_mask(motion,grid,radius)
    bounded = _cut_lawn_clearance(motion,lawn,spec)
    first, distance = _first_cut(motion)
    hedge = asdict(replay.deferrals[0]) if replay.deferrals else None
    world_shape = shape
    if to_local is not None:
        world_shape = next(region for region in resolve_regions(known).regions if region.id == MAP_ID)
    visual = _measure_permanent_toy(spec,regions,sense,track,world_shape,replay,scan)
    visual["no_toy_trim"] = not any("toy" in leg.label for leg in (*repairs,*planter,*inner,*outer))
    visited = np.column_stack((motion.xy,motion.yaw))
    route_protection = classify_toy_route(track,visited,spec.robot,spec.clearance_m)
    visual["retained_route_certification"] = asdict(route_protection)
    animal_tracks = [{"time_s":obs.sample_time_s, "kind":estimate.kind,
                       "x_m":estimate.xy_m[0], "y_m":estimate.xy_m[1]}
                     for obs in replay.observations[::6]
                     for estimate in obs.actor_estimates
                     if estimate.kind in {"dog","hedgehog"}
                     and obs.sample_time_s-estimate.sample_time_s < .1
                     and hypot(estimate.xy_m[0]-obs.robot_pose[0],
                               estimate.xy_m[1]-obs.robot_pose[1]) < 2.]
    visual["animal_map_updates"] = animal_tracks
    stats = {
        "strategy":"ordered-yard-coverage" if ordered else "observed-yard-coverage",
        "blade_radius_m":radius,
        "dock_pose":list(regions.initial_pose),
        "undock_s":next(p.start_s for p in motion.segments if p.label=="undock-reverse"),
        "work_start_s":first,"first_cut_distance_m":distance,"primary_stop_s":first_phase_end,
        "recovery_start_s":rb if repairs else None,"recovery_done_s":re,
        "obstacle_trim_start_s":pa,"obstacle_trim_done_s":pb,"inner_start_s":ia,"inner_done_s":ib,
        "trim_start_s":outside["start_s"],"trim_done_s":outside["end_s"],
        "return_start_s":next(p.start_s for p in motion.segments if p.label.startswith("return-")),
        "parallel_sweep":planning,"primary_cut_area_m2":_area(frozen,grid),
        "pending_hedgehog_area_m2":_area(deferred,grid),
        "hedgehog_recovered_m2":_area(final & deferred,grid),
        "infield_repair_added_m2":_area(after_repair & ~frozen,grid),
        "planter_trim_added_m2":_area(after_planter & ~after_repair,grid),
        "inner_added_m2":_area(after_inner & ~after_planter,grid),
        "outer_added_m2":outside["added_area_m2"],"outer_perimeter":outside,
        "remaining_cut_after_perimeter_m2":_area(final & ~final_cut,grid),
        "cutting_lawn_clearance_m":bounded.lower_bound_m,
        "travelling_footprint_stayed_in_lawn_while_cutting":bounded.safe,
        "final_cut_area_m2":_area(final,grid),
        "dog_interaction":_dog_response(replay,spec),"deferral":hedge,
        "actor_static_clearance_m":actor_static_clearances(spec,regions),
        "docking":dock_measurement(replace(spec, initial_pose=regions.initial_pose),motion),"perception":visual,
        "prefix_identical":_prefix_identical(discovery,replay,scan/WORLD_HZ)
                           and _prefix_identical(main,replay,first_phase_end),
    }
    if spec.planner == "tangent-sweep-v1":
        from .tangent_sweep import assess_inner_lap

        stats["planner"] = spec.planner
        stats["inner_lap_assessment"] = assess_inner_lap(known, grid, final)
    if ordered:
        stats["route_intents"] = _route_intents(motion.segments)
    legs = (*primary_legs,*suffix)
    identity = canonical_digest({"task":spec.task,"map":asdict(shape),"route":[asdict(leg) for leg in legs]})
    return TaskPlan(legs,identity,1,1,nominal), replay, stats


def _dispatch(known, _world_spec, route, index, pose, observation, actor, tick, wait_tick):
    return observed_departure(known,route,index,pose,observation,actor,tick,wait_tick)
