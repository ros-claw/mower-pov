"""A camera-mapped moving prop, productive margin repair and live animal yielding."""

from base64 import b64encode
from dataclasses import asdict, replace
from hashlib import sha256
from math import ceil, hypot

import numpy as np

from ..policies.edge_coverage import NoHeroPlan, TaskPlan
from . import product_routes
from .continuous_episode import _append_recovery, _park_primary, _prefix_identical
from .contracts_v2 import RegionShape, WORLD_HZ
from .coverage_v2 import swept_target_mask
from .dynamic import replay_dynamic
from .efficient_product import _cut_lawn_clearance, _first_cut, _return_to_dock, actor_static_clearances, static_inputs
from .efficient_routes import plan_sweep
from .enclosed_course import _area, _cut_until, _pose, _stop_time, boundary_distances
from .hero_motion import primitive_trace
from .observation import ActorEstimate, sample_observation
from .product_course import _perimeter
from .product_dock import dock_measurement
from .regions import resolve_regions
from .resolve import canonical_digest
from .toy_vision import ToyTracker, estimate_toy, render_toy_camera

TOY_ID = "toy-truck"
MAP_ID = "vision-estimated-toy"
_CAMERA_INTERVAL = WORLD_HZ // 5
_PREFIX_LENGTH_M = 1.15


class VisualToyObserver:
    def __init__(self, spec, regions):
        self.camera_forward = spec.camera_forward_m
        self.faults = spec.observation_faults
        self.solids = tuple(shape.polygon_xy_m for shape in regions.regions if shape.kind == "solid")
        self.tracker = ToyTracker()
        self.track = None
        self.velocity = (0., 0.)
        self.frames = []
        self.history = []

    def __call__(self, world, history, time_s):
        toy, = (actor for actor in world.actors if actor.id == TOY_ID)
        visible_world = replace(world, actors=tuple(actor for actor in world.actors if actor.id != TOY_ID))
        obs, history = sample_observation(visible_world, history, time_s, self.faults)
        if world.tick % _CAMERA_INTERVAL == 0:
            image = render_toy_camera(world.pose, toy.xy_m, self.solids, camera_forward_m=self.camera_forward)
            result = estimate_toy(image, world.pose, camera_forward_m=self.camera_forward)
            old = self.track
            self.track = self.tracker.update(result, world.tick)
            if result is not None and self.track is not None:
                self._record(world, time_s, image, result)
                if old is not None:
                    dt = (self.track.last_seen_tick-old.last_seen_tick)/WORLD_HZ
                    dx, dy = self.track.x-old.x, self.track.y-old.y
                    speed = hypot(dx, dy)/dt if dt > 0. else 0.
                    self.velocity = (dx/dt, dy/dt) if .03 < speed <= .55 else (0., 0.)
        if self.track is not None and world.tick-self.track.last_seen_tick <= WORLD_HZ:
            estimate = ActorEstimate(TOY_ID, "toy", (self.track.x, self.track.y), self.velocity,
                                     self.track.radius+self.track.uncertainty,
                                     self.track.last_seen_tick/WORLD_HZ)
            obs = replace(obs, actor_estimates=(*obs.actor_estimates, estimate))
        return obs, history

    def _record(self, world, time_s, image, result):
        current = {"time_s":time_s,"x_m":self.track.x,"y_m":self.track.y,
                   "radius_m":self.track.radius,"uncertainty_m":self.track.uncertainty,
                   "pixels":result.pixels}
        self.history.append(current)
        # Retain both the first acquisition and independent evidence of later motion.
        if len(self.frames) >= 7:
            return
        if self.frames:
            previous = self.frames[-1]
            threshold = .10 if time_s < 25. else .30
            if hypot(current["x_m"]-previous["x_m"], current["y_m"]-previous["y_m"]) < threshold:
                return
        depth = np.asarray(image.depth, dtype="<f4").tobytes()
        self.frames.append({**current, "robot_pose":world.pose, "width":image.width, "height":image.height,
                            "rgb8_base64":b64encode(image.rgb).decode("ascii"),
                            "depth_f32le_base64":b64encode(depth).decode("ascii"),
                            "pixels_sha256":sha256(image.rgb+depth).hexdigest()})


def _occupancy(track, padding=.16):
    half = track.radius + track.uncertainty + padding
    x, y = track.x, track.y
    return RegionShape(MAP_ID,"solid",((x-half,y-half),(x+half,y-half),(x+half,y+half),(x-half,y+half)))


def _confirmed_relocation(observer, initial, earliest_s):
    if not observer.history:
        return None
    last = observer.history[-1]
    if last["time_s"] < earliest_s + .6:
        return None
    nearby = [row for row in observer.history[-4:]
              if last["time_s"] - row["time_s"] <= 1.
              and hypot(row["x_m"]-last["x_m"], row["y_m"]-last["y_m"]) <= .08]
    if len(nearby) < 3:
        return None
    separation = hypot(last["x_m"]-initial.x, last["y_m"]-initial.y)
    if separation < max(.40, 3 * (initial.uncertainty + last["uncertainty_m"])):
        return None
    return replace(observer.track, x=last["x_m"], y=last["y_m"], uncertainty=last["uncertainty_m"])


def _clock_prefix(spec, static, regions, legs):
    first = next(i for i, leg in enumerate(legs) if leg.label == "sweep-row-01")
    if legs[first].amount <= _PREFIX_LENGTH_M+.15:
        raise NoHeroPlan("the dock-aligned mapping row is obstructed before its certified handoff")
    opening = (*legs[:first], replace(legs[first], amount=_PREFIX_LENGTH_M))
    motion = _park_primary(primitive_trace(regions.initial_pose, opening, static.robot),
                           ceil(spec.rotor_stop_hold_s*WORLD_HZ))
    sense = VisualToyObserver(spec, regions)
    replay = replay_dynamic(spec, motion, observer=sense, wait_for_world=False, stop_when_complete=True)
    if replay.outcome != "COMPLETED" or sense.track is None or len(sense.frames) < 2:
        suffix = "" if not sense.history else f"; {len(sense.history)} tracked observations"
        raise NoHeroPlan(f"visual acquisition did not cover the moved toy: {replay.outcome}{suffix}")
    if replay.motion.time_s[-1] - sense.track.last_seen_tick/WORLD_HZ > .4:
        raise NoHeroPlan("the camera estimate was stale at the handoff")
    return opening, motion, replay, sense


def _remaining_rows(static):
    legs, meta = plan_sweep(static)
    first = next(i for i, leg in enumerate(legs) if leg.label == "sweep-row-01")
    if legs[first].amount <= _PREFIX_LENGTH_M+.10:
        raise NoHeroPlan("visually mapped toy blocks the continuation of the safe entry row")
    return (replace(legs[first], amount=legs[first].amount-_PREFIX_LENGTH_M, label="sweep-row-01-continue"),
            *legs[first+1:]), meta


def _hedgehog_response(replay, spec):
    motion = replay.motion
    mask = (replay.blocked_by == "hedgehog") & (replay.mode == "BRAKE")
    if not mask.any():
        return {"performed":False}
    first = int(np.flatnonzero(mask)[0])
    i = np.arange(len(mask))
    stopped = (i >= first) & (replay.blocked_by == "hedgehog") & (replay.mode == "WAIT") & (
        motion.rotor_fraction <= spec.rotor_stop_fraction) & (abs(motion.v_mps)+abs(motion.omega_radps) < 1e-8)
    if not stopped.any():
        return {"performed":False}
    quiet = int(np.flatnonzero(stopped)[0])
    restart = np.flatnonzero((i>quiet) & (replay.mode=="RESUME"))
    return {"performed":bool(len(restart)), "brake_s":float(motion.time_s[first]),
            "settled_s":float(motion.time_s[quiet]),
            "resume_s":float(motion.time_s[restart[0]]) if len(restart) else None}


def _facts(motion, prefix, fallback):
    selected = [part for part in motion.segments if part.label.startswith(prefix)]
    return ((selected[0].start_s, selected[-1].end_s) if selected else (fallback, fallback))


def run_perception_product(spec, regions, grid):
    from .precision_perimeter import plan_infield_repair, plan_precision_work

    bare = static_inputs(spec)
    unknown_route, _ = plan_sweep(bare)
    opening_legs, opening, acquisition, sense = _clock_prefix(spec, bare, regions, unknown_route)
    handoff = _stop_time(acquisition)
    shape = _occupancy(sense.track)
    known = replace(bare, regions=(*bare.regions, shape))
    rows, planning = _remaining_rows(known)
    rows_motion = primitive_trace(_pose(opening), rows, spec.robot)
    primary = _park_primary(_append_recovery(opening, rows_motion), ceil(spec.rotor_stop_hold_s*WORLD_HZ))
    main_sense = VisualToyObserver(spec, regions)
    main = replay_dynamic(spec, primary, observer=main_sense, stop_when_complete=True)
    if main.outcome != "COMPLETED":
        raise NoHeroPlan(f"mapped primary sweep ended {main.outcome} at {main.motion.time_s[-1]:.2f}s")
    primary_end = [part.end_s for part in main.motion.segments if part.label == "primary-parked"][-1] - 1 / WORLD_HZ
    relocated = _confirmed_relocation(main_sense, sense.track, handoff)
    final_shape = _occupancy(relocated) if relocated is not None else shape
    final_map = replace(bare, regions=(*bare.regions, final_shape))
    frozen = swept_target_mask(main.motion, grid, spec.robot.blade_radius_m)
    end = _pose(primary)
    repairs = plan_infield_repair(final_map, end, grid, frozen)
    repaired_motion = primitive_trace(end, repairs, spec.robot)
    projected = frozen | swept_target_mask(repaired_motion, grid, spec.robot.blade_radius_m)
    planter, inner, outer = plan_precision_work(final_map, _pose(repaired_motion), grid, projected)
    completed_work = primitive_trace(end, (*repairs, *planter, *inner, *outer), spec.robot)
    route_home = _return_to_dock(final_map, _pose(completed_work))
    suffix = (*repairs, *planter, *inner, *outer, *route_home)
    nominal = _append_recovery(primary, primitive_trace(end, suffix, spec.robot))
    live = VisualToyObserver(spec, regions)
    replay = replay_dynamic(spec, nominal, observer=live, stop_when_complete=True)
    if replay.outcome != "COMPLETED":
        raise NoHeroPlan(f"precision mission ended {replay.outcome} at {replay.motion.time_s[-1]:.2f}s")
    motion = replay.motion
    radius = spec.robot.blade_radius_m
    recovery_a, recovery_b = _facts(motion, "precision-recovery-", primary_end)
    planter_a, planter_b = _facts(motion, "precision-planter-", recovery_b)
    inner_a, inner_b = _facts(motion, "precision-inner-", planter_b)
    after_repair = _cut_until(motion, recovery_b, grid, radius)
    after_planter = _cut_until(motion, planter_b, grid, radius)
    after_inner = _cut_until(motion, inner_b, grid, radius)
    lawn = resolve_regions(product_routes.lawn_spec(bare))
    distances = boundary_distances(grid, lawn)
    outside, final_cut = _perimeter(motion, outer, grid, distances, after_inner, radius)
    final = swept_target_mask(motion, grid, radius)
    safe = _cut_lawn_clearance(motion,lawn,spec)
    first, distance = _first_cut(motion)
    toy = next(index for index, kind in enumerate(replay.actor_kinds) if kind=="toy")
    centre = np.asarray((sense.track.x, sense.track.y))
    recorded = replay.actor_xy_m[round(handoff*WORLD_HZ), toy]
    # This comparison runs after control and planning. The mapper receives only observations.
    hull_error = float(np.linalg.norm(centre-recorded))
    first_sample, *_, latest_sample = sense.frames
    perception = {
        "source":"synthetic-calibrated-rgb-depth",
        "initially_unmapped":all("toy" not in region.id for region in bare.regions),
        "first_seen_s":first_sample["time_s"],"handoff_s":handoff,
        "distinct_map_centres_m":hypot(first_sample["x_m"]-latest_sample["x_m"],
                                       first_sample["y_m"]-latest_sample["y_m"]),
        "estimated_footprint_contains_toy":hull_error <= sense.track.uncertainty+.02,
        "mapper_centre_error_m":hull_error,
        "mapped_centre_m":centre.tolist(),
        "map_polygon_xy_m":shape.polygon_xy_m,
        "updated_map_polygon_xy_m":final_shape.polygon_xy_m,
        "relocation_reacquired":relocated is not None,
        "repair_map_observed_s":None if relocated is None else relocated.last_seen_tick / WORLD_HZ,
        "final_map_uncertainty_m":sense.track.uncertainty,
        "map_updates":live.history[::3],
        "sensor_examples":sense.frames,
        "later_sensor_examples":[row for row in live.frames if row["time_s"] > handoff],
        "no_toy_trim":not any("toy" in leg.label for leg in (*repairs,*planter,*inner,*outer)),
    }
    stats = {
        "strategy":"vision-mapped-precision",
        "dock_pose":list(regions.initial_pose),"undock_s":next(
            item.start_s for item in motion.segments if item.label=="undock-reverse"),
        "work_start_s":first,"first_cut_distance_m":distance,"primary_stop_s":primary_end,
        "parallel_sweep":planning,
        "recovery_start_s":recovery_a if repairs else None,"recovery_done_s":recovery_b,
        "obstacle_trim_start_s":planter_a,"obstacle_trim_done_s":planter_b,
        "inner_start_s":inner_a,"inner_done_s":inner_b,
        "trim_start_s":outside["start_s"],"trim_done_s":outside["end_s"],
        "return_start_s":next(item.start_s for item in motion.segments if item.label.startswith("return-")),
        "primary_cut_area_m2":_area(frozen,grid),
        "infield_repair_added_m2":_area(after_repair & ~frozen,grid),
        "planter_trim_added_m2":_area(after_planter & ~after_repair,grid),
        "inner_added_m2":_area(after_inner & ~after_planter,grid),
        "outer_added_m2":outside["added_area_m2"],"outer_perimeter":outside,
        "remaining_cut_after_perimeter_m2":_area(final & ~final_cut,grid),
        "cutting_lawn_clearance_m":safe.lower_bound_m,
        "travelling_footprint_stayed_in_lawn_while_cutting":safe.safe,
        "final_cut_area_m2":_area(final,grid),
        "hedgehog_interaction":_hedgehog_response(replay,spec),
        "actor_static_clearance_m":actor_static_clearances(spec,regions),
        "docking":dock_measurement(spec,motion),
        "perception":perception,
        "prefix_identical":_prefix_identical(acquisition,replay,handoff) and _prefix_identical(main,replay,primary_end),
    }
    legs = (*opening_legs, *rows, *suffix)
    return TaskPlan(legs,canonical_digest({"task":spec.task,"map":asdict(shape),"repair_map":asdict(final_shape),
                                         "route":[asdict(leg) for leg in legs]}),
                    1,1,nominal), replay, stats
