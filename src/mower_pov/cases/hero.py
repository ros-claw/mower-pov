"""Execute v2 scenarios and evaluate the actual trace."""

from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from math import ceil

import numpy as np

from ..cache import _array_identity, _datasets
from ..contracts import AudioConfig, CameraConfig, GrassConfig, MowerConfig, RenderConfig
from ..contracts import RunConfig, StoryState, Terrain, WorldConfig
from ..cutting import compute_cut_state
from ..events import build_events, events_to_json
from ..motion import trajectory_from_path
from ..policies.edge_coverage import NoHeroPlan, TaskPlan, plan_edge_coverage
from ..terrain import generate_blade_roots, xy_to_grid
from .boundary_geometry import minimum_clearance
from .contracts import STATIC_CUT_HEIGHT_M
from .coverage_v2 import evaluate_coverage, swept_target_mask
from .evaluation import Check, _motion_checks
from .hero_motion import RouteBuilder, map_motion, primitive_trace
from .legacy import EpisodeTrace
from .reachability import WitnessClearanceError, build_reference
from .regions import exterior_landmark, grass_mask, region_mask, resolve_regions
from .resolve import canonical_digest, scenario_digest, source_digest


@dataclass(frozen=True)
class HeroVerdict:
    validity: str
    outcome: str
    passed: bool
    assertions: tuple[Check, ...]
    metrics: object
    clearance: object
    first_violation_s: float | None = None
    corner_first_pass_fraction: float | None = None
    corner_added_area_m2: float | None = None
    outside_before_turn_m2: float | None = None
    outside_after_turn_m2: float | None = None


@dataclass(frozen=True)
class HeroEpisode:
    trace: EpisodeTrace
    verdict: HeroVerdict
    reference: object
    plan: object
    clip_first: int
    clip_stop: int
    replay: object | None = None
    continuous: dict | None = None


def _run_config(spec, duration, size):
    width, depth = size
    outside = (width, depth, width + 1, depth + 1)
    return RunConfig(
        seed=spec.seed,
        world=WorldConfig(width, depth, float(duration), 240, .01, outside),
        mower=MowerConfig(**asdict(spec.robot), blade_xy_m=(0., 0.), row_spacing_m=.25),
        camera=CameraConfig((spec.camera_forward_m, 0., .22), 100., 12.),
        grass=GrassConfig(.08, .12, STATIC_CUT_HEIGHT_M, 1800),
        render=RenderConfig(1920, 1080, 30, "yuv420p", "5.2.4", 28),
        audio=AudioConfig(48000, 2), scenario="static-case",
    )


def _terrain(regions):
    size = np.asarray(regions.world_size)
    origin = -size / 2
    w, h = np.ceil(size / .01).astype(int)
    x, y = np.meshgrid(origin[0] + (np.arange(w) + .5) * .01,
                       origin[1] + (np.arange(h) + .5) * .01)
    mask = grass_mask(regions, np.column_stack((x.ravel(), y.ravel()))).reshape(h, w)
    width, depth = size
    return Terrain(np.zeros((h, w)), origin, .01, mask, (width, depth, width+1, depth+1))


def _trajectory(spec, regions, terrain, motion):
    config = _run_config(spec, motion.time_s[-1], regions.world_size)
    trace = trajectory_from_path(config, terrain, motion.time_s, motion.xy, motion.yaw, motion.v_mps,
                                 motion.omega_radps, motion.cut_enabled, motion.rotor_fraction)
    return config, trace


def _reference_motion(spec):
    """Hand-constructed witness, independent of the planner's candidate set and score."""
    target = np.array([p for r in spec.regions if r.kind == "target" for p in r.polygon_xy_m])
    x0, y0 = target.min(axis=0)
    x1, y1 = target.max(axis=0)
    route = RouteBuilder(spec.initial_pose)
    if spec.task == "edge":
        route.go(x1 + .12, route.y, .17, True, "reference-edge")
    elif spec.task == "corner":
        # An independent L-shaped approach loops underneath material edges.
        route.go(x1 + .72, route.y, .20, True, "reference-first")
        route.go(route.x, y0 - .17, .15, False, "reference-exit")
        route.go(x0 + .11, y0 - .17, .20, False, "reference-cross")
        route.go(route.x, y1 + .16, .17, True, "reference-patch")
    elif spec.task == "outside":
        points = np.asarray(exterior_landmark(spec).polygon_xy_m)
        boundary_x = points[:, 0].min()
        route.go(boundary_x - .40, route.y, .19, True, "reference-south")
        route.go(boundary_x - .40, y1 + .11, .19, True, "reference-west")
    elif spec.task == "continuous":
        # A static reachability witness uses regular lanes with the actors out
        # of the task area. It neither derives nor scores the executed route.
        count = int(np.ceil((y1 - y0 - .18) / .25)) + 1
        for index, y in enumerate(np.linspace(y0 + .05, y1 - .13, count)):
            start, finish = (x0 + .03, x1 - .03) if index % 2 == 0 else (x1 - .03, x0 + .03)
            route.go(start, y, .18, False, "reference-align-lane")
            route.go(finish, y, .27, True, "reference-witness-lane")
    elif spec.task == "enclosed":
        drive = next(shape for shape in spec.regions if shape.kind == "drivable")
        # The angled layout clips the northeast and southeast approaches.
        east_end = x1 - (1.30 if len(drive.polygon_xy_m) > 4 else .51)
        route.go(east_end, route.y, .25, True, "reference-north-work-lane")
        route.go(east_end, y0 + .48, .16, False, "reference-confined-headland")
        route.go(x0 + .51, y0 + .48, .25, True, "reference-south-work-lane")
    elif spec.task in {"product", "efficient-product", "perception-product", "yard-product", "ordered-yard"}:
        from .product_dock import WORK_START, departure_legs

        route = RouteBuilder(WORK_START)
        route.segments.extend(departure_legs(spec))
        route.go(1.60,.88,.25,True,"reference-north-work-lane")
        route.go(1.60,-.82,.16,False,"reference-confined-headland")
        route.go(-2.39,-.82,.25,True,"reference-south-work-lane")
    else:
        route.go(x1 + .10, route.y, .20, True, "reference-straight")
    return map_motion(primitive_trace(spec.initial_pose, route.segments, spec.robot), spec.transform)


def _truncate(trajectory, seconds):
    count = np.searchsorted(trajectory.time_s, seconds, side="right")
    return replace(trajectory, **{item.name: getattr(trajectory, item.name)[:count]
                                 for item in fields(trajectory)})


def _grass_root_contact(trajectory, roots, times, radius):
    t = trajectory.time_s
    if np.any(np.isnan(times) | (times < t[0])) or np.any(np.isfinite(times) & (times > t[-1])):
        return False
    cut = np.isfinite(times)
    sample = np.searchsorted(t, times[cut], side="right") - 1
    if not np.all(trajectory.blade_enabled[sample]):
        return False
    xy = trajectory.position_m[:, :2]
    centers = np.column_stack([np.interp(times[cut], t, xy[:, axis]) for axis in range(2)])
    return bool(np.all(np.linalg.norm(roots.root_xyz_m[cut, :2] - centers, axis=1) <= radius + 1e-9))


def hero_reference(spec, regions, terrain):
    if spec.task in {"hose", "gap"}:
        from .obstacle_heroes import obstacle_reference_motion

        motion = obstacle_reference_motion(spec)
        motions = () if motion is None else (motion,)
    elif spec.task == "combined":
        from .combined_course import combined_reference_motions

        motions = combined_reference_motions(spec)
    else:
        motions = (_reference_motion(spec),)
    candidates = []
    for motion in motions:
        if motion.time_s[-1] <= spec.duration_s:
            _, witness = _trajectory(spec, regions, terrain, motion)
            candidates.append(witness)
    try:
        return build_reference(spec, regions, candidates), tuple(candidates)
    except WitnessClearanceError:
        witnesses = []
        for witness in candidates:
            try:
                build_reference(spec, regions, (witness,))
            except WitnessClearanceError:
                continue
            witnesses.append(witness)
        return build_reference(spec, regions, witnesses), tuple(witnesses)


def _frames(spec, motion):
    feature_spec = {
        "edge":("turn-to-review", 1.75),
        "corner":("corner-patch", -.45),
        "outside":("outside-arc", 3.35),
        "hose":("hose-bypass", .65),
        "gap":("gap-traverse", -.5),
        "continuous":("adjacent-return-pass", 1.),
    }.get(spec.task)
    end = int(round(motion.time_s[-1] * 30))
    count = 228 if spec.task == "outside" else 240
    label, before = feature_spec or ("", 0.)
    feature = next((item for item in motion.segments if item.label == label), None)
    start_s = 0. if feature is None else max(0., feature.start_s - before)
    start = min(round(start_s * 30), end-count)
    return max(0, start), min(end, max(0, start)+count)


def _plan(spec, regions, reference, combined_policy):
    if spec.task in {"hose", "gap"}:
        from .obstacle_heroes import plan_obstacle_hero

        return plan_obstacle_hero(spec, regions, reference)
    if spec.task == "combined":
        from .combined_course import plan_combined

        return plan_combined(spec, combined_policy)
    if spec.task in {"crossing", "hold"}:
        target = np.asarray([point for region in spec.regions if region.kind == "target"
                             for point in region.polygon_xy_m])
        route = RouteBuilder(spec.initial_pose)
        route.go(float(target[:, 0].max() + .12), route.y, .26, True, "nominal-work-row")
        segments = tuple(route.segments)
        motion = map_motion(primitive_trace(spec.initial_pose, segments, spec.robot), spec.transform)
        return TaskPlan(segments, canonical_digest([asdict(segment) for segment in segments]), 1, 1, motion)
    return plan_edge_coverage(spec, regions, reference)


def _static_story(motion, clearance):
    mode = np.full(len(motion.time_s), "PARK", dtype="U8")
    for action in motion.segments:
        label = {"line":"MOW", "arc":"TURN", "pivot":"TURN", "reverse":"REVERSE"}.get(action.kind, "PARK")
        mode[(motion.time_s >= action.start_s) & (motion.time_s < action.end_s)] = label
    return StoryState(np.empty((0, 6)), mode, np.zeros(len(mode), bool),
                      np.full(len(mode), "", dtype="U12"),
                      np.full(len(mode), clearance.lower_bound_m), motion.blade_command, motion.rotor_fraction)


def _dynamic_story(replay, spec):
    moving = np.zeros_like(replay.actor_distance_m)
    if len(moving) > 1:
        moving[1:] = np.clip(np.diff(replay.actor_distance_m, axis=0) * 240 / .6, 0., 1.)
    tracks = np.concatenate((replay.actor_xy_m, replay.actor_yaw[..., None],
                             replay.actor_distance_m[..., None], moving[..., None]), axis=-1)
    blocked = np.isin(replay.mode, ("BRAKE", "WAIT", "CLEAR_CONFIRM", "SAFE_HOLD"))
    clearance = np.where(np.isfinite(replay.clearance_m), replay.clearance_m, 99.)
    return StoryState(tracks, replay.mode, blocked, replay.blocked_by, clearance,
                      replay.motion.blade_command, replay.motion.rotor_fraction)


def _stopped_rejection(spec):
    from .hero_motion import MotionTrace, SegmentRecord

    steps = 5 * 240 + 1
    origin = map_motion(primitive_trace(spec.initial_pose, (), spec.robot), spec.transform)
    t = np.arange(steps) / 240
    still = np.zeros(steps)
    motion = MotionTrace(t, np.repeat(origin.xy[:1], steps, axis=0), np.full(steps, origin.yaw[0]),
                         still, still, still.astype(bool), still, (SegmentRecord("hold", "refused", 0., 5.),))
    return TaskPlan((), canonical_digest({"rejected": scenario_digest(spec)}), 0, 0, motion)


def _actor_margin(spec, trajectory, story):
    """Independently bound rectangle-to-actor relative separation between ticks."""
    xy, yaw = trajectory.position_m[:, :2], trajectory.unwrapped_yaw
    unit = np.column_stack((np.cos(yaw), np.sin(yaw)))
    half = np.array([spec.robot.length_m, spec.robot.width_m]) / 2
    corner = np.linalg.norm(half)
    delta = story.tracks[:, :, :2] - xy[:, None, :]
    forward = (delta * unit[:, None]).sum(axis=-1)
    lateral = (delta * unit[:, None, ::-1] * [-1., 1.]).sum(axis=-1)
    local = np.stack((forward, lateral), axis=-1)
    edge = np.abs(local) - half
    signed = np.linalg.norm(np.maximum(edge, 0), axis=-1) + np.minimum(edge.max(axis=-1), 0)
    gap = signed - np.asarray([actor.radius_m + (spec.clearance_m if actor.kind in {"ball", "toy"}
                                                 else spec.animal_keepout_m) for actor in spec.actors])
    change = np.linalg.norm(np.diff(delta, axis=0), axis=-1) + corner * np.abs(np.diff(yaw))[:, None]
    lower = np.minimum(gap[:-1], gap[1:]) - .5 * change
    location = np.unravel_index(np.argmin(lower), lower.shape)
    return float(lower[location]), float(trajectory.time_s[location[0]])


def _entry_responses(spec, replay, *, minimum_entries=2):
    entries = tuple(event for event in replay.events if event.kind == "triggered")
    registered = tuple(event.id for event in spec.events)
    if tuple(event.event_id for event in entries) != registered:
        return False
    chronology = (*[event.time_s for event in entries], replay.motion.time_s[-1] + 1/240)
    for event, stop in zip(entries, chronology[1:], strict=True):
        during = (replay.motion.time_s >= event.time_s) & (replay.motion.time_s < stop)
        # Each intrusion must be distinguishable in executed control and pose.
        braking = during & (replay.mode == "BRAKE") & (replay.blocked_by == event.actor_id)
        resumed = during & (replay.mode == "RESUME")
        if not np.any(braking) or not np.any(resumed):
            return False
        as_of = np.flatnonzero(resumed)[0]
        before_resume = during & (np.arange(len(during)) < as_of)
        motion = replay.motion
        stationary = (abs(motion.v_mps) < 1e-6) & (abs(motion.omega_radps) < 1e-6)
        settled = stationary & ~motion.blade_command & (motion.rotor_fraction <= spec.rotor_stop_fraction)
        if as_of < np.flatnonzero(braking)[0] or not np.any(settled & before_resume):
            return False
    return len(entries) >= minimum_entries


def _event_ledger_agrees(spec, regions, replay):
    actor_indices = {actor.id: index for index, actor in enumerate(spec.actors)}
    if tuple(actor_indices) != replay.actor_ids or not np.isfinite(replay.actor_xy_m).all():
        return False
    gates = {region.id: region for region in regions.regions}
    commands = {event.id: event for event in spec.events}
    records = {}
    last = -1.
    for event in replay.events:
        tick = round(event.time_s * 240)
        command = commands.get(event.event_id)
        if (command is None or event.actor_id != command.actor_id or
                not last <= event.time_s <= replay.motion.time_s[-1] or
                event.count < 1 or event.count > 1 and not command.repeat or
                abs(replay.motion.time_s[tick] - event.time_s) > 1e-9):
            return False
        if not np.allclose(replay.actor_xy_m[tick, actor_indices[event.actor_id]], event.xy_m,
                           rtol=0., atol=1e-8):
            return False
        record = records.setdefault((event.event_id, event.count), {})
        if event.kind in record or event.kind not in {"triggered", "completed"}:
            return False
        record[event.kind] = tick
        if event.kind == "triggered":
            if command.start_s is not None:
                if tick != ceil(command.start_s * 240):
                    return False
            else:
                from .regions import polygon_mask

                gate = gates[command.trigger_region_id]
                if not polygon_mask(replay.motion.xy[tick], gate.polygon_xy_m):
                    return False
        last = event.time_s
    final_tick = len(replay.motion.time_s) - 1
    for (event_id, _), record in records.items():
        first = record.get("triggered")
        if first is None:
            return False
        complete = first + sum(ceil(point.travel_s * 240) for point in commands[event_id].waypoints)
        if complete <= final_tick and record.get("completed") != complete:
            return False
    if not all((name, 1) in records and "triggered" in records[(name, 1)] for name in commands):
        return False
    heading = spec.transform[2]
    rotation = np.array([[np.cos(heading), -np.sin(heading)],
                         [np.sin(heading), np.cos(heading)]])
    translation = np.array(spec.transform[:2])
    for actor in spec.actors:
        expected = np.empty((final_tick + 1, 2))
        position = rotation @ actor.initial_xy_m + translation
        expected[:] = position
        starts = sorted((row["triggered"], commands[event_id]) for (event_id, _), row in records.items()
                        if commands[event_id].actor_id == actor.id)
        for index, event in starts:
            for waypoint in event.waypoints:
                goal = rotation @ waypoint.xy_m + translation
                ticks = ceil(waypoint.travel_s * 240)
                count = min(ticks, final_tick - index)
                expected[index:index+count+1] = position + (goal-position) * (
                    np.arange(count+1)[:, None] / ticks)
                if count < ticks:
                    break
                index += ticks
                position = goal
                expected[index:] = position
        if not np.allclose(expected, replay.actor_xy_m[:, actor_indices[actor.id]], rtol=0., atol=1e-8):
            return False
    return True


def _continuous_metrics(spec, grid, recovery, planner, motion, cut_mask, first_cut_times):
    x, y = np.meshgrid(grid.x_m - spec.transform[0], grid.y_m - spec.transform[1])
    c, s = np.cos(spec.transform[2]), np.sin(spec.transform[2])
    local_y = c*y - s*x
    lawn_y = min(y for region in spec.regions if region.kind == "grass" for _, y in region.polygon_xy_m)
    edge = grid.target_mask & (local_y < lawn_y + .12 - 1e-9)
    first = next((item for item in motion.segments if item.label == "flush-edge-pass"), None)
    returned = next((item for item in motion.segments if item.label == "adjacent-return-pass"), None)
    edge_area = np.count_nonzero(edge) * grid.resolution_m ** 2
    short_edge = np.count_nonzero(edge & (first_cut_times <= first.end_s)) if first is not None else 0
    short_edge *= grid.resolution_m ** 2
    aisle = [item for item in motion.segments if item.label == "planter-aisle"]
    max_aisle = max((float(np.max(abs(motion.v_mps[(motion.time_s >= seg.start_s)
                                                  & (motion.time_s <= seg.end_s)])))
                    for seg in aisle), default=0.)
    recovered = recovery.final_cut & ~recovery.primary_cut
    primary_matches = (recovery.primary_end_s is not None and np.array_equal(
        (first_cut_times <= recovery.primary_end_s) & grid.target_mask, recovery.primary_cut))
    return {
        "primary_completed": recovery.primary_completed,
        "primary_end_s": recovery.primary_end_s,
        "primary_fraction": recovery.primary_fraction,
        "final_fraction": recovery.final_fraction,
        "primary_largest_residual_m2": recovery.primary_largest_residual_m2,
        "final_largest_residual_m2": recovery.final_largest_residual_m2,
        "recovery_added_area_m2": recovery.added_area_m2,
        "recovered_cell_count": int(recovered.sum()),
        "primary_lane_ids": recovery.primary_lane_ids,
        "recovery_lane_ids": recovery.recovery_lane_ids,
        "prefix_identical": recovery.prefix_identical,
        "actor_ledger_continuous": recovery.actor_ledger_continuous,
        "primary_mask_digest": recovery.primary_mask_digest,
        "primary_mask_matches_cut_history": primary_matches,
        "final_mask_matches_cut_history": np.array_equal(cut_mask, recovery.final_cut),
        "first_edge_pass_s": [first.start_s, first.end_s] if first else None,
        "adjacent_return_pass_s": [returned.start_s, returned.end_s] if returned else None,
        "locked_edge_area_m2": edge_area,
        "short_edge_after_first_pass_m2": short_edge,
        "aisle_speed_max_mps": max_aisle,
        "aisle_crossed": bool(aisle),
        **planner.uncovered_areas(cut_mask),
    }


def run_hero(spec, combined_policy="joint"):
    regions = resolve_regions(spec)
    xy0 = np.array([regions.initial_pose[:2]] * 2)
    yaw0 = np.full(2, regions.initial_pose[2])
    initial_check = minimum_clearance(xy0, yaw0, np.array([0., 1/240]), regions, spec.robot, spec.clearance_m)
    if not initial_check.safe:
        raise NoHeroPlan(f"initial chassis cannot fit at {initial_check.object_id}")

    terrain = _terrain(regions)
    reference, _ = hero_reference(spec, regions, terrain)
    no_plan = False
    recovery = None
    replay = None
    enclosed = None
    if spec.task == "continuous":
        from .continuous_episode import execute_continuous
        from .continuous_layout import opening_legs
        from .continuous_planner import ContinuousPlanner

        planner = ContinuousPlanner(spec)
        recovery = execute_continuous(spec, planner, opening_legs(spec))
        plan, replay = recovery.plan, recovery.replay
    elif spec.task == "enclosed":
        from .enclosed_course import run_enclosed

        plan, replay, enclosed = run_enclosed(spec, regions, reference.grid)
    elif spec.task == "product":
        from .product_course import run_product

        plan,replay,enclosed = run_product(spec,regions,reference.grid)
    elif spec.task == "efficient-product":
        from .efficient_product import run_efficient_product

        plan, replay, enclosed = run_efficient_product(spec, regions, reference.grid)
    elif spec.task == "perception-product":
        from .perception_product import run_perception_product

        plan, replay, enclosed = run_perception_product(spec, regions, reference.grid)
    elif spec.task in {"yard-product", "ordered-yard"}:
        from .yard_mission import run_yard_mission

        plan, replay, enclosed = run_yard_mission(spec, regions, reference.grid)
    else:
        try:
            plan = _plan(spec, regions, reference, combined_policy)
        except NoHeroPlan:
            if spec.expected_outcome != "SAFE_REJECTION" or spec.task not in {"edge", "corner", "outside"}:
                raise
            no_plan = True
            plan = _stopped_rejection(spec)
        if spec.mode == "causal-current-truth":
            from .dynamic import replay_dynamic

            replay = replay_dynamic(spec, plan.motion, stop_when_complete=spec.task == "combined")
    motion = plan.motion if replay is None else replay.motion
    outcome = (replay.outcome if replay is not None else "SAFE_REJECTION" if no_plan
               else getattr(plan, "outcome", "COMPLETED"))
    config, trajectory = _trajectory(spec, regions, terrain, motion)
    clearance = minimum_clearance(trajectory.position_m[:, :2], trajectory.unwrapped_yaw,
                                  trajectory.time_s, regions, spec.robot, spec.clearance_m,
                                  trajectory.blade_enabled)
    roots = generate_blade_roots(config, terrain)
    mask = grass_mask(regions, roots.root_xyz_m[:, :2])
    roots = replace(roots, **{item.name: getattr(roots, item.name)[mask] for item in fields(roots)})
    cut = compute_cut_state(config, terrain, trajectory, roots)
    story = _static_story(motion, clearance) if replay is None else _dynamic_story(replay, spec)
    events = build_events(config, trajectory, cut, roots, story=story)
    event_hash = sha256(events_to_json(events).encode()).hexdigest()
    dataset = _datasets(terrain, trajectory, roots, cut, story)
    scene_id = scenario_digest(spec)
    identity = canonical_digest({
        "scene":scene_id, "plan":plan.identity, "kernel":source_digest("hero"),
        "arrays":{name:_array_identity(values) for name, values in dataset.items()},
        "events":event_hash,
    })
    trace = EpisodeTrace(scene_id, identity, outcome, "", config, True,
                         terrain, trajectory, roots, cut, story, events, event_hash)
    metrics = evaluate_coverage(spec, trajectory, reference)
    checks = list(_motion_checks(spec, trajectory, story))

    def check(name, value, detail="", time=None):
        checks.append(Check(name, "PASS" if value else "FAIL", detail, None if value else time))

    check("continuous_body_and_cutter_clearance", clearance.safe,
          f"{clearance.object_id} margin {clearance.lower_bound_m:.6f} m at {clearance.time_s:.6f} s")
    check("locked_target_coverage", metrics.target_fraction_cut >= spec.min_coverage)
    if spec.expected_outcome is not None:
        check("expected_outcome", outcome == spec.expected_outcome, outcome)
    if spec.max_residual_m2 is not None:
        check("largest_residual", metrics.largest_residual_m2 <= spec.max_residual_m2)
    reverse = trajectory.v_mps < -1e-10
    check("reverse_blade_and_speed", bool((~trajectory.blade_enabled[reverse]).all()
          and (trajectory.v_mps[reverse] >= -.12 - 1e-10).all()))
    check("terminal_stop", trajectory.v_mps[-1] == trajectory.omega_radps[-1] == 0
          and story.rotor_fraction[-1] < 1e-9 and not story.blade_command[-1])

    grid = reference.grid
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    cells = xy_to_grid(terrain, np.column_stack((x.ravel(), y.ravel())))
    first_cut_times = cut.t_first_cut_s[cells[:, 0], cells[:, 1]].reshape(x.shape)
    actual = np.isfinite(first_cut_times) & grid.target_mask
    radius = spec.robot.blade_radius_m
    independent = swept_target_mask(trajectory, grid, radius)
    check("cut_state_agrees_with_independent_sweep", np.array_equal(actual, independent))
    # Measure event boundaries in long runs without re-sweeping every whole lane.
    count = len(motion.segments)
    endpoints = motion.segments[::max(1, count // 12)]
    boundaries = sorted({0., *(leg.end_s for leg in endpoints), trajectory.time_s[-1]})
    def agrees_at(time):
        observed = (first_cut_times <= time) & grid.target_mask
        prefix = _truncate(trajectory, time)
        exact = swept_target_mask(prefix, grid, radius)
        if np.array_equal(observed, exact):
            return True
        # At exact tangency the two independent intersection numerics can
        # round to opposite sides. Only a nanometre shell is ambiguous.
        inside = swept_target_mask(prefix, grid, radius - 1e-9)
        outside = swept_target_mask(prefix, grid, radius + 1e-9)
        return not np.any(inside & ~observed) and not np.any(observed & ~outside)

    check("cut_state_causal_prefixes", all(agrees_at(time) for time in boundaries))
    check("grass_root_timestamps_have_active_contact",
          _grass_root_contact(trajectory, roots, cut.root_first_cut_s, radius))

    first_fraction = added = outside_before = outside_after = None
    continuous = enclosed
    if recovery is not None:
        continuous = _continuous_metrics(spec, grid, recovery, planner, motion, actual, first_cut_times)
        check("measured_edge_cut", continuous["locked_edge_area_m2"] > 0.
              and continuous["short_edge_after_first_pass_m2"] >= continuous["locked_edge_area_m2"] - 1e-9)
        check("same_causal_prefix_and_actor_history", recovery.prefix_identical and recovery.actor_ledger_continuous)
        check("recovery_cuts_actual_residual", recovery.added_area_m2 > 0.
              and continuous["primary_mask_matches_cut_history"] and continuous["final_mask_matches_cut_history"])
        check("same_yard_aisle_traversed_at_low_speed", continuous["aisle_crossed"]
              and continuous["aisle_speed_max_mps"] <= .15 + 1e-9)
    if enclosed is not None and spec.task == "product":
        product = enclosed
        check("cutting_only_inside_lawn",product["travelling_footprint_stayed_in_lawn_while_cutting"])
        check("dog_yield_preserves_work_row",any(row.mode == "BRAKE" and row.blocked_by == "dog"
                                               for row in replay.actions)
              and all(row.actor_id != "dog" for row in replay.deferrals)
              and any(row.mode == "RESUME" and row.action.blade_command for row in replay.actions))
        check("hedgehog_occupancy_changes_execution",product["still_occupied_when_departed"]
              and product["other_cut_while_actor_still_present"] and product["prefix_identical"])
        check("deferred_patch_recovered",product["pending_dynamic_area_m2"] > 0.
              and product["dynamic_recovered_area_m2"] >= .90*product["pending_dynamic_area_m2"])
        check("two_distinct_closed_perimeter_passes",product["inner_added_m2"] > .10
              and product["outer_added_m2"] > .5
              and product["inner_perimeter"]["closed"] and product["outer_perimeter"]["closed"]
              and all(area > .015 for area in product["outer_trim_by_side_m2"].values())
              and all(area > .004 for area in product["inner_perimeter"]["by_side_m2"].values())
              and product["reserved_band_cut_before_trim_m2"] == 0.
              and product["after_outer_trim_mower_blade_off"]
              and product["recovery_done_s"] <= product["obstacle_trim_done_s"]
              <= product["inner_start_s"] < product["inner_done_s"]
              <= product["trim_start_s"] < product["trim_done_s"] <= product["return_start_s"])
        check("measured_dock_contact_with_blade_off",product["docking"]["contact"]
              and product["docking"]["blade_fully_stopped_before_dock"])
        product["reachable_coverage_lower_bound"] = (
            metrics.target_cut_area_m2/(metrics.target_area_m2-metrics.proven_unreachable_area_m2))
    elif enclosed is not None and spec.task == "efficient-product":
        product = enclosed
        check("first_safe_entry_begins_a_cutting_row",
              product["travelling_footprint_stayed_in_lawn_while_cutting"] and product["work_start_s"] < 20.
              and product["first_cut_distance_m"] < 1.35 and len(product["parallel_rows"]) >= 8)
        check("animals_follow_the_world_clock", bool(spec.events) and all(
            event.start_s is not None and event.trigger_region_id is None for event in spec.events))
        check("animal_paths_clear_static_props",
              all(gap >= spec.clearance_m for gap in product["actor_static_clearance_m"].values()))
        check("encounter_replay_preserves_primary_work", product["prefix_identical"]
              and product["pending_dynamic_area_m2"] <= product["dynamic_recovered_area_m2"] + .01)
        check("two_certified_perimeter_laps",
              all(product[name]["closed"] for name in ("inner_perimeter", "outer_perimeter"))
              and product["inner_done_s"] < product["trim_start_s"]
              and product["inner_added_m2"] > .02 and product["outer_added_m2"] > .15
              and product["remaining_cut_after_perimeter_m2"] == 0.)
        check("measured_dock_contact_with_blade_off", product["docking"]["contact"]
              and product["docking"]["blade_fully_stopped_before_dock"])
        product["reachable_coverage_lower_bound"] = (
            metrics.target_cut_area_m2/(metrics.target_area_m2-metrics.proven_unreachable_area_m2))
    elif enclosed is not None and spec.task in {"yard-product", "ordered-yard"}:
        product = enclosed
        visual = product["perception"]
        check("normal_entry_and_replanning_have_identical_prefix", product["prefix_identical"]
              and product["work_start_s"] <= visual["handoff_s"]
              and product["travelling_footprint_stayed_in_lawn_while_cutting"])
        check("unmarked_toy_remained_on_the_lawn", visual["initially_unmapped"]
              and visual["toy_stayed_on_grass"] and visual["toy_truth_travel_m"] == 0.)
        check("toy_position_maps_from_rgbd_before_route_change", visual["estimated_footprint_contains_toy"]
              and visual["first_seen_s"] < visual["handoff_s"] and visual["no_toy_trim"]
              and visual["retained_route_certification"]["status"] == "clear")
        check("short_dog_crossing_yields_and_resumes", product["dog_interaction"] is not None)
        check("persistent_hedgehog_reassigns_work_and_recovers_later",
              product["deferral"] is not None and product["pending_hedgehog_area_m2"] > .035
              and product["hedgehog_recovered_m2"] >= .75 * product["pending_hedgehog_area_m2"])
        check("animal_tracks_follow_registered_world_time", _event_ledger_agrees(spec,regions,replay)
              and all(event.start_s is not None and event.trigger_region_id is None for event in spec.events))
        check("independent_actor_clearance_from_registered_solids",
              all(gap >= spec.clearance_m for gap in product["actor_static_clearance_m"].values()))
        check("productive_trim_and_docking", product["planter_trim_added_m2"] > .015
              and product["outer_perimeter"]["closed"] and product["outer_added_m2"] > .15
              and product["docking"]["contact"] and product["docking"]["blade_fully_stopped_before_dock"])
    elif enclosed is not None and spec.task == "perception-product":
        product = enclosed
        perception = product["perception"]
        check("first_safe_entry_begins_a_cutting_row", product["work_start_s"] < 20.
              and product["travelling_footprint_stayed_in_lawn_while_cutting"])
        check("toy_absent_from_initial_map", perception["initially_unmapped"])
        check("toy_detected_and_relocated_from_pixels", perception["distinct_map_centres_m"] >= .16
              and perception["estimated_footprint_contains_toy"])
        check("visual_mapping_handoff_replayed_exactly", product["prefix_identical"])
        check("visual_track_precedes_mapper_and_avoids_toy",
              perception["first_seen_s"] < perception["handoff_s"] and perception["no_toy_trim"])
        check("observed_relocation_releases_the_infield_for_repair",
              perception["relocation_reacquired"]
              and perception["repair_map_observed_s"] <= product["primary_stop_s"]
              and product["infield_repair_added_m2"] > .5)
        check("hedgehog_causes_a_settled_yield", product["hedgehog_interaction"]["performed"])
        check("moving_actor_paths_clear_static_props",
              all(gap >= spec.clearance_m for gap in product["actor_static_clearance_m"].values()))
        check("known_planter_is_the_only_locally_trimmed_solid", product["planter_trim_added_m2"] > .01
              and perception["no_toy_trim"])
        check("adaptive_edge_work_and_docking", product["outer_perimeter"]["closed"]
              and product["outer_added_m2"] > .15 and product["docking"]["contact"]
              and product["docking"]["blade_fully_stopped_before_dock"])
    elif enclosed is not None:
        wheels_on_lawn = np.all(grass_mask(regions, cut.wheel_contact_xy_m))
        angled = len(enclosed["new_trim_area_by_side_m2"]) > 4
        recovered = enclosed["recovery_by_actor"]
        check("entire_chassis_and_wheels_contained", enclosed["travelling_footprint_stayed_in_lawn"]
              and bool(wheels_on_lawn))
        check("causal_interruption_recovered", enclosed["prefix_identical"]
              and enclosed["pending_dynamic_area_m2"] > .1
              and enclosed["dynamic_recovered_area_m2"] == enclosed["pending_dynamic_area_m2"])
        if angled:
            check("each_actor_left_and_recovered_its_own_patch", set(recovered) == {a.id for a in spec.actors}
                  and all(row["skipped_area_m2"] > .1 and
                          row["recovered_area_m2"] == row["skipped_area_m2"] for row in recovered.values()))
        check("interior_then_recovery_then_trim", enclosed["reserved_band_cut_before_trim_m2"] == 0.
              and enclosed["primary_stop_s"] < enclosed["recovery_done_s"] < enclosed["trim_start_s"])
        side_threshold = .015 if angled else .15
        check("one_final_perimeter_loop_cuts_all_sides", enclosed["trim_loop_closed"]
              and all(area > side_threshold for area in enclosed["new_trim_area_by_side_m2"].values()))
    if no_plan:
        check("requested_maneuver_refused_without_entry", not np.any(trajectory.v_mps)
              and not np.any(trajectory.omega_radps) and not np.any(trajectory.blade_enabled))
    elif spec.task == "corner":
        first = next(item.end_s for item in motion.segments if item.label == "first-pass")
        patch = next(item.start_s for item in motion.segments if item.label == "corner-patch")
        initial = swept_target_mask(_truncate(trajectory, first), grid, spec.robot.blade_radius_m)
        before = swept_target_mask(_truncate(trajectory, patch), grid, spec.robot.blade_radius_m)
        first_fraction = float(np.count_nonzero(initial) / np.count_nonzero(grid.target_mask))
        added = float(np.count_nonzero(independent & ~before) * grid.resolution_m ** 2)
        check("second_pass_causal_patch", np.array_equal(initial, before) and 0 < first_fraction < .9 and added > .01)
    elif spec.task == "edge":
        paved = region_mask(regions, cut.wheel_contact_xy_m, "paving")
        check("wheel_crosses_flush_paving_during_cut", bool(np.any(paved[trajectory.blade_enabled[:-1]])))
    elif spec.task == "outside":
        arc = next(item for item in motion.segments if item.label == "outside-arc")
        before = swept_target_mask(_truncate(trajectory, arc.start_s), grid, spec.robot.blade_radius_m)
        through = swept_target_mask(_truncate(trajectory, arc.end_s), grid, spec.robot.blade_radius_m)
        outside_before = float(before.sum() * grid.resolution_m ** 2)
        outside_after = float((independent & ~through).sum() * grid.resolution_m ** 2)
        check("outer_corner_cuts_on_both_faces", min(outside_before, outside_after) > 0,
              f"new cut before and after turn: {outside_before:.4f}, {outside_after:.4f} m²")
        check("unreachable_wall_strip_remains", metrics.proven_unreachable_area_m2 > 0
              and not np.any(independent & reference.proven_unreachable_mask))
    elif spec.task == "hose":
        rejoin = next(item.start_s for item in motion.segments if item.label == "hose-resume")
        prefix = swept_target_mask(_truncate(trajectory, rejoin), grid, radius)
        check("new_cut_after_hose_rejoin", bool(np.any(independent & ~prefix)))
    elif spec.task == "gap":
        from .obstacle_heroes import AISLE_SPEED_MPS, certify_gap_rejection, gap_opening

        opening = gap_opening(spec)
        heading = spec.transform[2]
        local_xy = (motion.xy - np.array(spec.transform[:2])) @ np.array(
            [[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
        yaw = motion.yaw - heading
        forward_support = (abs(np.cos(yaw)) * spec.robot.length_m / 2
                           + abs(np.sin(yaw)) * spec.robot.width_m / 2)
        front, rear = local_xy[:, 0] + forward_support, local_xy[:, 0] - forward_support
        if outcome == "SAFE_REJECTION":
            certificate = certify_gap_rejection(spec)
            stopped = motion.time_s >= motion.time_s[-1] - 2.
            check("independent_gap_rejection_certificate", certificate is not None
                  and front.max() <= opening.entrance_x_m + 1e-9
                  and np.ptp(local_xy[:, 0]) > 0.
                  and np.all((abs(motion.v_mps[stopped]) < 1e-9) & ~motion.cut_enabled[stopped]))
        else:
            within = (front >= opening.entrance_x_m) & (rear <= opening.exit_x_m)
            check("crossed_the_aisle", rear[-1] >= opening.exit_x_m)
            check("speed_through_aisle", np.all(abs(motion.v_mps[within]) <= AISLE_SPEED_MPS + 1e-9))
    if replay is not None and spec.actors:
        margin, time = _actor_margin(spec, trajectory, story)
        check("continuous_actor_protection", margin >= -1e-6, f"{margin:.6f} m", time)
        parked = np.isin(replay.mode, ("WAIT", "CLEAR_CONFIRM", "SAFE_HOLD")) & (
            story.rotor_fraction <= spec.rotor_stop_fraction)
        check("settled_hold_has_no_cutting", not np.any(trajectory.blade_enabled & parked))
        check("registered_actor_events_observed", _event_ledger_agrees(spec, regions, replay))
        if spec.task in {"crossing", "combined", "continuous", "enclosed"}:
            check("yield_and_recovery_observed", "BRAKE" in replay.mode and "RESUME" in replay.mode)
        elif spec.task == "hold":
            check("hold_never_resumes", "BRAKE" in replay.mode and "RESUME" not in replay.mode)
        if spec.task == "combined":
            check("each_ball_entry_has_its_own_yield", _entry_responses(spec, replay))
        if spec.task in {"continuous", "enclosed"}:
            check("each_actor_entry_has_its_own_yield",
                  _entry_responses(spec, replay, minimum_entries=1 if spec.task == "enclosed" else 2))
    fault_times = [item.first_violation_s for item in checks if item.first_violation_s is not None]
    verdict = HeroVerdict("VALID", outcome, all(item.status=="PASS" for item in checks),
                          tuple(checks), metrics, clearance, min(fault_times) if fault_times else None,
                          first_fraction, added, outside_before, outside_after)
    return HeroEpisode(trace, verdict, reference, plan, *_frames(spec, motion), replay, continuous)
