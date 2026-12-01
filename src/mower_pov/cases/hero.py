"""Execute v2 static cases with the existing trace and evidence format."""

from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256

import numpy as np

from ..cache import _array_identity, _datasets
from ..contracts import AudioConfig, CameraConfig, GrassConfig, MowerConfig, RenderConfig
from ..contracts import RunConfig, StoryState, Terrain, WorldConfig
from ..cutting import compute_cut_state
from ..events import build_events, events_to_json
from ..motion import trajectory_from_path
from ..policies.edge_coverage import NoHeroPlan, plan_edge_coverage
from ..terrain import generate_blade_roots, xy_to_grid
from .boundary_geometry import minimum_clearance
from .contracts import STATIC_CUT_HEIGHT_M
from .coverage_v2 import evaluate_coverage, swept_target_mask
from .evaluation import Check, _motion_checks
from .hero_motion import RouteBuilder, map_motion, primitive_trace
from .legacy import EpisodeTrace
from .reachability import WitnessClearanceError, build_reference
from .regions import grass_mask, region_mask, resolve_regions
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


def _run_config(spec, duration, size):
    width, depth = size
    outside = (width, depth, width + 1, depth + 1)
    return RunConfig(
        seed=spec.seed,
        world=WorldConfig(width, depth, float(duration), 240, .01, outside),
        mower=MowerConfig(**asdict(spec.robot), blade_xy_m=(0., 0.), row_spacing_m=.25),
        camera=CameraConfig((.18, 0., .22), 100., 12.),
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
    else:
        points = np.array([p for r in spec.regions if r.kind == "solid" for p in r.polygon_xy_m])
        boundary_x = points[:, 0].min()
        route.go(boundary_x - .40, route.y, .19, True, "reference-south")
        route.go(boundary_x - .40, y1 + .11, .19, True, "reference-west")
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
    _, witness = _trajectory(spec, regions, terrain, _reference_motion(spec))
    witnesses = (witness,) if witness.time_s[-1] <= spec.duration_s else ()
    try:
        return build_reference(spec, regions, witnesses), witnesses
    except WitnessClearanceError:
        return build_reference(spec, regions, ()), ()


def _frames(spec, motion):
    label, before = {
        "edge":("turn-to-review", 1.75),
        "corner":("corner-patch", -.45),
        "outside":("outside-arc", 3.35),
    }[spec.task]
    feature = next(item for item in motion.segments if item.label == label)
    end = int(round(motion.time_s[-1] * 30))
    count = 228 if spec.task == "outside" else 240
    start = min(max(0, round((feature.start_s-before)*30)), end-count)
    return max(0, start), min(end, max(0, start)+count)


def run_hero(spec):
    if spec.mode != "offline_plan_replay" or spec.actors or spec.events:
        raise ValueError("this stage only executes static v2 scenes")
    regions = resolve_regions(spec)
    xy0 = np.array([regions.initial_pose[:2]] * 2)
    yaw0 = np.full(2, regions.initial_pose[2])
    initial_check = minimum_clearance(xy0, yaw0, np.array([0., 1/240]), regions, spec.robot, spec.clearance_m)
    if not initial_check.safe:
        raise NoHeroPlan(f"initial chassis cannot fit at {initial_check.object_id}")

    terrain = _terrain(regions)
    reference, _ = hero_reference(spec, regions, terrain)
    plan = plan_edge_coverage(spec, regions, reference)
    motion = plan.motion
    config, trajectory = _trajectory(spec, regions, terrain, motion)
    clearance = minimum_clearance(trajectory.position_m[:, :2], trajectory.unwrapped_yaw,
                                  trajectory.time_s, regions, spec.robot, spec.clearance_m,
                                  trajectory.blade_enabled)
    roots = generate_blade_roots(config, terrain)
    mask = grass_mask(regions, roots.root_xyz_m[:, :2])
    roots = replace(roots, **{item.name: getattr(roots, item.name)[mask] for item in fields(roots)})
    cut = compute_cut_state(config, terrain, trajectory, roots)
    mode = np.full(len(motion.time_s), "PARK", dtype="U8")
    for action in motion.segments:
        label = {"line":"MOW","arc":"TURN","pivot":"TURN","reverse":"REVERSE"}.get(action.kind,"PARK")
        mode[(motion.time_s >= action.start_s) & (motion.time_s < action.end_s)] = label
    story = StoryState(np.empty((0, 6)), mode, np.zeros(len(mode), bool),
                       np.full(len(mode), "", dtype="U12"),
                       np.full(len(mode), clearance.lower_bound_m), motion.blade_command, motion.rotor_fraction)
    events = build_events(config, trajectory, cut, roots, story=story)
    event_hash = sha256(events_to_json(events).encode()).hexdigest()
    dataset = _datasets(terrain, trajectory, roots, cut, story)
    scene_id = scenario_digest(spec)
    identity = canonical_digest({
        "scene":scene_id, "plan":plan.identity, "kernel":source_digest("hero"),
        "arrays":{name:_array_identity(values) for name, values in dataset.items()},
        "events":event_hash,
    })
    trace = EpisodeTrace(scene_id, identity, "COMPLETED", "", config, True,
                         terrain, trajectory, roots, cut, story, events, event_hash)
    metrics = evaluate_coverage(spec, trajectory, reference)
    checks = list(_motion_checks(spec, trajectory, story))

    def check(name, value, detail="", time=None):
        checks.append(Check(name, "PASS" if value else "FAIL", detail, None if value else time))

    check("continuous_body_and_cutter_clearance", clearance.safe,
          f"{clearance.object_id} margin {clearance.lower_bound_m:.6f} m at {clearance.time_s:.6f} s")
    check("locked_target_coverage", metrics.target_fraction_cut >= spec.min_coverage)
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
    boundaries = sorted({0., *(leg.end_s for leg in motion.segments)})
    check("cut_state_causal_prefixes", all(
        np.array_equal((first_cut_times <= time) & grid.target_mask,
                       swept_target_mask(_truncate(trajectory, time), grid, radius)) for time in boundaries
    ))
    check("grass_root_timestamps_have_active_contact",
          _grass_root_contact(trajectory, roots, cut.root_first_cut_s, radius))

    first_fraction = added = outside_before = outside_after = None
    if spec.task == "corner":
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
    else:
        arc = next(item for item in motion.segments if item.label == "outside-arc")
        before = swept_target_mask(_truncate(trajectory, arc.start_s), grid, spec.robot.blade_radius_m)
        through = swept_target_mask(_truncate(trajectory, arc.end_s), grid, spec.robot.blade_radius_m)
        outside_before = float(before.sum() * grid.resolution_m ** 2)
        outside_after = float((independent & ~through).sum() * grid.resolution_m ** 2)
        check("outer_corner_cuts_on_both_faces", min(outside_before, outside_after) > 0,
              f"new cut before and after turn: {outside_before:.4f}, {outside_after:.4f} m²")
        check("unreachable_wall_strip_remains", metrics.proven_unreachable_area_m2 > 0
              and not np.any(independent & reference.proven_unreachable_mask))
    fault_times = [item.first_violation_s for item in checks if item.first_violation_s is not None]
    verdict = HeroVerdict("VALID", "COMPLETED", all(item.status=="PASS" for item in checks),
                          tuple(checks), metrics, clearance, min(fault_times) if fault_times else None,
                          first_fraction, added, outside_before, outside_after)
    return HeroEpisode(trace, verdict, reference, plan, *_frames(spec, motion))
