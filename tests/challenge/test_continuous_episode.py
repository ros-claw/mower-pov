from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.contracts_v2 import ActorSpec, ActorWaypoint, EventSpec, ObservationFault
from mower_pov.cases.dynamic import replay_dynamic
from mower_pov.cases.hero_motion import Segment

from test_yield_states import make_case


@pytest.fixture(scope="module")
def lawn_episode():
    from mower_pov.cases.continuous_episode import execute_continuous
    from mower_pov.cases.continuous_layout import opening_legs
    from mower_pov.cases.continuous_planner import ContinuousPlanner
    from mower_pov.cases.schema_v2 import load_hero_spec

    scenario = Path(__file__).resolve().parents[2] / "scenarios/hero-video-v1/U01-continuous-lawn.json"
    spec = load_hero_spec(scenario)
    planner = ContinuousPlanner(spec)
    return spec, planner, execute_continuous(spec, planner, opening_legs(spec))


@pytest.mark.parametrize("mutation", ("tick", "cutter", "actor", "event"))
def test_causal_prefix_proof_detects_timeline_mutations(mutation):
    from mower_pov.cases.continuous_episode import _prefix_identical

    dog = ActorSpec("d", "dog", .27, (1.65, 1.35))
    crossing = EventSpec(dog.id, "gate", "crossing", (ActorWaypoint((1.65, -1.8), 5.),))
    spec, nominal = make_case(dog, events=(crossing,))
    complete = replay_dynamic(spec, nominal, stop_when_complete=True)
    boundary = 9.
    prefix = replay_dynamic(spec, nominal, stop_tick=int(boundary * 240))
    assert _prefix_identical(prefix, complete, boundary)
    if mutation == "tick":
        times = complete.motion.time_s.copy()
        times[111] = times[112]
        altered = replace(complete, motion=replace(complete.motion, time_s=times))
    elif mutation == "cutter":
        rotor = complete.motion.rotor_fraction.copy()
        rotor[np.flatnonzero(complete.mode == "WAIT")[100]] = 1.
        altered = replace(complete, motion=replace(complete.motion, rotor_fraction=rotor))
    elif mutation == "actor":
        tracks = complete.actor_xy_m.copy()
        tracks[1200, 0] = tracks[0, 0]
        altered = replace(complete, actor_xy_m=tracks)
    else:
        altered = replace(complete, events=complete.events[1:])
    assert not _prefix_identical(prefix, altered, boundary)


def test_an_actor_cannot_reactivate_after_the_primary_handoff():
    from mower_pov.cases.continuous_episode import _actor_ledger_continuous

    dog = ActorSpec("d", "dog", .27, (1.65, 1.35))
    crossing = EventSpec(dog.id, "gate", "crossing", (ActorWaypoint((1.65, -1.8), 5.),))
    spec, nominal = make_case(dog, events=(crossing,))
    complete = replay_dynamic(spec, nominal, stop_when_complete=True)
    boundary = 9.
    primary = replay_dynamic(spec, nominal, stop_tick=int(boundary * 240))
    assert _actor_ledger_continuous(primary, complete, boundary)

    actor_reentry = replace(complete.events[0], time_s=10., count=2)
    reactivated = replace(complete, events=(*complete.events, actor_reentry))
    assert not _actor_ledger_continuous(primary, reactivated, boundary)

    tracks = complete.actor_xy_m.copy()
    tracks[2410:, 0] = tracks[0, 0]
    reset_mid_episode = replace(complete, actor_xy_m=tracks)
    assert not _actor_ledger_continuous(primary, reset_mid_episode, boundary)


def test_unavailable_observations_prevent_a_recovery_handoff():
    from mower_pov.cases.continuous_episode import execute_continuous
    from mower_pov.cases.continuous_planner import ContinuousPlanner

    dog = ActorSpec("dog", "dog", .27, (1.65, 2.5))
    spec, _ = make_case(dog)
    spec = replace(spec, observation_faults=(ObservationFault(0., spec.duration_s, "drop"),))
    opening = (Segment("line", 3., .27, True, "primary"),)
    episode = execute_continuous(spec, ContinuousPlanner(spec), opening)

    assert episode.replay.outcome == "SAFE_HOLD"
    assert not episode.primary_completed and episode.primary_end_s is None
    assert not episode.recovery_lane_ids
    assert episode.primary_fraction == episode.final_fraction == 0.
    assert not episode.replay.motion.cut_enabled.any()


def test_recovery_starts_at_actual_parked_tick_and_retains_one_shot_actors(lawn_episode):
    spec, _, episode = lawn_episode
    replay = episode.replay
    motion = replay.motion
    nominal_park = next(row for row in episode.plan.motion.segments if row.label == "primary-parked")
    actual_park = next(row for row in motion.segments if row.label == "primary-parked")
    handoff = round(episode.primary_end_s * 240)

    assert replay.outcome == "COMPLETED"
    assert episode.primary_completed and episode.prefix_identical and episode.actor_ledger_continuous
    assert handoff == round(actual_park.end_s * 240) - 1
    assert actual_park.start_s > nominal_park.start_s + 1.
    assert motion.v_mps[handoff] == motion.omega_radps[handoff] == motion.rotor_fraction[handoff] == 0.
    np.testing.assert_array_equal(motion.time_s, np.arange(len(motion.time_s)) / 240)
    assert tuple((event.event_id, event.kind, event.count) for event in replay.events) == (
        ("dog-crosses", "triggered", 1), ("dog-crosses", "completed", 1),
        ("hedgehog-pauses-and-leaves", "triggered", 1), ("hedgehog-pauses-and-leaves", "completed", 1),
    )
    assert replay.events[-1].time_s < episode.primary_end_s
    assert replay.protection_margin_m.min() >= 0.
    assert .80 < episode.primary_fraction < .95 <= spec.min_coverage <= episode.final_fraction
    assert episode.added_area_m2 > .4
    assert episode.primary_largest_residual_m2 > spec.max_residual_m2 >= episode.final_largest_residual_m2


def test_recovery_first_cut_times_require_effective_blade_contact(lawn_episode):
    from mower_pov.cases.hero import _grass_root_contact, _terrain, _trajectory
    from mower_pov.cutting import compute_cut_state
    from mower_pov.terrain import generate_blade_roots, xy_to_grid

    spec, planner, episode = lawn_episode
    motion = episode.replay.motion
    terrain = _terrain(planner.regions)
    config, trajectory = _trajectory(spec, planner.regions, terrain, motion)
    roots = generate_blade_roots(config, terrain)
    cut = compute_cut_state(config, terrain, trajectory, roots)
    x, y = np.meshgrid(planner.grid.x_m, planner.grid.y_m)
    row, col = xy_to_grid(terrain, np.column_stack((x.ravel(), y.ravel()))).T
    times = cut.t_first_cut_s[row, col].reshape(x.shape)
    np.testing.assert_array_equal((times <= episode.primary_end_s) & planner.grid.target_mask, episode.primary_cut)
    np.testing.assert_array_equal(np.isfinite(times) & planner.grid.target_mask, episode.final_cut)

    radius = spec.robot.blade_radius_m
    assert _grass_root_contact(trajectory, roots, cut.root_first_cut_s, radius)
    late = np.flatnonzero(np.isfinite(cut.root_first_cut_s) & (cut.root_first_cut_s > episode.primary_end_s))
    assert late.size > 0
    resume_tick = np.flatnonzero((motion.time_s > episode.primary_end_s) & motion.cut_enabled)[0]
    separation = np.linalg.norm(roots.root_xyz_m[late, :2] - motion.xy[resume_tick], axis=1)
    target = late[np.argmax(separation)]
    assert separation.max() > radius
    forged = cut.root_first_cut_s.copy()
    forged[target] = motion.time_s[resume_tick]
    assert not _grass_root_contact(trajectory, roots, forged, radius)
    forged[target] = episode.primary_end_s
    assert not _grass_root_contact(trajectory, roots, forged, radius)
