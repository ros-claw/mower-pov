from dataclasses import replace
from math import pi

import numpy as np
import pytest

from mower_pov.cases.contracts_v2 import ActorSpec
from mower_pov.cases.dynamic import load_checkpoint, replay_dynamic, save_checkpoint
from mower_pov.cases.hero_motion import Segment
from mower_pov.cutting import compute_cut_state

from test_yield_states import make_case


def test_serialized_restart_reproduces_world_cutting_and_event_order(tmp_path):
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec
    from mower_pov.cases.hero import _terrain, _trajectory
    from mower_pov.cases.hero_motion import MotionTrace
    from mower_pov.cases.regions import resolve_regions
    from mower_pov.terrain import generate_blade_roots

    actor = ActorSpec("dog", "dog", .27, (1.50, 1.35))
    script = EventSpec(actor.id, "gate", "crossing", (
        ActorWaypoint((1.50, -1.50), 4.5),
        ActorWaypoint((1.50, -1.50), 2.2),
        ActorWaypoint((1.50, -.15), 2.),
    ))
    spec, nominal = make_case(
        actor, events=(script,),
        segments=(Segment("line", 3., .30, True, "mow"), Segment("pivot", pi / 2, .8, False, "turn")),
    )
    whole = replay_dynamic(spec, nominal)
    states = whole.mode
    brakes = np.flatnonzero((states == "BRAKE") & np.r_[True, states[:-1] != "BRAKE"])
    assert len(brakes) == 2
    ticks = [np.flatnonzero(states == "WAIT")[5], np.flatnonzero(states == "RESUME")[3], brakes[1] - 3]
    # The actor stays at the endpoint. A second independent run checks checkpointing mid-turn.
    away = replace(spec, actors=(replace(actor, initial_xy_m=(1.5, 3.5)),), events=())
    turn = replay_dynamic(away, nominal)
    runs = [(spec, whole, tick) for tick in ticks] + [
        (away, turn, np.flatnonzero(turn.motion.omega_radps > .4)[7]),
    ]
    movement_fields = ("time_s", "xy", "yaw", "v_mps", "omega_radps", "blade_command", "rotor_fraction")
    replay_fields = ("mode", "task_mode", "actor_xy_m", "actor_yaw", "actor_distance_m",
                     "clearance_m", "protection_margin_m")
    path = tmp_path / "replay.json"
    for case, uninterrupted, tick in runs:
        prefix = replay_dynamic(case, nominal, stop_tick=int(tick))
        save_checkpoint(path, prefix.checkpoint)
        suffix = replay_dynamic(case, nominal, checkpoint=load_checkpoint(path))
        assert suffix.outcome == uninterrupted.outcome
        assert suffix.motion.time_s[0] == int(tick) / 240
        assert suffix.checkpoint == uninterrupted.checkpoint
        for attr in replay_fields:
            actual = np.concatenate((getattr(prefix, attr), getattr(suffix, attr)[1:]))
            np.testing.assert_array_equal(actual, getattr(uninterrupted, attr))
        joined = {}
        for attr in movement_fields:
            joined[attr] = np.concatenate((getattr(prefix.motion, attr), getattr(suffix.motion, attr)[1:]))
            np.testing.assert_array_equal(joined[attr], getattr(uninterrupted.motion, attr))
        for attr in ("observations", "actions", "events"):
            assert getattr(prefix, attr) + getattr(suffix, attr) == getattr(uninterrupted, attr)

    regions = resolve_regions(case)
    terrain = _terrain(regions)
    config, trajectory = _trajectory(case, regions, terrain, uninterrupted.motion)
    _, replayed = _trajectory(case, regions, terrain, MotionTrace(**joined, segments=()))
    roots = generate_blade_roots(config, terrain)
    reference = compute_cut_state(config, terrain, trajectory, roots)
    reconstructed = compute_cut_state(config, terrain, replayed, roots)
    np.testing.assert_array_equal(reference.t_first_cut_s, reconstructed.t_first_cut_s)
    np.testing.assert_array_equal(reference.root_first_cut_s, reconstructed.root_first_cut_s)


def test_checkpoint_rejects_another_scene_and_tampered_payload(tmp_path):
    actor = ActorSpec("dog", "dog", .27, (1.65, 2.5))
    spec, nominal = make_case(actor)
    prefix = replay_dynamic(spec, nominal, stop_tick=303)
    path = tmp_path / "replay.json"
    save_checkpoint(path, prefix.checkpoint)
    with pytest.raises(ValueError, match="scene or route"):
        replay_dynamic(replace(spec, seed=2), nominal, checkpoint=load_checkpoint(path))
    content = path.read_text()
    path.write_text(content.replace('"tick":303', '"tick":304'))
    with pytest.raises(ValueError, match="checksum"):
        load_checkpoint(path)


def test_completed_replay_waits_for_an_active_actor_to_finish_at_a_frame_boundary():
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec

    actor = ActorSpec("dog", "dog", .27, (1.65, 2.5))
    script = EventSpec(actor.id, "gate", "long-exit", (ActorWaypoint((1.65, 3.1), 4.15),))
    spec, nominal = make_case(
        actor, events=(script,), segments=(Segment("line", .20, .20, True, "short-work"),)
    )
    full = replay_dynamic(spec, nominal)
    compact = replay_dynamic(spec, nominal, stop_when_complete=True)

    final = compact.checkpoint.tick
    assert compact.outcome == "COMPLETED"
    assert final % 8 == 0
    assert nominal.time_s[-1] < compact.events[-1].time_s <= compact.motion.time_s[-1]
    assert compact.motion.time_s[-1] < spec.duration_s
    assert compact.events[-1].kind == "completed"
    assert compact.motion.rotor_fraction[-1] <= .001
    assert compact.checkpoint.world.rotor_quiet_ticks >= 60
    np.testing.assert_array_equal(compact.motion.xy, full.motion.xy[:final + 1])
    assert compact.events == full.events
