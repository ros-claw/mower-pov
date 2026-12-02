from dataclasses import replace

import numpy as np

from mower_pov.cases.contracts_v2 import ActorSpec, ActorWaypoint, EventSpec, ObservationFault
from mower_pov.cases.dynamic import load_checkpoint, replay_dynamic, save_checkpoint
from mower_pov.cases.hero_motion import Segment

from test_yield_states import make_case


def _case(*, crossing=True, task="enclosed"):
    dog = ActorSpec("dog", "dog", .27, (1.65, 1.35))
    events = (EventSpec(dog.id, "gate", "crossing", (ActorWaypoint((1.65, -1.8), 5.),)),)
    spec, nominal = make_case(
        dog if crossing else replace(dog, initial_xy_m=(1.65, 3.5)),
        events=events if crossing else (),
        segments=(Segment("line", 3., .30, True, "interior-dog-row"),
                  Segment("line", .60, .30, True, "next-row")),
    )
    return replace(spec, task=task), nominal


def test_actor_defers_only_the_interrupted_row_after_verified_clearance():
    spec, nominal = _case()
    replay = replay_dynamic(spec, nominal, stop_when_complete=True)
    motion = replay.motion
    interrupted = np.flatnonzero(replay.task_mode == "DEFERRED")
    assert interrupted.size
    first = interrupted[0]
    assert replay.mode[first] == "BRAKE"
    assert replay.blocked_by[first] == "dog"
    before_yield = np.arange(len(motion.time_s)) < first
    assert np.any(motion.cut_enabled & before_yield & (motion.v_mps > .1))
    assert not np.any(motion.blade_command[interrupted])

    confirming = np.flatnonzero(replay.mode == "CLEAR_CONFIRM")
    resumed = np.flatnonzero(replay.mode == "RESUME")[0]
    assert len(confirming) == 240
    assert resumed == confirming[-1] + 1
    assert np.all(motion.v_mps[confirming] == 0.)
    assert np.all(motion.rotor_fraction[confirming] <= spec.rotor_stop_fraction)
    assert replay.task_mode[resumed] == "DEFERRED"
    moving_after_clear = interrupted[(interrupted >= resumed) & (motion.v_mps[interrupted] > .1)]
    assert np.ptp(motion.xy[moving_after_clear, 0]) > 1.
    assert not np.any(motion.cut_enabled[moving_after_clear])
    assert np.any(motion.cut_enabled & (motion.xy[:, 0] > 3.2))
    assert replay.outcome == "COMPLETED"
    assert replay.protection_margin_m.min() >= 0.
    assert motion.xy[-1, 0] == 3.6


def test_unavailable_observation_stops_without_marking_an_actor_deferral():
    spec, nominal = _case(crossing=False)
    fault = ObservationFault(3., 3.5, "drop")
    replay = replay_dynamic(replace(spec, observation_faults=(fault,)), nominal,
                            stop_when_complete=True)
    assert "BRAKE" in replay.mode
    assert "observation-unavailable" in replay.blocked_by
    assert "DEFERRED" not in replay.task_mode
    assert np.any(replay.motion.cut_enabled & (replay.motion.xy[:, 0] > 2.5))
    assert replay.outcome == "COMPLETED"


def test_enclosed_case_without_actor_yield_keeps_existing_execution():
    spec, nominal = _case(crossing=False)
    actual = replay_dynamic(spec, nominal, stop_when_complete=True)
    control = replay_dynamic(replace(spec, task="continuous"), nominal, stop_when_complete=True)
    assert "DEFERRED" not in actual.task_mode
    np.testing.assert_array_equal(actual.motion.blade_command, control.motion.blade_command)
    np.testing.assert_array_equal(actual.motion.xy, control.motion.xy)
    assert actual.actions == control.actions


def test_serialization_preserves_row_deferral_until_the_next_piece(tmp_path):
    spec, nominal = _case()
    complete = replay_dynamic(spec, nominal)
    cutoff = int(np.flatnonzero(complete.task_mode == "DEFERRED")[0]) + 10
    prefix = replay_dynamic(spec, nominal, stop_tick=cutoff)
    path = tmp_path / "yield-restart.json"
    save_checkpoint(path, prefix.checkpoint)
    suffix = replay_dynamic(spec, nominal, checkpoint=load_checkpoint(path))
    np.testing.assert_array_equal(suffix.task_mode, complete.task_mode[cutoff:])
    np.testing.assert_array_equal(suffix.motion.blade_command, complete.motion.blade_command[cutoff:])
    assert complete.actions == prefix.actions + suffix.actions
