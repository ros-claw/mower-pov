from dataclasses import replace

import numpy as np

from mower_pov.cases.contracts_v2 import ActorSpec, ActorWaypoint, EventSpec, WORLD_HZ
from mower_pov.cases.dynamic import load_checkpoint, replay_dynamic, save_checkpoint
from mower_pov.cases.hero_motion import Segment

from test_yield_states import make_case, rectangle


def _two_crossings():
    dog = ActorSpec("dog", "dog", .27, (1.65, 1.35))
    hedgehog = ActorSpec("hedgehog", "hedgehog", .16, (4.65, 1.35))
    events = (
        EventSpec(dog.id, "gate", "dog-crossing", (ActorWaypoint((1.65, -1.8), 5.),)),
        EventSpec(hedgehog.id, "hedgehog-gate", "hedgehog-crossing",
                  (ActorWaypoint((4.65, 0.), 2.), ActorWaypoint((4.65, 0.), 2.),
                   ActorWaypoint((4.65, -1.8), 3.))),
    )
    spec, nominal = make_case(dog, events=events, duration=45, segments=(
        Segment("line", 3., .30, True, "interior-dog-row"),
        Segment("line", 3., .30, True, "interior-hedgehog-row"),
    ))
    regions = (*spec.regions, rectangle("hedgehog-gate", 3.028, -.2, 3.5, .2, "trigger"))
    return replace(spec, task="enclosed", actors=(dog, hedgehog), regions=regions), nominal


def test_each_crossing_defers_its_own_unfinished_lane(tmp_path):
    spec, nominal = _two_crossings()
    replay = replay_dynamic(spec, nominal, stop_when_complete=True)

    assert replay.outcome == "COMPLETED"
    assert replay.protection_margin_m.min() >= 0.
    assert [e.actor_id for e in replay.events if e.kind == "triggered"] == ["dog", "hedgehog"]
    changes = np.r_[True, replay.mode[1:] != replay.mode[:-1]]
    resumes = np.flatnonzero((replay.mode == "RESUME") & changes)
    assert len(resumes) == 2
    for actor, resume in zip(spec.actors, resumes, strict=True):
        brakes = np.flatnonzero((replay.mode == "BRAKE") & (replay.blocked_by == actor.id))
        assert brakes.size and brakes[0] < resume
        assert replay.task_mode[brakes[0]] == replay.task_mode[resume] == "DEFERRED"
        assert replay.motion.rotor_fraction[resume] <= spec.rotor_stop_fraction
        assert not replay.motion.blade_command[resume]
        row = next(segment for segment in replay.motion.segments
                   if segment.label == f"interior-{actor.id}-row")
        end = np.searchsorted(replay.motion.time_s, row.end_s)
        assert np.ptp(replay.motion.xy[resume:end, 0]) > .5
        assert not np.any(replay.motion.cut_enabled[resume:end])

    cutoff = int(resumes[-1]) + WORLD_HZ // 2
    assert replay.task_mode[cutoff] == "DEFERRED"
    partial = replay_dynamic(spec, nominal, stop_tick=cutoff)
    path = tmp_path / "hedgehog-checkpoint.json"
    save_checkpoint(path, partial.checkpoint)
    continued = replay_dynamic(spec, nominal, checkpoint=load_checkpoint(path), stop_when_complete=True)
    assert continued.outcome == replay.outcome
    assert partial.actions + continued.actions == replay.actions
    assert partial.events + continued.events == replay.events
    np.testing.assert_array_equal(continued.task_mode, replay.task_mode[cutoff:])
    np.testing.assert_array_equal(continued.motion.blade_command, replay.motion.blade_command[cutoff:])
