from dataclasses import replace
from math import pi

import numpy as np
import pytest

from mower_pov.cases.contracts_v2 import ActorSpec
from mower_pov.cases.dynamic import replay_dynamic
from mower_pov.cases.hero_motion import Segment

from test_yield_states import make_case


@pytest.mark.parametrize(("dwell", "outcome"), ((1., "SAFE_HOLD"), (2.2, "SAFETY_VIOLATION")))
def test_actor_can_leave_the_crossing_and_return_after_restart(dwell, outcome):
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec

    actor = ActorSpec("dog", "dog", .27, (1.50, 1.35))
    script = EventSpec(actor.id, "gate", "crossing", (
        ActorWaypoint((1.50, -1.50), 4.5),
        ActorWaypoint((1.50, -1.50), dwell),
        ActorWaypoint((1.50, .18), 2.),
    ))
    spec, nominal = make_case(actor, events=(script,))
    replay = replay_dynamic(spec, nominal)

    modes = replay.mode
    brake_entries = np.flatnonzero((modes == "BRAKE") & np.r_[True, modes[:-1] != "BRAKE"])
    assert len(brake_entries) == 2
    assert "RESUME" in modes[brake_entries[0]:brake_entries[1]]
    assert replay.outcome == outcome
    assert replay.actor_xy_m[-1, 0, 1] == .18
    assert [(event.event_id, event.kind, event.count) for event in replay.events] == [
        ("crossing", "triggered", 1), ("crossing", "completed", 1),
    ]


def test_return_during_spinup_cancels_rejoin_before_the_chassis_moves():
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec

    actor = ActorSpec("dog", "dog", .27, (1.50, 1.35))
    script = EventSpec(actor.id, "gate", "crossing", (
        ActorWaypoint((1.50, -1.50), 4.5), ActorWaypoint((1.50, -1.50), .15),
        ActorWaypoint((1.50, .18), 2.),
    ))
    spec, nominal = make_case(actor, events=(script,))
    replay = replay_dynamic(spec, nominal)

    resume = np.flatnonzero(replay.mode == "RESUME")
    interrupted = resume[-1] + 1
    assert np.all(replay.motion.blade_command[resume])
    assert np.all(replay.motion.xy[resume[0]:] == replay.motion.xy[resume[0]])
    assert replay.mode[interrupted] == "WAIT"
    assert not replay.motion.blade_command[interrupted]
    assert 0. < replay.motion.rotor_fraction[interrupted] < 1.
    assert replay.outcome == "SAFE_HOLD"


def test_repeat_trigger_requires_a_new_entry_and_preserves_the_actor():
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec

    actor = ActorSpec("dog", "dog", .27, (1.65, 2.5))
    script = EventSpec(actor.id, "gate", "gate-crossing",
                       (ActorWaypoint((1.65, 2.8), .40),), True)
    spec, nominal = make_case(
        actor, events=(script,),
        segments=(
            Segment("line", .65, .20, False, "outbound"),
            Segment("pivot", pi, .80, False, "turn"),
            Segment("line", .65, .20, False, "inbound"),
        ),
    )
    replay = replay_dynamic(spec, nominal)
    triggered = [event for event in replay.events if event.kind == "triggered"]
    assert [event.count for event in triggered] == [1, 2]
    assert triggered[1].time_s - triggered[0].time_s > 5
    assert np.all(np.isfinite(replay.actor_xy_m[:, 0]))
    once = replay_dynamic(replace(spec, events=(replace(script, repeat=False),)), nominal)
    assert [event.count for event in once.events if event.kind == "triggered"] == [1]
