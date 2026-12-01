from dataclasses import replace
from math import pi

import numpy as np

from mower_pov.cases.contracts_v2 import ActorSpec, BASE_ROBOT, HeroSpec, RegionShape
from mower_pov.cases.hero_motion import Segment, primitive_trace
from mower_pov.cases.dynamic import replay_dynamic


def rectangle(id, x0, y0, x1, y1, kind="drivable"):
    return RegionShape(id, kind, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def make_case(actor, *, events=(), segments=(), duration=24):
    spec = HeroSpec(
        2, "H06-fixture", 95, "causal_current_truth", BASE_ROBOT,
        (
            rectangle("yard", -4, -4, 4, 4),
            rectangle("grass", -4, -4, 4, 4, "grass"),
            rectangle("target", 0, -.12, 3, .12, "target"),
            rectangle("gate", .028, -1, .50, 1, "trigger"),
        ),
        (0., 0., 0.), (0., 0., 0.), "current_truth_geometry", "dog_yield", duration,
        .90, None, .035, (actor,), events,
    )
    if not segments:
        segments = (Segment("line", 3., .30, True, "mow"),)
    return spec, primitive_trace(spec.initial_pose, segments, spec.robot)


def test_held_actor_keeps_chassis_and_blade_stopped_with_pending_task():
    actor = ActorSpec("hedgehog", "hedgehog", .16, (1.45, .05))
    spec, nominal = make_case(actor)
    replay = replay_dynamic(spec, nominal)

    brake = np.flatnonzero(replay.mode == "BRAKE")
    wait = np.flatnonzero(replay.mode == "WAIT")
    assert replay.outcome == "SAFE_HOLD"
    assert replay.mode[-1] == "WAIT"
    assert brake.size and wait.size
    assert replay.motion.v_mps[brake[0]] > 0.
    assert not replay.motion.blade_command[brake[0]]
    assert replay.motion.rotor_fraction[brake[0]] == 1.
    assert 0 < replay.motion.rotor_fraction[wait[0]] < 1.
    assert replay.motion.cut_enabled[brake[0]]
    assert not replay.motion.cut_enabled[-1]
    assert replay.motion.rotor_fraction[-1] == 0.
    assert np.all(replay.motion.xy[wait] == replay.motion.xy[wait[0]])
    assert replay.motion.xy[-1, 0] < 1.
    assert replay.clearance_m.min() >= .60
    assert replay.protection_margin_m.min() >= 0.


def test_brake_interrupts_arc_translation_and_rotation_together():
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec

    actor = ActorSpec("dog", "dog", .25, (1.62, 1.38))
    gate = EventSpec(actor.id, "gate", "enters-during-arc",
                     (ActorWaypoint((1.24, .60), 1.4),))
    spec, nominal = make_case(
        actor, events=(gate,), segments=(Segment("arc", pi / 2, .48, True, "work-turn", .6),)
    )
    replay = replay_dynamic(spec, nominal)

    first = np.flatnonzero(replay.mode == "BRAKE")[0]
    stop = np.flatnonzero(replay.mode == "WAIT")[0]
    motion = replay.motion
    assert replay.task_mode[first] == "TURN"
    assert motion.v_mps[first] > 0. and motion.omega_radps[first] > 0.
    assert np.max(np.diff(motion.v_mps[first:stop + 1])) <= 0.
    assert np.max(np.diff(motion.omega_radps[first:stop + 1])) <= 0.
    assert 0. < motion.yaw[first] < motion.yaw[stop] < pi / 2
    assert np.all(motion.yaw[stop:] == motion.yaw[stop])
    assert motion.v_mps[stop] == motion.omega_radps[stop] == 0.
    assert replay.outcome == "SAFE_HOLD"


def test_crossing_confirms_clear_then_resumes_the_unfinished_route():
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec

    actor = ActorSpec("dog", "dog", .27, (1.65, 1.35))
    crossing = EventSpec(actor.id, "gate", "crossing", (ActorWaypoint((1.65, -1.8), 5.),))
    spec, nominal = make_case(actor, events=(crossing,))
    replay = replay_dynamic(spec, nominal)

    confirm = np.flatnonzero(replay.mode == "CLEAR_CONFIRM")
    resume = np.flatnonzero(replay.mode == "RESUME")
    assert len(confirm) == 240
    assert resume[0] - confirm[0] == 240
    assert np.all(replay.motion.v_mps[confirm] == 0.)
    assert np.all(replay.motion.rotor_fraction[confirm[-60:]] <= .001)
    assert replay.motion.rotor_fraction[resume[0]] == 0.
    assert replay.task_mode[resume[0]] == "REJOIN"
    assert replay.outcome == "COMPLETED"
    np.testing.assert_allclose(replay.motion.xy[-1], [3., 0.], atol=1e-10)
    assert replay.protection_margin_m.min() >= 0.


def test_initial_keepout_failure_remains_in_the_verdict():
    actor = ActorSpec("dog", "dog", .25, (.8, 0.))
    spec, nominal = make_case(actor)
    replay = replay_dynamic(replace(spec, duration_s=2), nominal)
    assert replay.outcome == "SAFETY_VIOLATION"
    assert replay.first_violation_s == 0.
