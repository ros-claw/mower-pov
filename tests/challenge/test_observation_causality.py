from dataclasses import asdict, replace

from mower_pov.cases.contracts_v2 import ActorSpec
from mower_pov.cases.dynamic import replay_dynamic

from test_yield_states import make_case


def test_same_observations_give_same_actions_until_actor_paths_diverge():
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec

    actor = ActorSpec("dog", "dog", .27, (1.65, 1.35))
    dwell = ActorWaypoint(actor.initial_xy_m, 4.)
    crossing = EventSpec(actor.id, "gate", "crossing", (dwell, ActorWaypoint((1.65, -1.8), 5.)))
    retreat = replace(crossing, waypoints=(dwell, ActorWaypoint((1.65, 2.8), 3.)))
    spec, nominal = make_case(actor, events=(crossing,))
    left = replay_dynamic(spec, nominal)
    right = replay_dynamic(replace(spec, events=(retreat,)), nominal)

    lhs = tuple(sample for sample in left.observations if sample.sample_time_s <= 4.)
    rhs = tuple(sample for sample in right.observations if sample.sample_time_s <= 4.)
    assert lhs == rhs
    assert len(lhs) == 121
    assert len(tuple(action for action in left.actions if action.time_s <= 4.)) == 241
    assert tuple(action for action in left.actions if action.time_s <= 4.) == tuple(
        action for action in right.actions if action.time_s <= 4.
    )
    assert left.actions != right.actions
    assert left.motion.time_s[1] == 1 / 240
    sample = asdict(lhs[-1])
    assert set(sample) == {
        "sample_time_s", "delivered_time_s", "robot_pose", "robot_velocity",
        "actor_estimates", "freshness",
    }
    assert set(sample["actor_estimates"][0]) == {
        "id", "kind", "xy_m", "velocity_mps", "radius_m", "sample_time_s",
    }


def test_lost_or_stale_observations_keep_yielding_after_actual_actor_leaves():
    from mower_pov.cases.contracts_v2 import ActorWaypoint, EventSpec, ObservationFault

    actor = ActorSpec("dog", "dog", .27, (1.65, 1.35))
    crossing = EventSpec(actor.id, "gate", "crossing", (ActorWaypoint((1.65, -1.8), 5.),))
    spec, nominal = make_case(actor, events=(crossing,))
    for kind, freshness in (("drop", "dropped"), ("stale", "stale")):
        fault = ObservationFault(start_s=3., end_s=25., kind=kind, actor_id=actor.id)
        replay = replay_dynamic(replace(spec, observation_faults=(fault,)), nominal)
        assert replay.outcome == "SAFE_HOLD"
        assert replay.mode[-1] == "WAIT"
        assert replay.actor_xy_m[-1, 0, 1] == -1.8
        assert replay.observations[-1].freshness == freshness
        estimates = replay.observations[-1].actor_estimates
        assert not estimates if kind == "drop" else estimates[0].sample_time_s < 3.
