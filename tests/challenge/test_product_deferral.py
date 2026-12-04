from dataclasses import replace

import numpy as np

from mower_pov.cases.contracts_v2 import ActorSpec, ActorWaypoint, BASE_ROBOT, EventSpec, ObservationFault, WORLD_HZ
from mower_pov.cases.dynamic import load_checkpoint, replay_dynamic, save_checkpoint
from mower_pov.cases.hero_motion import RouteBuilder, Segment
from mower_pov.cases.observation import ActorEstimate, Observation
from mower_pov.policies.task_execution import TaskProgress
from mower_pov.policies.yield_controller import YieldController

from test_yield_states import make_case


def _fixture():
    actor = ActorSpec("hedgehog", "hedgehog", .16, (1.45, .05))
    segments = (Segment("line", 3., .30, True, "interior-hedgehog-row"),
                Segment("line", .35, .18, True, "next-work"))
    spec, nominal = make_case(actor, segments=segments, duration=52)
    return replace(spec, task="product"), nominal


def _detour(pose, row_end):
    route = RouteBuilder(pose)
    route.reverse(.22, "hedgehog-retreat")
    route.go(route.x, -1.45, .26, False, "hedgehog-bypass-south")
    route.go(row_end[0], -1.45, .26, False, "hedgehog-bypass-east")
    route.go(*row_end[:2], .24, False, "hedgehog-rejoin")
    route.pivot(row_end[2], "hedgehog-rejoin-align")
    return tuple(route.segments)


def test_held_hedgehog_dispatches_a_real_reverse_and_other_work(tmp_path):
    spec, nominal = _fixture()
    replay = replay_dynamic(spec, nominal, hedgehog_detour=_detour, stop_when_complete=True)

    decision, = replay.deferrals
    switch = round(decision.time_s * WORLD_HZ)
    assert decision.actor_id == "hedgehog"
    assert decision.time_s - decision.wait_started_s >= 4.
    assert replay.outcome == "COMPLETED"
    assert replay.protection_margin_m.min() >= 0.0
    np.testing.assert_array_equal(replay.actor_xy_m[:, 0], np.tile((1.45, .05), (len(replay.mode), 1)))
    np.testing.assert_allclose(replay.motion.xy[-1], [3.35, 0.], atol=1e-9)
    np.testing.assert_allclose(replay.motion.xy[switch], decision.stop_pose[:2], atol=1e-9)
    switched_row = next(part for part in replay.motion.segments if part.label == "interior-hedgehog-row")
    assert switched_row.end_s == decision.time_s
    assert switched_row.end_s < next(part.start_s for part in replay.motion.segments if part.label == "next-work")
    detached = np.flatnonzero(replay.task_mode == "DETOUR")
    assert replay.motion.v_mps[detached].min() < -.08
    assert np.all(replay.motion.rotor_fraction[detached] <= spec.rotor_stop_fraction)
    assert not np.any(replay.motion.blade_command[detached])
    assert np.all(replay.motion.xy[round(decision.wait_started_s * WORLD_HZ):switch] == replay.motion.xy[switch])

    cutoff = switch + WORLD_HZ // 2
    prefix = replay_dynamic(spec, nominal, hedgehog_detour=_detour, stop_tick=cutoff)
    path = tmp_path / "detour-checkpoint.json"
    save_checkpoint(path, prefix.checkpoint)
    suffix = replay_dynamic(spec, nominal, hedgehog_detour=_detour,
                            checkpoint=load_checkpoint(path), stop_when_complete=True)
    assert suffix.deferrals == replay.deferrals
    assert prefix.actions + suffix.actions == replay.actions
    np.testing.assert_array_equal(suffix.motion.xy, replay.motion.xy[cutoff:])


def test_rearward_sweep_uses_actual_heading_and_keeps_other_actors_protected():
    controller = YieldController(BASE_ROBOT,.55,.035,1.25,.25)
    actor = ActorEstimate("hedgehog","hedgehog",(1.10,0.),(0.,0.),.16,0.)
    observation = Observation(0.,0.,(0.,0.,0.),(0.,0.),(actor,),"fresh")
    progress = TaskProgress(nominal_v_mps=-.12, mode="DETOUR")
    assert controller.blocker(observation,progress,0.) == actor.id
    assert controller.retreat_blocker(observation,progress,0.) == ""
    behind = ActorEstimate("dog","dog",(-1.05,0.),(.05,0.),.25,0.)
    both = replace(observation,actor_estimates=(actor,behind))
    assert controller.retreat_blocker(both,progress,0.) == behind.id
    assert controller.retreat_blocker(replace(observation,freshness="stale"),progress,0.) == "observation-unavailable"


def test_observation_fault_restarts_wait_before_any_detour():
    spec, nominal = _fixture()
    spec = replace(spec, observation_faults=(ObservationFault(3., 8., "stale", "hedgehog"),))
    replay = replay_dynamic(spec, nominal, hedgehog_detour=_detour, stop_when_complete=True)
    decision, = replay.deferrals
    assert decision.wait_started_s >= 8.
    assert decision.time_s >= 12.
    during_loss = (replay.motion.time_s >= 3.) & (replay.motion.time_s < 8.)
    assert np.all(replay.motion.v_mps[during_loss] == 0.)


def test_uncertified_retreat_keeps_waiting():
    spec, nominal = _fixture()

    def outside_yard(pose, row_end):
        route = RouteBuilder(pose)
        route.reverse(.22,"hedgehog-retreat")
        route.go(route.x,-4.3,.26,False,"blocked-alternate")
        route.go(*row_end[:2],.26,False,"rejoin")
        route.pivot(row_end[2],"rejoin-align")
        return tuple(route.segments)

    replay = replay_dynamic(spec, nominal, hedgehog_detour=outside_yard, stop_when_complete=True)
    assert replay.outcome == "SAFE_HOLD"
    assert not replay.deferrals
    assert replay.mode[-1] == "WAIT"
    assert np.max(replay.motion.xy[:, 0]) < .5


def test_route_builder_can_report_no_detour_without_releasing_brake():
    spec, nominal = _fixture()

    def cannot_fit(pose, row_end):
        raise ValueError("no retreat fits the boundary")

    replay = replay_dynamic(spec, nominal, hedgehog_detour=cannot_fit, stop_when_complete=True)
    assert replay.outcome == "SAFE_HOLD"
    assert not replay.deferrals and replay.motion.rotor_fraction[-1] == 0.


def test_product_dog_wait_resumes_original_cut():
    dog = ActorSpec("dog", "dog", .27, (1.65, 1.35))
    crossing = EventSpec(dog.id, "gate", "crossing", (ActorWaypoint((1.65, -1.8), 5.),))
    spec, nominal = make_case(dog, events=(crossing,), duration=30,
                              segments=(Segment("line", 3., .30, True, "interior-dog-row"),))
    replay = replay_dynamic(replace(spec, task="product"), nominal, hedgehog_detour=_detour,
                            stop_when_complete=True)
    assert replay.outcome == "COMPLETED"
    assert not replay.deferrals and "DEFERRED" not in replay.task_mode
    resume = np.flatnonzero(replay.mode == "RESUME")[0]
    assert replay.motion.blade_command[resume]
    assert np.any(replay.motion.cut_enabled[resume:])
