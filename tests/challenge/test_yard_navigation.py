from dataclasses import replace

import numpy as np

from mower_pov.cases.contracts_v2 import ActorSpec
from mower_pov.cases.dynamic import replay_dynamic
from mower_pov.cases.hero_motion import RouteBuilder, Segment
from mower_pov.cases.observation import ActorEstimate
from mower_pov.cases.product_deferral import plan_departure

from test_yield_states import make_case


def test_observed_long_hold_skips_to_other_work_and_does_not_drive_at_animal():
    actor = ActorSpec("hedgehog", "hedgehog", .16, (1.70, .0))
    route = RouteBuilder((0., 0., 0.))
    route.go(3., 0., .30, True, "sweep-row-01")
    route.go(3., -1.5, .23, False, "other-headland")
    route.go(.45, -1.5, .30, True, "sweep-row-02")
    spec, nominal = make_case(actor, segments=route.segments, duration=55)
    spec = replace(spec, task="yard-product")

    seen = []
    def dispatch(spec, pieces, index, pose, obs, actor_id, tick, wait_tick):
        observed = next(row for row in obs.actor_estimates if row.id == actor_id)
        assert isinstance(observed, ActorEstimate)
        seen.append(observed.sample_time_s)
        target = next(i for i in range(index + 1, len(pieces)) if pieces[i].label == "sweep-row-02")

        def retreat(start, goal):
            path = RouteBuilder(start)
            path.reverse(.25, "yield-retreat")
            path.go(path.x, -1.5, .24, False, "yield-south")
            path.go(*goal[:2], .25, False, "yield-new-row")
            path.pivot(goal[2], "yield-align")
            return tuple(path.segments)

        return plan_departure(spec, pieces, index, pose, retreat, actor_id, tick, wait_tick, rejoin_index=target)

    run = replay_dynamic(spec, nominal, hedgehog_dispatch=dispatch, stop_when_complete=True)
    assert run.outcome == "COMPLETED"
    decided, = run.deferrals
    assert decided.rejoin_index is not None and seen
    assert decided.time_s - decided.wait_started_s >= 4.
    assert decided.skipped_end_pose[0] == 3.
    assert decided.rejoin_pose[:2] == (3., -1.5)
    assert "other-headland" not in {piece.label for piece in run.motion.segments}
    during = run.task_mode == "DETOUR"
    assert np.any(run.motion.v_mps[during] < 0)
    assert np.all(run.motion.rotor_fraction[during] <= spec.rotor_stop_fraction)
    assert run.protection_margin_m.min() >= 0
    np.testing.assert_allclose(run.motion.xy[-1], (.45, -1.5), atol=1e-9)


def test_registered_toy_is_only_cleared_by_an_observed_swept_corridor():
    from mower_pov.cases.contracts_v2 import BASE_ROBOT
    from mower_pov.cases.hero_motion import primitive_trace
    from mower_pov.cases.observation import Observation
    from mower_pov.cases.toy_vision import ToyTrack
    from mower_pov.cases.yard_navigation import clear_registered_toy
    from mower_pov.policies.task_execution import prepare_route, task_progress

    robot = BASE_ROBOT
    track = ToyTrack(.30, .51, .167, .058, 18, 0, 0)
    toy = ActorEstimate("toy-truck","toy",(.30,.51),(0.,0.),.365,0.)
    obs = Observation(5.,5.,(0.,0.,0.),(.20,0.),(toy,),"fresh")
    legs = (Segment("line",1.,.30,False,"along"),)
    pieces = prepare_route(primitive_trace(obs.robot_pose,legs,robot),robot)
    assert clear_registered_toy(track,robot,.035,obs,pieces,task_progress(pieces)).actor_estimates == ()
    shifted = replace(obs,actor_estimates=(replace(toy,xy_m=(.30,.25)),))
    assert clear_registered_toy(track,robot,.035,shifted,pieces,task_progress(pieces)) == shifted

    turn = (Segment("arc",.9,.6,True,"turn",.30),)
    pieces = prepare_route(primitive_trace(obs.robot_pose,turn,robot),robot)
    assert clear_registered_toy(track,robot,.035,obs,pieces,task_progress(pieces)) == obs


def test_stationary_yard_case_cannot_silently_accept_a_moving_prop():
    from pathlib import Path
    import pytest
    from mower_pov.cases.schema import read_json
    from mower_pov.cases.schema_v2 import parse_hero_spec

    data = read_json(Path("scenarios/hero-video-v1/U07-yard-autonomy.json"))
    assert parse_hero_spec(data).task == "yard-product"
    data["events"].append({"actor_id":"toy-truck", "start_s":170.,
                           "waypoints":[{"xy_m":[1.5,.1], "travel_s":2.}]})
    with pytest.raises(ValueError,match="stationary"):
        parse_hero_spec(data)
