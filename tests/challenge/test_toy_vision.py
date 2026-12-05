from dataclasses import replace
from math import cos, hypot, inf, pi, sin

import pytest

from mower_pov.cases.toy_vision import ToyTracker, estimate_toy, render_toy_camera


@pytest.mark.parametrize("pose", [(0., 0., pi), (0., 0., pi / 2.)])
def test_truck_outside_onboard_field_of_view_is_unmapped(pose):
    frame = render_toy_camera(pose, (2., 0.), ())
    assert frame == render_toy_camera(pose, None, ())
    assert estimate_toy(frame, pose) is None


def test_planter_blocks_the_blue_and_yellow_pixels():
    pose = (0., 0., 0.)
    truck = (2., 0.)
    planter = ((.9, -.35), (1.25, -.35), (1.25, .35), (.9, .35))

    assert estimate_toy(render_toy_camera(pose, truck, ()), pose) is not None
    occluded = render_toy_camera(pose, truck, (planter,))
    assert occluded == render_toy_camera(pose, None, (planter,))
    assert estimate_toy(occluded, pose) is None


def test_color_without_depth_does_not_register_occupancy():
    pose = (0., 0., 0.)
    frame = render_toy_camera(pose, (1.8, .10), ())
    assert estimate_toy(frame, pose) is not None
    assert estimate_toy(replace(frame, depth=(inf,) * len(frame.depth)), pose) is None


def test_depth_without_truck_colors_does_not_register_occupancy():
    pose = (0., 0., 0.)
    frame = render_toy_camera(pose, (1.8, .10), ())
    assert estimate_toy(frame, pose) is not None
    assert estimate_toy(replace(frame, rgb=bytes(len(frame.rgb))), pose) is None


@pytest.mark.parametrize("pose", [(0., 0., 0.), (4., .10, pi), (2.15, -1.2, pi / 2.)])
def test_observations_from_different_headings_localize_the_same_truck(pose):
    truck = (2., .10)
    observation = estimate_toy(render_toy_camera(pose, truck, ()), pose)

    assert observation is not None
    assert hypot(observation.x - truck[0], observation.y - truck[1]) <= observation.uncertainty
    assert observation.uncertainty < .14
    assert observation.radius >= .16


def test_partly_clipped_truck_keeps_a_conservative_center_bound():
    pose = (0., 0., 135. * pi / 180.)
    truck = (.5 * cos(95. * pi / 180.), .5 * sin(95. * pi / 180.))
    observation = estimate_toy(render_toy_camera(pose, truck, ()), pose)

    assert observation is not None
    assert hypot(observation.x - truck[0], observation.y - truck[1]) <= observation.uncertainty


def test_world_changes_outside_view_do_not_update_the_tracker():
    pose = (0., 0., 0.)
    tracker = ToyTracker()
    old = (1.8, .14)
    new = (-1.6, .20)
    first = tracker.update(estimate_toy(render_toy_camera(pose, old, ()), pose), 20)

    unseen_move = estimate_toy(render_toy_camera(pose, new, ()), pose)
    stale = tracker.update(unseen_move, 50)
    assert unseen_move is None
    assert first is not None and stale is not None
    assert (stale.x, stale.y, stale.last_seen_tick) == (first.x, first.y, 20)
    assert stale.age_ticks == 30
    assert stale.uncertainty > first.uncertainty

    turned = (0., 0., pi)
    seen_move = estimate_toy(render_toy_camera(turned, new, ()), turned)
    relocated = tracker.update(seen_move, 90)
    assert relocated is not None
    assert relocated.last_seen_tick == 90
    assert relocated.age_ticks == 0
    assert hypot(relocated.x - new[0], relocated.y - new[1]) <= relocated.uncertainty


def test_multiview_track_fuses_world_samples_and_reduces_uncertainty():
    tracker = ToyTracker()
    truck = (2., .10)
    eastbound, westbound = (0., 0., 0.), (4., .10, pi)
    first = tracker.update(estimate_toy(render_toy_camera(eastbound, truck, ()), eastbound), 10)
    fused = tracker.update(estimate_toy(render_toy_camera(westbound, truck, ()), westbound), 20)

    assert first is not None and fused is not None
    assert fused.last_seen_tick == 20
    assert fused.uncertainty < first.uncertainty
    assert hypot(fused.x - truck[0], fused.y - truck[1]) <= fused.uncertainty
def test_toy_guard_uses_body_sweep_for_parallel_passing_and_brakes_for_crossing():
    from mower_pov.cases.contracts_v2 import BASE_ROBOT
    from mower_pov.cases.observation import ActorEstimate, Observation
    from mower_pov.policies.task_execution import TaskProgress
    from mower_pov.policies.yield_controller import YieldController

    controller = YieldController(BASE_ROBOT, .55, .035, 1.25, .25)
    toy = ActorEstimate("toy", "toy", (.2, .51), (0., 0.), .224, 0.)
    obs = Observation(0., 0., (0., 0., 0.), (.30, 0.), (toy,), "fresh")
    progress = TaskProgress(nominal_v_mps=.30)
    assert controller.blocker(obs, progress, 0.) == ""
    crossing = replace(toy, velocity_mps=(0., -.18))
    assert controller.blocker(replace(obs, actor_estimates=(crossing,)), progress, 0.) == "toy"
    turning = replace(progress, nominal_omega_radps=1.)
    assert controller.blocker(obs, turning, 0.) == "toy"


def test_old_occupied_region_requires_a_consistent_reacquisition():
    from types import SimpleNamespace
    from mower_pov.cases.perception_product import _confirmed_relocation
    from mower_pov.cases.toy_vision import ToyTrack

    original = ToyTrack(.68, -.3, .167, .06, 10, 4800, 0)
    moved = replace(original, x=1.4, y=-1.7, last_seen_tick=24000)
    consistent = tuple({"time_s": time, "x_m": 1.4, "y_m": -1.7, "uncertainty_m": .06}
                       for time in (99.6, 99.8, 100.))
    observer = SimpleNamespace(track=moved, history=consistent)
    assert _confirmed_relocation(observer, original, 20.) == moved
    assert _confirmed_relocation(SimpleNamespace(track=moved, history=consistent[-1:]), original, 20.) is None
    assert _confirmed_relocation(observer, original, 102.) is None
