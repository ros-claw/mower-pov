from dataclasses import replace
from math import hypot, pi

from mower_pov.actors.triggers import ActorState
from mower_pov.cases.contracts_v2 import BASE_ROBOT, WORLD_HZ, HeroSpec, ObservationFault, RegionShape
from mower_pov.cases.dynamic import CurrentWorldState
from mower_pov.cases.observation import ObservationHistory
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.yard_perception import YardPerception, classify_toy_route
from mower_pov.policies.task_execution import TaskProgress


def _observer(*, solids=(), faults=()):
    bounds = ((-4., -3.), (4., -3.), (4., 3.), (-4., 3.))
    course = tuple(RegionShape(kind, kind, bounds) for kind in ("grass", "drivable", "target"))
    spec = HeroSpec(2, "yard-test", 1, "causal-current-truth", BASE_ROBOT, (*course, *solids),
                    (0., 0., 0.), (0., 0., 0.), "current_truth_geometry", "perception-product",
                    10, .1, None, .035, observation_faults=faults)
    return YardPerception(spec, resolve_regions(spec))


def _sample(observer, tick, pose, *actors):
    world = CurrentWorldState(tick, pose, 0., 0., 0., 0, tuple(actors), (), TaskProgress(), (), 1., None)
    return observer(world, ObservationHistory(), tick / WORLD_HZ)[0]


def test_blind_opening_has_no_toy_estimate_and_unobserved_is_not_clearance():
    sense = _observer()
    truck = ActorState("toy-truck", "toy", .167, (2., .03))
    observation = _sample(sense, 0, (0., 0., pi), truck)

    assert sense.toy_track is None
    assert sense.toy_history == []
    assert observation.actor_estimates == ()
    result = classify_toy_route(sense.toy_track, [(0., 0., 0.), (2., 0., 0.)], BASE_ROBOT, .035)
    assert (result.status, result.basis, result.margin_m) == ("unknown", "unobserved", None)


def test_camera_loss_does_not_release_previously_occupied_space():
    sense = _observer()
    truck = ActorState("toy-truck", "toy", .167, (1.8, .05))
    _sample(sense, 0, (0., 0., 0.), truck)
    initial = sense.toy_track
    observation = _sample(sense, 3 * WORLD_HZ, (0., 0., pi), truck)

    estimate, = observation.actor_estimates
    assert estimate.sample_time_s == 0.
    assert estimate.xy_m == (initial.x, initial.y)
    assert sense.toy_track.age_ticks == 3 * WORLD_HZ
    assert sense.toy_track.uncertainty >= initial.uncertainty
    assert len(sense.toy_history) == 1
    straight = classify_toy_route(sense.toy_track, [(0., 0., 0.), (2., 0., 0.)], BASE_ROBOT, .035)
    assert (straight.status, straight.basis) == ("blocked", "retained_visual_occupancy")


def test_retained_position_certifies_a_reverse_and_parallel_escape():
    sense = _observer()
    truck = ActorState("toy-truck", "toy", .167, (1.8, .05))
    _sample(sense, 0, (0., 0., 0.), truck)
    _sample(sense, 2 * WORLD_HZ, (0., 0., pi), truck)

    for route in ([(0., 0., 0.), (-1., 0., 0.)], [(0., .82, 0.), (2.6, .82, 0.)]):
        result = classify_toy_route(sense.toy_track, route, BASE_ROBOT, .035)
        assert (result.status, result.basis) == ("clear", "retained_visual_occupancy")
        assert result.margin_m > 0.


def test_an_empty_camera_frame_does_not_remove_remembered_occupancy():
    sense = _observer()
    truck = ActorState("toy-truck", "toy", .167, (1.8, .05))
    _sample(sense, 0, (0., 0., 0.), truck)

    empty = _sample(sense, 3 * WORLD_HZ, (0., 0., 0.))
    estimate, = empty.actor_estimates
    assert estimate.id == "toy-truck"
    assert sense.toy_track.age_ticks == 3 * WORLD_HZ
    assert estimate.sample_time_s == 0.


def test_camera_fault_withholds_truck_even_when_world_moves_it_in_view():
    faults = (ObservationFault(0., 1., "drop", "toy-truck"),
              ObservationFault(1.2, 2., "stale", "toy-truck"))
    sense = _observer(faults=faults)
    truck = ActorState("toy-truck", "toy", .167, (1.8, .1))
    first = _sample(sense, 0, (0., 0., 0.), truck)
    assert first.actor_estimates == ()
    assert sense.toy_history == []

    _sample(sense, WORLD_HZ, (0., 0., 0.), truck)
    actual_before = sense.toy_track
    moved = replace(truck, xy_m=(1.8, -.60))
    during = _sample(sense, 3 * WORLD_HZ // 2 + WORLD_HZ // 10, (0., 0., 0.), moved)
    estimate, = during.actor_estimates
    assert estimate.xy_m == (actual_before.x, actual_before.y)
    assert estimate.sample_time_s == 1.
    assert len(sense.toy_history) == 1

    _sample(sense, 2 * WORLD_HZ, (0., 0., 0.), moved)
    assert hypot(sense.toy_track.x - 1.8, sense.toy_track.y + .60) <= sense.toy_track.uncertainty


def test_shifted_truck_placement_changes_the_sensed_route_decision():
    original, shifted = _observer(), _observer()
    truck = ActorState("toy-truck", "toy", .167, (1.8, .10))
    for sense, actor in ((original, truck), (shifted, replace(truck, xy_m=(1.8, -.65)))):
        _sample(sense, 0, (0., 0., 0.), actor)

    route = [(0., .10, 0.), (2.5, .10, 0.)]
    assert classify_toy_route(original.toy_track, route, BASE_ROBOT, .035).status == "blocked"
    assert classify_toy_route(shifted.toy_track, route, BASE_ROBOT, .035).status == "clear"
    assert original.toy_frames[0]["pixels_sha256"] != shifted.toy_frames[0]["pixels_sha256"]


def test_nearby_animal_sensor_detects_behind_mower_but_respects_planter_occlusion():
    planter = RegionShape("planter", "solid", ((.65, -.6), (.95, -.6), (.95, .6), (.65, .6)))
    dog = ActorState("dog", "dog", .46, (-1.7, -.2))
    hedgehog = ActorState("hedgehog", "hedgehog", .16, (1.55, .03))
    sense = _observer(solids=(planter,))

    blocked = _sample(sense, 0, (0., 0., 0.), dog, hedgehog)
    dog_reading, = blocked.actor_estimates
    assert dog_reading.id == "dog"
    assert hypot(dog_reading.xy_m[0] + 1.7, dog_reading.xy_m[1] + .2) < .035
    assert dog_reading.sample_time_s == 0.

    exposed = _sample(sense, WORLD_HZ, (0., 1.8, 0.), dog, hedgehog)
    assert {actor.id for actor in exposed.actor_estimates} == {"dog", "hedgehog"}
    outside_range = _sample(sense, 2 * WORLD_HZ, (0., 1.8, 0.), replace(dog, xy_m=(-5., -.2)))
    assert outside_range.actor_estimates == ()


def test_partly_occluded_dog_can_be_localized_from_its_visible_arc():
    planter = RegionShape("planter", "solid", ((.85, -.45), (1.2, -.45), (1.2, .45), (.85, .45)))
    dog = ActorState("dog", "dog", .46, (1.4842, -.3354))
    sense = _observer(solids=(planter,))

    observation = _sample(sense, 0, (0., 0., 1.008), dog)
    reading, = observation.actor_estimates
    error = hypot(reading.xy_m[0] - dog.xy_m[0], reading.xy_m[1] - dog.xy_m[1])
    assert error <= reading.radius_m - dog.radius_m
    assert reading.radius_m < .56
