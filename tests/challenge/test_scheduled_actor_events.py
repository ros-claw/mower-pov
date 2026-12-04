from copy import deepcopy
from pathlib import Path

import pytest

from mower_pov.actors.triggers import advance_actors, prepare_actor_events, update_actor_events
from mower_pov.cases.contracts_v2 import WORLD_HZ
from mower_pov.cases.schema import read_json
from mower_pov.cases.schema_v2 import parse_hero_spec


def _case():
    source = read_json(Path("scenarios/hero-video-v1/U04-product-mission.json"))
    event = source["events"][0]
    event.pop("trigger_region_id")
    event["start_s"] = .025
    source["events"] = [event]
    return source


def _play(spec, mower_xy):
    programs, actors, states = prepare_actor_events(spec)
    events = []
    for tick in range(9*WORLD_HZ):
        actors, completed = advance_actors(programs, actors, states, tick)
        actors, states, started = update_actor_events(programs, actors, states, mower_xy, tick)
        events.extend((*completed, *started))
    return events, actors


def test_clock_driven_actor_crossing_is_independent_of_mower_position():
    spec = parse_hero_spec(_case())
    far = _play(spec, (-80., 40.))
    close = _play(spec, (-.06, 2.48))
    assert far == close
    assert [(row.time_s, row.kind) for row in far[0]] == [(.025, "triggered"), (8.325, "completed")]
    assert far[1][0].xy_m == (-1.55, -3.7)


def test_world_clock_and_mower_gate_cannot_both_trigger_one_event():
    scene = _case()
    scene["events"][0]["trigger_region_id"] = "dog-north-row-trigger"
    with pytest.raises(ValueError):
        parse_hero_spec(scene)


def test_overlapping_clock_programs_for_the_same_actor_are_rejected():
    scene = _case()
    other = deepcopy(scene["events"][0])
    other["id"] = "second-crossing"
    other["start_s"] = 1.
    scene["events"].append(other)
    with pytest.raises(ValueError, match="overlap"):
        parse_hero_spec(scene)


def test_timed_animal_path_is_checked_continuously_against_the_planter():
    from mower_pov.cases.efficient_product import actor_static_clearances
    from mower_pov.cases.regions import resolve_regions

    scene = _case()
    safe = parse_hero_spec(scene)
    assert actor_static_clearances(safe, resolve_regions(safe))["dog"] >= .035
    scene["actors"][0]["initial_xy_m"][0] = -.83
    scene["events"][0]["waypoints"][0]["xy_m"][0] = -.83
    clipped = parse_hero_spec(scene)
    assert actor_static_clearances(clipped, resolve_regions(clipped))["dog"] < 0.
