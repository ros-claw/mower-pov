from dataclasses import replace
import json
from pathlib import Path

import pytest

from mower_pov.cases.contracts_v2 import BASE_ROBOT
from mower_pov.cases.resolve import scenario_digest
from mower_pov.cases.schema import load_spec
from mower_pov.cases.schema_v2 import normalize_hero_spec, parse_hero_spec


_YARD_CASE = Path(__file__).resolve().parents[2] / "scenarios/hero-video-v1/U07-yard-autonomy.json"


@pytest.fixture
def ordered_case():
    case = json.loads(_YARD_CASE.read_text(encoding="utf-8"))
    return dict(case, id="ordered-yard-schema", task="ordered-yard")


def test_explicit_ordered_yard_cutter_survives_case_evidence_reload(tmp_path, ordered_case):
    ordinary = parse_hero_spec(ordered_case)
    ordered_case["robot"]["blade_radius_m"] = .204
    extended = parse_hero_spec(ordered_case)

    assert extended.robot == replace(BASE_ROBOT, blade_radius_m=.204)
    assert ordinary.robot == BASE_ROBOT
    assert json.loads(normalize_hero_spec(extended))["robot"]["blade_radius_m"] == .204
    assert scenario_digest(extended) != scenario_digest(ordinary)
    archived = tmp_path / "case.json"
    archived.write_text(json.dumps(ordered_case), encoding="utf-8")
    assert load_spec(archived).case == extended


def test_ordered_yard_can_use_the_original_cutter_and_yard_duration(ordered_case):
    ordered_case["termination"]["max_sim_time_s"] = 720
    explicit = parse_hero_spec(ordered_case)
    del ordered_case["robot"]["blade_radius_m"]
    default = parse_hero_spec(ordered_case)

    assert default.robot.blade_radius_m == .14
    assert default.duration_s == 720
    assert normalize_hero_spec(default) == normalize_hero_spec(explicit)


@pytest.mark.parametrize("radius", [.139, .205, float("nan")])
def test_ordered_yard_rejects_out_of_range_cutter(ordered_case, radius):
    ordered_case["robot"]["blade_radius_m"] = radius
    with pytest.raises(ValueError, match="blade_radius_m"):
        parse_hero_spec(ordered_case)


@pytest.mark.parametrize("field,value", [("width_m", .45), ("max_speed_mps", .32), ("blade_xy_m", [.01, 0.])])
def test_ordered_yard_keeps_the_original_chassis_and_mount(ordered_case, field, value):
    ordered_case["robot"][field] = value
    with pytest.raises(ValueError, match="robot"):
        parse_hero_spec(ordered_case)


def test_ordered_yard_rejects_a_scripted_toy_move(ordered_case):
    ordered_case["events"].append({"id": "toy-moves", "actor_id": "toy-truck", "start_s": 20,
                                  "waypoints": [{"xy_m": [1.5, .1], "travel_s": 3.}]})
    with pytest.raises(ValueError, match="stationary unmapped toy"):
        parse_hero_spec(ordered_case)


def test_archived_yard_identity_and_legacy_radius_limit_are_preserved():
    case = json.loads(_YARD_CASE.read_text(encoding="utf-8"))
    spec = parse_hero_spec(case)
    assert spec.robot == BASE_ROBOT
    assert scenario_digest(spec) == "762d919c3fe418edc887dac48a9c93cba2213d9cc976d43609066f737f45a510"

    case["robot"]["blade_radius_m"] = .195
    with pytest.raises(ValueError, match="blade_radius_m"):
        parse_hero_spec(case)
