from hashlib import sha256
from importlib.resources import files
from pathlib import Path
import json

import pytest

from mower_pov.cases.schema import load_spec
from mower_pov.cases.schema_v2 import load_hero_spec, normalize_hero_spec


@pytest.fixture
def scene():
    return {
        "version": 2, "id": "schema-v2-test", "seed": 17, "mode": "offline_plan_replay",
        "units": {"length": "m", "time": "s", "angle": "rad"}, "frame": "right-handed-z-up",
        "robot": {"length_m": .50, "width_m": .42, "track_m": .32, "blade_radius_m": .14,
                  "max_speed_mps": .30, "max_accel_mps2": .35, "max_omega_radps": .80,
                  "max_alpha_radps2": 1.20},
        "regions": [
            {"id":"lawn","kind":"grass","polygon_xy_m":[[-1.2,0],[1.2,0],[1.2,.8],[-1.2,.8]]},
            {"id":"edge-band","kind":"target","polygon_xy_m":[[-1.2,0],[1.2,0],[1.2,.12],[-1.2,.12]]},
            {"id":"yard","kind":"drivable","polygon_xy_m":[[-2,-.45],[2,-.45],[2,1.4],[-2,1.4]]},
            {"id":"patio","kind":"paving","polygon_xy_m":[[-1.2,-.45],[1.2,-.45],[1.2,0],[-1.2,0]]},
        ],
        "transform": [0,0,0], "initial_pose": [-1.48,.05,0],
        "observation": "known_static_geometry", "task": "edge",
        "constraints": {"clearance_m": .035}, "termination": {"max_sim_time_s":45},
        "expected": {"min_coverage": .98, "max_residual_m2": .01}, "actors": [], "events": [],
    }


def _load(tmp_path, data):
    path = tmp_path/"spec.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("invalid", ["unknown", "units", "bowtie", "nan", "infinity", "negative_radius",
                                    "duplicate_actor", "asset_path", "duration"])
def test_invalid_v2_is_rejected(tmp_path, scene, invalid):
    if invalid == "unknown":
        scene["ignore_wall"] = True
    elif invalid == "units":
        scene["units"]["length"] = "cm"
    elif invalid == "bowtie":
        scene["regions"][0]["polygon_xy_m"] = [[0,0],[1,1],[0,1],[1,0]]
    elif invalid == "nan":
        scene["initial_pose"][0] = float("nan")
    elif invalid == "infinity":
        scene["termination"]["max_sim_time_s"] = float("inf")
    elif invalid in {"negative_radius", "duplicate_actor"}:
        scene.update(mode="causal-current-truth", observation="current_truth_geometry")
        actor = {"id":"dog", "kind":"dog", "radius_m":.3, "initial_xy_m":[0,0]}
        scene["actors"] = [actor, actor.copy()] if invalid == "duplicate_actor" else [dict(actor, radius_m=-.1)]
    elif invalid == "asset_path":
        scene["assets"] = ["../../private"]
    else:
        scene["termination"]["max_sim_time_s"] = 0
    with pytest.raises(ValueError):
        load_hero_spec(_load(tmp_path, scene))


def test_duplicate_json_fields_rejected(tmp_path, scene):
    path = _load(tmp_path, scene)
    path.write_text(path.read_text().replace('"version": 2', '"version": 2, "version": 2'))
    with pytest.raises(ValueError, match="duplicate"):
        load_hero_spec(path)


def test_schema_version_dispatch_and_canonical_identity(tmp_path, scene):
    def identity(data):
        path = _load(tmp_path, data)
        assert load_spec(path).case == load_hero_spec(path)
        return sha256(normalize_hero_spec(load_hero_spec(path))).hexdigest()

    original = identity(scene)
    scene["regions"].reverse()
    scene["initial_pose"][2] = 0.0
    assert identity(scene) == original
    scene["regions"][0]["kind"] = "solid"
    assert identity(scene) != original


def test_public_and_packaged_schemas_match():
    root = Path(__file__).resolve().parents[2]
    for v in (1, 2):
        name = f"scenario-v{v}.schema.json"
        assert json.loads((root/"schemas"/name).read_text()) == json.loads(
            files("mower_pov.cases").joinpath(name).read_text())
    assert load_spec(root/"scenarios/static/S01-01-thin-diagonal.json").case.version == 1


def test_causal_script_is_typed_and_fault_intervals_are_checked(tmp_path, scene):
    scene.update(mode="causal-current-truth", observation="current_truth_geometry", task="crossing")
    scene["regions"].append(dict(id="cross-entry", kind="trigger",
                                 polygon_xy_m=[[-1.2, 0.], [-.8, 0.], [-.8, .3], [-1.2, .3]]))
    scene["actors"] = [dict(id="dog", kind="dog", radius_m=.28, initial_xy_m=[0., .9])]
    scene["events"] = [dict(id="first", actor_id="dog", trigger_region_id="cross-entry",
                            waypoints=[dict(xy_m=[0., -.8], travel_s=3.)])]
    scene["observation_faults"] = [dict(kind="drop", start_s=4., end_s=4.25, actor_id="dog")]
    scene["expected"]["outcome"] = "COMPLETED"
    spec = load_hero_spec(_load(tmp_path, scene))
    assert spec.events[0].waypoints[0].xy_m == (0., -.8)
    assert spec.observation_faults[0].kind == "drop"
    assert spec.expected_outcome == "COMPLETED"
    scene["observation_faults"][0]["end_s"] = 3.5
    with pytest.raises(ValueError, match="fault interval"):
        load_hero_spec(_load(tmp_path, scene))
