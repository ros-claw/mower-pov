"""Strict loading for the versioned polygonal scene contract."""

from dataclasses import asdict
from importlib.resources import files
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from .contracts_v2 import ActorSpec, BASE_ROBOT, EventSpec, HeroSpec, RegionShape
from .schema import read_json

_VALIDATOR = Draft202012Validator(json.loads(
    files(__package__).joinpath("scenario-v2.schema.json").read_text(encoding="utf-8")
))


def _require_unique(items, group):
    if len({item.id for item in items}) != len(items):
        raise ValueError(f"duplicate {group} IDs")


def _point(values):
    return tuple(float(value) if value else 0. for value in values)


def parse_hero_spec(data) -> HeroSpec:
    from .boundary_geometry import validate_polygon

    error = next(_VALIDATOR.iter_errors(data), None)
    if error:
        name = ".".join(map(str, error.absolute_path)) or "scene"
        raise ValueError(f"{name}: {error.message}")
    regions = tuple(sorted((
        RegionShape(row["id"], row["kind"], tuple(_point(point) for point in row["polygon_xy_m"]))
        for row in data["regions"]
    ), key=lambda item: item.id))
    for region in regions:
        validate_polygon(region.polygon_xy_m)
    _require_unique(regions, "region")
    kinds = [region.kind for region in regions]
    if kinds.count("drivable") != 1 or not {"grass", "target"} <= set(kinds):
        raise ValueError("v2 requires one drivable polygon and at least one grass and target polygon")

    actors = tuple(ActorSpec(row["id"], row["kind"], float(row["radius_m"]), _point(row["initial_xy_m"]))
                   for row in data["actors"])
    _require_unique(actors, "actor")
    events = tuple(EventSpec(**event) for event in data["events"])
    if any(e.actor_id not in {a.id for a in actors} or e.trigger_region_id not in {r.id for r in regions}
           for e in events):
        raise ValueError("event references unknown actor or region")
    static = data["mode"] == "offline_plan_replay"
    if static and (actors or events):
        raise ValueError("static runs cannot have actors or triggered events")
    if data["observation"] != ("known_static_geometry" if static else "current_truth_geometry"):
        raise ValueError("observation provider differs from the execution mode")
    residual = data["expected"].get("max_residual_m2")
    return HeroSpec(
        version=2, id=data["id"], seed=int(data["seed"]), mode=data["mode"], robot=BASE_ROBOT,
        regions=regions, transform=_point(data["transform"]), initial_pose=_point(data["initial_pose"]),
        observation=data["observation"], task=data["task"], duration_s=int(data["termination"]["max_sim_time_s"]),
        min_coverage=float(data["expected"]["min_coverage"]),
        max_residual_m2=float(residual) if residual is not None else None,
        clearance_m=float(data["constraints"]["clearance_m"]),
        actors=actors, events=events, assets=tuple(data.get("assets", [])),
    )


def load_hero_spec(path: Path) -> HeroSpec:
    return parse_hero_spec(read_json(Path(path)))


def normalize_hero_spec(spec: HeroSpec) -> bytes:
    return json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
