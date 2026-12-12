"""Strict loading for the versioned polygonal scene contract."""

from dataclasses import replace
from importlib.resources import files
import json
from math import ceil, isfinite
from pathlib import Path

from jsonschema import Draft202012Validator

from .contracts_v2 import ActorSpec, ActorWaypoint, BASE_ROBOT, EventSpec, HeroSpec, WORLD_HZ
from .contracts_v2 import ObservationFault, RegionShape, hero_identity_data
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
    task = data["task"]
    blade_radius = float(data["robot"].get("blade_radius_m", BASE_ROBOT.blade_radius_m))
    if not isfinite(blade_radius):
        raise ValueError("robot.blade_radius_m must be finite")
    robot = replace(BASE_ROBOT, blade_radius_m=blade_radius)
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
    events = tuple(EventSpec(
        event["actor_id"], event.get("trigger_region_id"), event.get("id", f"event-{index + 1}"),
        tuple(ActorWaypoint(_point(node["xy_m"]), float(node["travel_s"]))
              for node in event.get("waypoints", ())), event.get("repeat", False),
        float(event["start_s"]) if "start_s" in event else None,
    ) for index, event in enumerate(data["events"]))
    _require_unique(events, "event")
    if any(e.actor_id not in {a.id for a in actors} or
           e.trigger_region_id is not None and e.trigger_region_id not in {r.id for r in regions}
           for e in events):
        raise ValueError("event references unknown actor or region")
    if task in {"yard-product", "ordered-yard"}:
        toys = {actor.id for actor in actors if actor.kind == "toy"}
        if len(toys) != 1 or any(event.actor_id in toys for event in events):
            raise ValueError("a yard product requires one stationary unmapped toy")
    static = data["mode"] == "offline_plan_replay"
    constraints = data["constraints"]
    duration = int(data["termination"]["max_sim_time_s"])
    for actor in actors:
        programs = tuple(event for event in events if event.actor_id == actor.id)
        scheduled = [event for event in programs if event.start_s is not None]
        if not scheduled:
            continue
        if len(scheduled) != len(programs) or any(event.repeat for event in scheduled):
            raise ValueError("a clock-driven actor requires exclusively nonrepeating time events")
        previous_end = -1
        for event in sorted(scheduled, key=lambda item: item.start_s):
            start = ceil(event.start_s * WORLD_HZ)
            if start < previous_end:
                raise ValueError("clock-driven actor events overlap")
            previous_end = start + sum(ceil(point.travel_s * WORLD_HZ) for point in event.waypoints)
            if previous_end > duration * WORLD_HZ:
                raise ValueError("clock-driven event ends outside the case time budget")
    faults = tuple(ObservationFault(float(fault["start_s"]), float(fault["end_s"]), fault["kind"],
                                    fault.get("actor_id")) for fault in data.get("observation_faults", ()))
    if any(not 0 <= f.start_s < f.end_s <= duration for f in faults):
        raise ValueError("fault interval must have positive length and fit the simulation duration")
    if any(f.actor_id is not None and f.actor_id not in {a.id for a in actors} for f in faults):
        raise ValueError("fault references unknown actor")
    if static and (actors or events or faults or constraints.keys() != {"clearance_m"}):
        raise ValueError("static runs cannot have actors, triggered events, or dynamic settings")
    dynamic_tasks = {"crossing", "hold", "combined", "continuous", "enclosed", "product",
                     "efficient-product", "perception-product", "yard-product", "ordered-yard"}
    if task in dynamic_tasks and static:
        raise ValueError("this task requires causal execution")
    if data["observation"] != ("known_static_geometry" if static else "current_truth_geometry"):
        raise ValueError("observation provider differs from the execution mode")
    residual = data["expected"].get("max_residual_m2")
    return HeroSpec(
        version=2, id=data["id"], seed=int(data["seed"]), mode=data["mode"], robot=robot,
        regions=regions, transform=_point(data["transform"]), initial_pose=_point(data["initial_pose"]),
        observation=data["observation"], task=task, duration_s=duration,
        min_coverage=float(data["expected"]["min_coverage"]),
        max_residual_m2=float(residual) if residual is not None else None,
        clearance_m=float(constraints["clearance_m"]),
        actors=actors, events=events, assets=tuple(data.get("assets", [])),
        observation_faults=faults, animal_keepout_m=float(constraints.get("animal_keepout_m", .60)),
        clear_confirm_s=float(constraints.get("clear_confirm_s", 1.)),
        rotor_stop_fraction=float(constraints.get("rotor_stop_fraction", .001)),
        rotor_stop_hold_s=float(constraints.get("rotor_stop_hold_s", .25)),
        planner=data.get("planner"),
        expected_outcome=data["expected"].get("outcome"),
        camera_forward_m=float(data.get("camera_forward_m", .18)),
    )


def load_hero_spec(path: Path) -> HeroSpec:
    return parse_hero_spec(read_json(Path(path)))


def normalize_hero_spec(spec: HeroSpec) -> bytes:
    return json.dumps(hero_identity_data(spec), sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
