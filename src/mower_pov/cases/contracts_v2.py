"""Frozen v2 scene inputs in SI units."""

from dataclasses import asdict, dataclass
from typing import Literal

from .contracts import RobotSpec

BASE_ROBOT = RobotSpec(.50, .42, .32, .14, .30, .35, .80, 1.20)
WORLD_HZ = 240
STATIC_CLEARANCE_M = .035

RegionKind = Literal["grass", "paving", "drivable", "solid", "cutter_forbidden", "target", "trigger"]
Point = tuple[float, float]
Pose = tuple[float, float, float]


@dataclass(frozen=True)
class RegionShape:
    id: str
    kind: RegionKind
    polygon_xy_m: tuple[Point, ...]


@dataclass(frozen=True)
class ActorSpec:
    id: str
    kind: str
    radius_m: float
    initial_xy_m: Point


@dataclass(frozen=True)
class ActorWaypoint:
    xy_m: Point
    travel_s: float


@dataclass(frozen=True)
class EventSpec:
    actor_id: str
    trigger_region_id: str | None
    id: str = ""
    waypoints: tuple[ActorWaypoint, ...] = ()
    repeat: bool = False
    start_s: float | None = None


@dataclass(frozen=True)
class ObservationFault:
    start_s: float
    end_s: float
    kind: Literal["drop", "stale"]
    actor_id: str | None = None


@dataclass(frozen=True)
class HeroSpec:
    version: int
    id: str
    seed: int
    mode: str
    robot: RobotSpec
    regions: tuple[RegionShape, ...]
    transform: Pose
    initial_pose: Pose
    observation: str
    task: str
    duration_s: int
    min_coverage: float
    max_residual_m2: float | None
    clearance_m: float
    actors: tuple[ActorSpec, ...] = ()
    events: tuple[EventSpec, ...] = ()
    assets: tuple[str, ...] = ()
    observation_faults: tuple[ObservationFault, ...] = ()
    animal_keepout_m: float = .60
    clear_confirm_s: float = 1.
    rotor_stop_fraction: float = .001
    rotor_stop_hold_s: float = .25
    expected_outcome: str | None = None
    camera_forward_m: float = .18
    planner: str | None = None


def hero_identity_data(spec: HeroSpec) -> dict:
    data = asdict(spec)
    if spec.planner is None:
        del data["planner"]
    for event in data["events"]:
        if event["start_s"] is None:
            del event["start_s"]
        if event["trigger_region_id"] is None:
            del event["trigger_region_id"]
    if spec.mode == "offline_plan_replay":
        # The first three v2 episodes retain their original scene digests.
        for name in ("observation_faults", "animal_keepout_m", "clear_confirm_s",
                     "rotor_stop_fraction", "rotor_stop_hold_s"):
            del data[name]
        if spec.expected_outcome is None:
            del data["expected_outcome"]
    if spec.camera_forward_m == .18:
        del data["camera_forward_m"]
    return data
