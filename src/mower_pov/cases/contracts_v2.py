"""Frozen v2 scene inputs in SI units."""

from dataclasses import dataclass
from typing import Literal

from .contracts import RobotSpec

BASE_ROBOT = RobotSpec(.50, .42, .32, .14, .30, .35, .80, 1.20)
WORLD_HZ = 240
STATIC_CLEARANCE_M = .035

RegionKind = Literal["grass", "paving", "drivable", "solid", "cutter_forbidden", "target"]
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
class EventSpec:
    actor_id: str
    trigger_region_id: str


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
