"""Current-truth samples and backwards-looking velocity estimates."""

from dataclasses import dataclass
from typing import Literal

from .contracts_v2 import ObservationFault, Point, Pose

OBSERVATION_HZ = 30
POLICY_HZ = 60


@dataclass(frozen=True)
class ActorEstimate:
    id: str
    kind: str
    xy_m: Point
    velocity_mps: Point
    radius_m: float
    sample_time_s: float


@dataclass(frozen=True)
class Observation:
    sample_time_s: float
    delivered_time_s: float
    robot_pose: Pose
    robot_velocity: Point  # Linear and angular chassis rates.
    actor_estimates: tuple[ActorEstimate, ...]
    freshness: Literal["fresh", "stale", "dropped"]


@dataclass(frozen=True)
class ObservationHistory:
    last_good: tuple[ActorEstimate, ...] = ()


def sample_observation(world, history: ObservationHistory, sample_time_s: float,
                       faults: tuple[ObservationFault, ...] = ()) -> tuple[Observation, ObservationHistory]:
    """Read actors at this tick and estimate velocity using the last valid sample."""
    previous = {actor.id: actor for actor in history.last_good}
    observed, last_good = [], []
    freshness = "fresh"
    active = tuple(fault for fault in faults if fault.start_s <= sample_time_s < fault.end_s)
    for actor in world.actors:
        old = previous.get(actor.id)
        effects = {fault.kind for fault in active if fault.actor_id in (None, actor.id)}
        if effects:
            if old is not None:
                last_good.append(old)
            if "drop" in effects:
                freshness = "dropped"
            elif old is not None:
                observed.append(old)
                if freshness != "dropped":
                    freshness = "stale"
            else:
                freshness = "dropped"
            continue

        velocity = (0., 0.)
        if old is not None and (dt := sample_time_s - old.sample_time_s) > 0.:
            velocity = tuple((now - before) / dt for now, before in zip(actor.xy_m, old.xy_m))
        estimate = ActorEstimate(actor.id, actor.kind, actor.xy_m, velocity, actor.radius_m, sample_time_s)
        observed.append(estimate)
        last_good.append(estimate)
    return (Observation(sample_time_s, sample_time_s, world.pose,
                        (world.v_mps, world.omega_radps), tuple(observed), freshness),
            ObservationHistory(tuple(last_good)))
