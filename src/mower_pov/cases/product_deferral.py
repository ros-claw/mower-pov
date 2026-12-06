"""Certify a blade-off departure from an observation-blocked production row."""

from dataclasses import dataclass, replace
from math import atan2, cos, sin

import numpy as np

from ..policies.task_execution import prepare_route
from .boundary_geometry import minimum_clearance
from .contracts_v2 import Pose, WORLD_HZ
from .hero_motion import Segment, primitive_trace
from .observation import OBSERVATION_HZ
from .regions import resolve_regions


HEDGEHOG_WAIT_TICKS = 4 * WORLD_HZ
HEDGEHOG_ROW = "interior-hedgehog-row"


@dataclass(frozen=True)
class HedgehogDeferral:
    actor_id: str
    time_s: float
    wait_started_s: float
    segment_index: int
    segment_label: str
    stop_pose: Pose
    skipped_end_pose: Pose
    detour: tuple[Segment, ...]
    static_clearance_m: float
    rejoin_index: int | None = None
    rejoin_pose: Pose | None = None


def held_hedgehog(route, progress, observation, safety, tick, *, sweep_rows=False):
    """Identify the still-blocking animal from a fresh delivered observation."""
    if (progress.complete or not progress.blade_command or safety.mode != "WAIT"
            or observation.freshness != "fresh"):
        return ""
    piece = route[progress.segment_index]
    if not (piece.kind == "line" and (piece.label.startswith("sweep-row-") if sweep_rows
                                     else piece.label == HEDGEHOG_ROW)):
        return ""
    time_s = tick / WORLD_HZ
    x, y, yaw = observation.robot_pose
    c, s = cos(yaw), sin(yaw)
    return next((actor.id for actor in observation.actor_estimates
                 if actor.id == safety.blocked_by and actor.kind == "hedgehog"
                 and (actor.xy_m[0] - x) * c + (actor.xy_m[1] - y) * s > 0.
                 and 0. <= time_s - actor.sample_time_s <= 1 / OBSERVATION_HZ + 1e-10), "")


def _around_angle(angle):
    return atan2(sin(angle), cos(angle))


def plan_departure(spec, route, index, stop_pose, builder, actor_id, tick, wait_started_tick, *,
                   rejoin_index=None):
    """Certify a retreat from the actual stopped pose, with the original row end as its rejoin."""
    row = route[index]
    row_end = row.pose_at(row.distance)
    if rejoin_index is not None and not index < rejoin_index < len(route):
        return None
    target = row_end if rejoin_index is None else route[rejoin_index].origin
    try:
        detour = tuple(builder(stop_pose, target))
        if not detour or detour[0].kind != "reverse" or any(leg.blade_command for leg in detour):
            return None
        trace = primitive_trace(stop_pose, detour, spec.robot)
    except ValueError:
        return None
    yaw = trace.yaw[-1] - target[2]
    if (np.linalg.norm(trace.xy[-1] - target[:2]) > 1e-8 or abs(_around_angle(yaw)) > 1e-8):
        return None
    clearance = minimum_clearance(trace.xy, trace.yaw, trace.time_s, resolve_regions(spec),
                                  spec.robot, spec.clearance_m)
    if not clearance.safe:
        return None
    return HedgehogDeferral(actor_id, tick / WORLD_HZ, wait_started_tick / WORLD_HZ, index,
                            row.label, stop_pose, row_end, detour, clearance.lower_bound_m,
                            rejoin_index, target if rejoin_index is not None else None)


def splice_departure(spec, route, record):
    """Forward the existing route after the detour without a pose or yaw jump."""
    index = record.segment_index
    trace = primitive_trace(record.stop_pose, record.detour, spec.robot)
    bypass = tuple(replace(piece, mode="DETOUR") for piece in prepare_route(trace, spec.robot))
    next_index = index + 1 if record.rejoin_index is None else record.rejoin_index
    target = record.rejoin_pose if record.rejoin_pose is not None else record.skipped_end_pose
    angle_shift = trace.yaw[-1] - target[2]
    remaining = tuple(replace(piece, origin=(*piece.origin[:2], piece.origin[2] + angle_shift))
                      for piece in route[next_index:])
    return (*route[:index + 1], *bypass, *remaining)
