"""Follow a fixed geometric task route using the distance and angle actually travelled."""

from dataclasses import dataclass, replace
from math import cos, floor, hypot, sin, sqrt
from typing import Literal

import numpy as np

from ..cases.contracts import RobotSpec
from ..cases.contracts_v2 import Pose, WORLD_HZ
from ..cases.hero_motion import MotionTrace

_DT = 1 / WORLD_HZ


@dataclass(frozen=True)
class TaskProgress:
    segment_index: int = 0
    travel: float = 0.   # Metres on translations, radians on turns.
    hold_ticks: int = 0
    nominal_v_mps: float = 0.
    nominal_omega_radps: float = 0.
    blade_command: bool = False
    complete: bool = False
    mode: Literal["MOW", "BYPASS", "TURN", "DEFERRED", "DETOUR", "COMPLETE"] = "BYPASS"


@dataclass(frozen=True)
class RoutePiece:
    kind: str
    label: str
    origin: Pose
    distance: float
    ticks: int
    v_scale: float
    omega_scale: float
    max_rate: float
    acceleration: float
    blade_command: bool
    mode: Literal["MOW", "BYPASS", "TURN", "DETOUR"]

    def pose_at(self, travel: float) -> Pose:
        x, y, yaw = self.origin
        if self.omega_scale:
            end = yaw + self.omega_scale * travel
            turn_radius = self.v_scale / self.omega_scale
            return (x + turn_radius * (sin(end) - sin(yaw)),
                    y + turn_radius * (cos(yaw) - cos(end)), end)
        return x + self.v_scale * travel * cos(yaw), y + self.v_scale * travel * sin(yaw), yaw


def prepare_route(nominal: MotionTrace, robot: RobotSpec) -> tuple[RoutePiece, ...]:
    if (not nominal.segments or len(nominal.time_s) < 2
            or not np.array_equal(nominal.time_s, np.arange(len(nominal.time_s)) / WORLD_HZ)):
        raise ValueError("causal replay requires a nominal primitive trace at 240 Hz")
    pieces = []
    previous_end = 0
    for segment in nominal.segments:
        start = round(segment.start_s * WORLD_HZ)
        end = round(segment.end_s * WORLD_HZ)
        if start != previous_end or not start < end < len(nominal.time_s):
            raise ValueError("nominal primitive segments do not partition the route")
        previous_end = end
        origin = tuple(map(float, (*nominal.xy[start], nominal.yaw[start])))
        blade = bool(nominal.blade_command[start])
        command = nominal.blade_command[start:end]
        if not (command == blade).all():
            raise ValueError("blade command changes inside a nominal primitive")
        if segment.kind == "hold":
            distance, v_scale, omega_scale, max_rate, acceleration = 0., 0., 0., 0., 0.
        elif segment.kind in {"arc", "pivot"}:
            turn = float(nominal.yaw[end] - nominal.yaw[start])
            angular = nominal.omega_radps[start:end + 1]
            peak = start + int(np.argmax(abs(angular)))
            distance, omega_scale = abs(turn), 1. if turn > 0. else -1.
            max_rate = float(abs(nominal.omega_radps[peak]))
            v_scale = float(nominal.v_mps[peak]) / max_rate
            acceleration = robot.max_alpha_radps2
            if v_scale:
                acceleration = min(acceleration, robot.max_accel_mps2 / abs(v_scale))
        elif segment.kind in {"line", "reverse"}:
            distance = hypot(*(nominal.xy[end] - nominal.xy[start]))
            v_scale, omega_scale = (-1. if segment.kind == "reverse" else 1.), 0.
            max_rate = float(np.max(abs(nominal.v_mps[start:end + 1])))
            acceleration = robot.max_accel_mps2
        else:
            raise ValueError(f"unknown nominal segment kind {segment.kind}")
        mode = "TURN" if omega_scale else ("MOW" if blade else "BYPASS")
        pieces.append(RoutePiece(segment.kind, segment.label, origin, distance, end - start,
                                 v_scale, omega_scale, max_rate, acceleration, blade, mode))
    if previous_end != len(nominal.time_s) - 1:
        raise ValueError("nominal primitive segments leave a gap at the end of the route")
    return tuple(pieces)


def task_progress(route, index=0, travel=0., hold_ticks=0) -> TaskProgress:
    if index == len(route):
        return TaskProgress(segment_index=index, complete=True, mode="COMPLETE")
    piece = route[index]
    return TaskProgress(index, travel, hold_ticks, piece.max_rate * piece.v_scale,
                        piece.max_rate * piece.omega_scale, piece.blade_command, False, piece.mode)


def _speed_to_stop(remaining, current_rate, limit_per_tick):
    """Maximum next rate for which tick-wise trapezoidal braking fits the route."""
    remaining = max(0., remaining - current_rate * _DT / 2)
    interval = limit_per_tick * _DT
    count = floor((sqrt(1 + 8 * remaining / interval) - 1) / 2)
    used = interval * count * (count + 1) / 2
    return count * limit_per_tick + (remaining - used) / (_DT * (count + 1))


def advance_task(route, progress, pose, v_mps, omega_radps, action):
    """Rate-limit the action and consume only motion executed in its current primitive."""
    if progress.complete:
        return progress, pose, 0., 0.
    piece = route[progress.segment_index]
    if piece.kind == "hold":
        held = progress.hold_ticks + int(action.advance_task)
        if held == piece.ticks:
            return task_progress(route, progress.segment_index + 1), pose, 0., 0.
        return replace(progress, hold_ticks=held), pose, 0., 0.

    if piece.omega_scale:
        rate = abs(omega_radps)
        target = max(0., action.omega_target_radps / piece.omega_scale)
    else:
        rate = abs(v_mps)
        target = max(0., action.v_target_mps / piece.v_scale)
    remaining = max(0., piece.distance - progress.travel)
    limit = piece.acceleration * _DT
    target = min(target, _speed_to_stop(remaining, rate, limit))
    next_rate = max(0., rate + max(-limit, min(limit, target - rate)))
    # Preserve exact stopped states when arithmetic leaves sub-femtometre residuals.
    if next_rate <= 1e-13:
        next_rate = 0.
    travel = min(progress.travel + (rate + next_rate) * _DT / 2, piece.distance)
    end = next_rate == 0. and piece.distance - travel < 1e-11
    if end:
        return task_progress(route, progress.segment_index + 1), piece.pose_at(piece.distance), 0., 0.
    return (replace(progress, travel=travel), piece.pose_at(travel),
            next_rate * piece.v_scale, next_rate * piece.omega_scale)
