"""Rest-to-rest kinematic primitives for version 2 static runs."""

from dataclasses import dataclass, replace
from math import atan2, ceil, cos, hypot, pi, sin, sqrt
from typing import Literal

import numpy as np

from ..controller import CUTTING_ROTOR_FRACTION, SPIN_DOWN_S, SPIN_UP_S
from .contracts_v2 import BASE_ROBOT, WORLD_HZ


@dataclass(frozen=True)
class Segment:
    kind: Literal["line", "arc", "pivot", "reverse", "hold"]
    amount: float  # Metres for translations, signed radians for turns, seconds for a hold.
    speed_limit: float  # m/s for lines, rad/s for turns.
    blade_command: bool
    label: str
    radius_m: float = 0.


@dataclass(frozen=True)
class SegmentRecord:
    kind: str
    label: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class MotionTrace:
    time_s: np.ndarray
    xy: np.ndarray
    yaw: np.ndarray
    v_mps: np.ndarray
    omega_radps: np.ndarray
    blade_command: np.ndarray
    rotor_fraction: np.ndarray
    segments: tuple[SegmentRecord, ...]

    @property
    def position_m(self):
        return self.xy

    @property
    def blade_enabled(self):
        return self.cut_enabled

    @property
    def cut_enabled(self):
        return self.rotor_fraction >= CUTTING_ROTOR_FRACTION


def _ramp(distance, speed, acceleration):
    peak = min(speed, sqrt(distance * acceleration))
    duration = distance / peak + peak / acceleration
    ticks = ceil(duration * WORLD_HZ) + 1
    t = np.arange(ticks + 1) / WORLD_HZ
    rates = np.minimum(np.minimum(t, t[-1] - t) * acceleration, speed)
    integral = np.r_[0., np.cumsum((rates[:-1] + rates[1:]) / (2 * WORLD_HZ))]
    scale = distance / integral[-1]
    return integral * scale, rates * scale


def _segment_motion(pose, s, robot):
    x, y, heading = pose
    if s.kind in {"line", "reverse"}:
        if s.amount <= 0:
            raise ValueError("a translation needs positive length")
        direction = -1 if s.kind == "reverse" else 1
        limit = min(s.speed_limit, robot.max_speed_mps, .12 if direction < 0 else .30)
        path, rate = _ramp(s.amount, limit, robot.max_accel_mps2)
        xy = np.array([x, y]) + direction * path[:, None] * [np.cos(heading), np.sin(heading)]
        return xy, np.full(len(path), heading), direction * rate, np.zeros(len(path))
    if s.kind not in {"pivot", "arc"} or not s.amount or (s.kind == "arc" and s.radius_m <= 0):
        raise ValueError("invalid turn primitive")
    radius = s.radius_m if s.kind == "arc" else 0.
    limit = min(s.speed_limit, robot.max_omega_radps)
    accel = robot.max_alpha_radps2
    if radius:
        limit = min(limit, robot.max_speed_mps / radius)
        accel = min(accel, robot.max_accel_mps2 / radius)
    turn, rate = _ramp(abs(s.amount), limit, accel)
    sign = np.sign(s.amount)
    yaw = heading + sign * turn
    xy = np.array([x, y]) + sign * radius * np.column_stack(
        (np.sin(yaw) - np.sin(heading), np.cos(heading) - np.cos(yaw)))
    return xy, yaw, radius * rate, sign * rate


def primitive_trace(initial_pose, segments, robot=BASE_ROBOT) -> MotionTrace:
    position = [np.asarray(initial_pose[:2], float)[None, :]]
    yaw = [np.array([initial_pose[2]], float)]
    v = [np.zeros(1)]
    omega = [np.zeros(1)]
    commands = []
    history = []
    elapsed = 0
    active = False

    def hold(ticks, label):
        nonlocal elapsed
        position.append(np.repeat(position[-1][-1:], ticks, axis=0))
        yaw.append(np.repeat(yaw[-1][-1], ticks))
        v.append(np.zeros(ticks))
        omega.append(np.zeros(ticks))
        commands.extend([active] * ticks)
        history.append(SegmentRecord("hold", label, elapsed / WORLD_HZ, (elapsed + ticks) / WORLD_HZ))
        elapsed += ticks

    for s in segments:
        if not np.isfinite(s.amount) or not np.isfinite(s.speed_limit) or s.speed_limit <= 0:
            raise ValueError("primitive distance and speed must be finite; speed must be positive")
        if s.kind == "hold" and (s.amount <= 0 or s.blade_command):
            raise ValueError("a stationary hold needs positive time and a disabled blade")
        if s.kind == "reverse" and s.blade_command:
            raise ValueError("reverse requires a disabled blade command")
        if s.blade_command != active:
            active = s.blade_command
            hold(ceil((SPIN_UP_S if active else SPIN_DOWN_S) * WORLD_HZ),
                 "spin-up" if active else "spin-down")
        if s.kind == "hold":
            hold(ceil(s.amount * WORLD_HZ), s.label)
            continue
        xy, angle, speed, rotation = _segment_motion((*position[-1][-1], yaw[-1][-1]), s, robot)
        ticks = len(xy) - 1
        position.append(xy[1:])
        yaw.append(angle[1:])
        v.append(speed[1:])
        omega.append(rotation[1:])
        commands.extend([active] * ticks)
        history.append(SegmentRecord(s.kind, s.label, elapsed / WORLD_HZ, (elapsed + ticks) / WORLD_HZ))
        elapsed += ticks

    if active:
        active = False
        hold(ceil(SPIN_DOWN_S * WORLD_HZ), "final-spin-down")
    # End on a frame boundary and keep the terminal pose still for one frame.
    hold(8 + (-elapsed % 8), "settled")
    command = np.array([*commands, False], bool)
    rotor = np.zeros(len(command))
    for i, enabled in enumerate(command[:-1]):
        rotor[i + 1] = np.clip(rotor[i] + (1 / SPIN_UP_S if enabled else -1 / SPIN_DOWN_S) / WORLD_HZ, 0, 1)
    return MotionTrace(np.arange(len(command)) / WORLD_HZ, np.concatenate(position),
                       np.concatenate(yaw), np.concatenate(v), np.concatenate(omega),
                       command, rotor, tuple(history))


class RouteBuilder:
    def __init__(self, pose):
        self.x, self.y, self.yaw = pose
        self.segments = []

    def pivot(self, yaw, label, blade=False):
        delta = (yaw - self.yaw + pi) % (2 * pi) - pi
        if abs(delta + pi) < 1e-9 and yaw > self.yaw:
            delta = pi
        if abs(delta) > 1e-9:
            self.segments.append(Segment("pivot", delta, .8, blade, label))
            self.yaw += delta

    def go(self, x, y, speed, blade, label):
        dx, dy = x - self.x, y - self.y
        span = hypot(dx, dy)
        if span > 1e-9:
            self.pivot(atan2(dy, dx), label + "-align")
            self.segments.append(Segment("line", span, speed, blade, label))
            self.x, self.y = x, y

    def reverse(self, distance, label):
        self.segments.append(Segment("reverse", distance, .12, False, label))
        self.x -= distance * cos(self.yaw)
        self.y -= distance * sin(self.yaw)

    def hold(self, seconds, label):
        self.segments.append(Segment("hold", seconds, 1., False, label))

    def arc(self, radius, delta, label):
        self.segments.append(Segment("arc", delta, .63, True, label, radius))
        direction = 1 if delta > 0 else -1
        end = self.yaw + delta
        self.x += direction * radius * (sin(end) - sin(self.yaw))
        self.y += direction * radius * (cos(self.yaw) - cos(end))
        self.yaw = end



def map_motion(motion, transform):
    x, y, yaw = transform
    c, s = cos(yaw), sin(yaw)
    return replace(motion, xy=motion.xy @ np.array([[c, s], [-s, c]]) + (x,y), yaw=motion.yaw + yaw)
