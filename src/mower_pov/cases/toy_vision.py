"""Synthetic onboard RGB-D input and appearance-based occupancy for the toy truck."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import cos, hypot, radians, sin, tan
from pathlib import Path
from typing import Iterable

import numpy as np

from .contracts_v2 import Point, Pose, WORLD_HZ

_SIZE = (128, 72)
_HFOV = radians(100.)
_PITCH = radians(12.)
_CAMERA_HEIGHT_M = .22
_CAMERA_FORWARD_M = .18
_CLIP_START_M = .035
_CLIP_END_M = 6.
_PLANTER_HEIGHT_M = .292
_DEPTH_STEP_M = .005

TOY_FOOTPRINT_M = (.24, .23)
_TOY_RADIUS_M = hypot(*TOY_FOOTPRINT_M) / 2


@dataclass(frozen=True)
class ToyCameraFrame:
    """Row-major RGB8 and optical-axis depth (metres, infinity for no return)."""

    width: int
    height: int
    rgb: bytes
    depth: tuple[float, ...]

    def write_ppm(self, path: str | Path) -> None:
        header = f"P6\n{self.width} {self.height}\n255\n".encode("ascii")
        Path(path).write_bytes(header + self.rgb)


@dataclass(frozen=True)
class ToyObservation:
    x: float
    y: float
    radius: float
    uncertainty: float
    pixels: int


@dataclass(frozen=True)
class ToyTrack(ToyObservation):
    last_seen_tick: int
    age_ticks: int


def _focal_length(width: int) -> float:
    return width / (2 * tan(_HFOV / 2))


@lru_cache(maxsize=4)
def _camera_rays(width: int, height: int) -> np.ndarray:
    row, col = np.indices((height, width), dtype=float)
    focal = _focal_length(width)
    right = (col + .5 - width / 2) / focal
    down = (row + .5 - height / 2) / focal
    c, s = cos(_PITCH), sin(_PITCH)
    return np.column_stack(((c - s * down).ravel(), -right.ravel(), (-s - c * down).ravel()))


def _world_rays(pose: Pose, width: int, height: int, camera_forward_m: float):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    origin = np.array([x + camera_forward_m * c, y + camera_forward_m * s, _CAMERA_HEIGHT_M])
    rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    return origin, _camera_rays(width, height) @ rotation


def _paint(rgb, depth, hits, color):
    nearer = (hits >= _CLIP_START_M) & (hits < depth) & (hits <= _CLIP_END_M)
    depth[nearer] = hits[nearer]
    rgb[nearer] = color


def _planter_depth(origin, rays, polygon):
    """Depth to the upright sides of a filled planter at lawn grade."""
    nearest = np.full(len(rays), np.inf)
    rx, ry, rz = rays.T
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        dx, dy = (end - start)[:2]
        ox, oy = start[:2] - origin[:2]
        cross = rx * dy - ry * dx
        crosses = abs(cross) > 1e-10
        divisor = np.where(crosses, cross, 1.)
        distance = (ox * dy - oy * dx) / divisor
        along = (ox * ry - oy * rx) / divisor
        level = origin[2] + rz * distance
        wall = crosses & (distance >= _CLIP_START_M) & (0. <= along) & (along <= 1.)
        visible_height = (0. <= level) & (level <= _PLANTER_HEIGHT_M)
        nearest = np.minimum(nearest, np.where(wall & visible_height, distance, np.inf))
    return nearest


def _box_depth(origin, rays, low, high):
    parallel = abs(rays) < 1e-10
    divisor = np.where(parallel, 1., rays)
    first, last = (low - origin) / divisor, (high - origin) / divisor
    enter = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=1)
    leave = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=1)
    outside = (parallel & ((origin < low) | (origin > high))).any(axis=1)
    hit = np.where(enter >= _CLIP_START_M, enter, leave)
    return np.where((enter <= leave) & ~outside, hit, np.inf)


def _render_truck(rgb, depth, origin, rays, toy_world_xy):
    length, width = TOY_FOOTPRINT_M
    position = np.array([*toy_world_xy, 0.])
    half = np.array([length / 2, width / 2, 0.])
    envelope = _box_depth(origin, rays, position - half, position + half + (0., 0., .165))
    within = (envelope >= _CLIP_START_M) & (envelope <= _CLIP_END_M)
    if not np.any(within):
        return
    truck_rays = rays[within]
    rgb_samples, depth_samples = rgb[within], depth[within]
    # Boxes capture the resin body, raised cab, bed and four dark wheels of the prop.
    parts = [
        ((-.47, -.37, .052), (.47, .37, .107), (28, 86, 178)),
        ((-.43, -.33, .099), (-.06, .33, .165), (222, 163, 39)),
        ((-.045, -.34, .093), (.47, .34, .150), (38, 104, 200)),
    ]
    for ax in (-.32, .31):
        for ay in (-.39, .39):
            parts.append(((ax - .14, ay - .11, .005), (ax + .14, ay + .11, .068), (38, 40, 42)))
    scale = np.array([length, width, 1.])
    for low, high, color in parts:
        hits = _box_depth(origin, truck_rays, position + scale * low, position + scale * high)
        _paint(rgb_samples, depth_samples, hits, color)
    rgb[within], depth[within] = rgb_samples, depth_samples


def render_toy_camera(ego_pose: Pose, toy_world_xy: Point | None,
                      solids: Iterable = (), *, camera_forward_m: float = _CAMERA_FORWARD_M) -> ToyCameraFrame:
    """Render a low-resolution pinhole proxy of the onboard camera at a single pose.

    This world-side renderer accepts physical geometry. Each solid is a planar
    vertex sequence or a polygon with ``exterior.coords``. The estimator gets
    the resulting sensor samples through ``ToyCameraFrame``.
    """
    width, height = _SIZE
    origin, rays = _world_rays(ego_pose, width, height, camera_forward_m)
    rgb = np.tile(np.array([169, 182, 184], dtype=np.uint8), (len(rays), 1))
    depth = np.full(len(rays), np.inf)
    down = rays[:, 2] < -1e-10
    plane = np.divide(-origin[2], rays[:, 2], out=np.full(len(rays), np.inf), where=down)
    _paint(rgb, depth, plane, (74, 115, 51))
    for solid in solids:
        polygon = solid.exterior.coords if hasattr(solid, "exterior") else solid
        hits = _planter_depth(origin, rays, np.asarray(polygon, dtype=float))
        _paint(rgb, depth, hits, (133, 91, 63))
    if toy_world_xy is not None:
        _render_truck(rgb, depth, origin, rays, toy_world_xy)
    depth = np.round(depth / _DEPTH_STEP_M) * _DEPTH_STEP_M
    return ToyCameraFrame(width, height, rgb.tobytes(), tuple(depth.tolist()))


def estimate_toy(frame: ToyCameraFrame, ego_pose: Pose, *,
                 camera_forward_m: float = _CAMERA_FORWARD_M) -> ToyObservation | None:
    """Localize the paired blue body and yellow cab from RGB, depth and rig pose."""
    red, green, blue = np.frombuffer(frame.rgb, dtype=np.uint8).reshape(-1, 3).astype(np.int16).T
    blue_body = (blue > 100) & (blue - green > 40) & (blue - red > 70)
    yellow_cab = (red > 145) & (green > 95) & (green - blue > 65) & (red - green > 25)
    depth = np.asarray(frame.depth)
    pixels = np.flatnonzero((blue_body | yellow_cab) & (depth >= _CLIP_START_M) & (depth <= _CLIP_END_M))
    if len(pixels) < 5:
        return None

    origin, rays = _world_rays(ego_pose, frame.width, frame.height, camera_forward_m)
    points = origin + rays[pixels] * depth[pixels, None]
    low_object = (points[:, 2] >= .025) & (points[:, 2] <= .21)
    points, pixels = points[low_object, :2], pixels[low_object]
    if len(pixels) < 5 or np.count_nonzero(blue_body[pixels]) < 2 or not np.any(yellow_cab[pixels]):
        return None
    # Require a compact patch of both colors at compatible depths.
    if np.linalg.norm(np.ptp(points, axis=0)) > .36:
        return None

    surface_midpoint = (points.min(axis=0) + points.max(axis=0)) / 2
    lateral = surface_midpoint - origin[:2]
    distance = np.linalg.norm(lateral)
    if distance < _CLIP_START_M:
        return None
    along = lateral / distance
    measured_extent = (points - origin[:2]) @ along
    # Extrapolate the hidden half of a truck-sized footprint from its near face.
    distance = measured_extent.min() + max(.11, .5 * np.ptp(measured_extent))
    x, y = origin[:2] + distance * along
    uncertainty = .06 + distance / _focal_length(frame.width)
    rows, cols = np.divmod(pixels, frame.width)
    if (cols.min() == 0 or cols.max() == frame.width - 1
            or rows.min() == 0 or rows.max() == frame.height - 1):
        uncertainty += .06
    return ToyObservation(float(x), float(y), _TOY_RADIUS_M, float(uncertainty), len(pixels))


class ToyTracker:
    """Retain observed occupancy and track its age in simulation world ticks."""

    def __init__(self):
        self._seen: ToyTrack | None = None

    def update(self, observation: ToyObservation | None, tick: int) -> ToyTrack | None:
        before = self._seen
        if observation is None:
            if before is None:
                return None
            age = tick - before.last_seen_tick
            drift = min(.14, .03 * age / WORLD_HZ)
            return replace(before, age_ticks=age, uncertainty=before.uncertainty + drift)

        x, y, uncertainty = observation.x, observation.y, observation.uncertainty
        if before is not None and hypot(x - before.x, y - before.y) <= before.uncertainty + uncertainty:
            old_weight, new_weight = 1 / before.uncertainty**2, 1 / uncertainty**2
            total = old_weight + new_weight
            x = (old_weight * before.x + new_weight * x) / total
            y = (old_weight * before.y + new_weight * y) / total
            uncertainty = max(.058, total**-.5)
        self._seen = ToyTrack(x, y, observation.radius, uncertainty, observation.pixels, tick, 0)
        return self._seen
