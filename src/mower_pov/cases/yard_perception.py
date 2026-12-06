"""Causal toy-camera occupancy and nearby animal sensing for the yard mission."""

from base64 import b64encode
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import cos, hypot, pi, sin
from typing import Literal

import numpy as np

from .contracts import RobotSpec
from .contracts_v2 import Pose, WORLD_HZ
from .geometry import interval_lower_bound
from .observation import ActorEstimate, Observation, ObservationHistory
from .toy_vision import ToyCameraFrame, ToyTrack, ToyTracker, estimate_toy, render_toy_camera

_CAMERA_INTERVAL = WORLD_HZ // 5
_ANIMAL_RANGE_M = 3.
_RANGE_STEP_M = .005
_ANIMAL_RADIUS_M = {"dog": .46, "hedgehog": .16}
_BEARINGS = np.arange(360) * (2 * pi / 360)
_RAYS = np.column_stack((np.cos(_BEARINGS), np.sin(_BEARINGS)))


@dataclass(frozen=True)
class ToyRouteAssessment:
    status: Literal["clear", "blocked", "unknown"]
    margin_m: float | None
    basis: Literal["visual_measurement", "retained_visual_occupancy", "unobserved"]
    last_seen_tick: int | None


def classify_toy_route(track: ToyTrack | None, poses: Sequence[Pose], robot: RobotSpec,
                       clearance_m: float) -> ToyRouteAssessment:
    """Bound the rectangle's sweep against observed occupancy along a pose polyline.

    Poses interpolate in XY and unwrapped yaw. Clearance concerns the truck
    footprint only. The yard geometry and other obstacles require their own checks.
    """
    if track is None:
        return ToyRouteAssessment("unknown", None, "unobserved", None)
    samples = np.asarray(poses, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 3 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("toy clearance needs finite XY and unwrapped-yaw route samples")

    size = robot.length_m, robot.width_m
    delta = np.diff(samples, axis=0)
    move = np.linalg.norm(delta[:, :2], axis=1) + hypot(*size) / 2 * abs(delta[:, 2])
    # Subdivide sparse legs before bounding every interval from its endpoints.
    if np.any(move > .025):
        counts = np.maximum(1, np.ceil(move / .025).astype(int))
        segments = np.repeat(np.arange(len(counts)), counts)
        fraction = (np.arange(len(segments)) - np.repeat(np.cumsum(counts) - counts, counts)) / counts[segments]
        samples = np.vstack((samples[segments] + delta[segments] * fraction[:, None], samples[-1]))

    xy, yaw = samples[:, :2], samples[:, 2]
    dx, dy = (np.array([track.x, track.y]) - xy).T
    c, s = np.cos(yaw), np.sin(yaw)
    edge = abs(np.column_stack((dx * c + dy * s, -dx * s + dy * c))) - np.array(size) / 2
    gaps = np.linalg.norm(np.maximum(edge, 0.), axis=1) + np.minimum(0., edge.max(axis=1))
    nearest = min(gaps.min(), interval_lower_bound(gaps, xy, yaw, size).min(initial=np.inf))
    margin = float(nearest - track.radius - track.uncertainty - clearance_m)
    basis = "visual_measurement" if track.age_ticks == 0 else "retained_visual_occupancy"
    return ToyRouteAssessment("clear" if margin >= 0. else "blocked", margin, basis, track.last_seen_tick)


@dataclass(frozen=True)
class _AnimalReturn:
    id: str
    kind: str
    directions: np.ndarray
    ranges_m: np.ndarray


def _wall_ranges(origin, rays, starts, edges):
    nearest = np.full(len(rays), _ANIMAL_RANGE_M)
    for start, edge in zip(starts - origin, edges):
        cx, cy = start
        ex, ey = edge
        dx, dy = rays.T
        denominator = dx * ey - dy * ex
        crosses = abs(denominator) > 1e-10
        divisor = np.where(crosses, denominator, 1.)
        distance = (cx * ey - cy * ex) / divisor
        fraction = (cx * dy - cy * dx) / divisor
        hit = crosses & (distance >= 0.) & (fraction >= 0.) & (fraction <= 1.)
        nearest = np.minimum(nearest, np.where(hit, distance, np.inf))
    return nearest


def _animal_ranges(pose, actors, starts, edges):
    """Render a short-range 360° semantic scan, with solids and nearer bodies masking returns."""
    if not any(actor.kind in _ANIMAL_RADIUS_M for actor in actors):
        return ()
    x, y, yaw = pose
    origin = np.array([x, y])
    c, s = cos(yaw), sin(yaw)
    rays = _RAYS @ np.array([[c, s], [-s, c]])
    ranges = _wall_ranges(origin, rays, starts, edges)
    labels = np.full(len(rays), -1)
    for i, actor in enumerate(actors):
        relative = np.asarray(actor.xy_m) - origin
        along = rays @ relative
        lateral_sq = relative @ relative - along**2
        radius_sq = actor.radius_m**2
        distance = along - np.sqrt(np.maximum(0., radius_sq - lateral_sq))
        near = (lateral_sq <= radius_sq) & (distance >= 0.) & (distance < ranges)
        ranges[near], labels[near] = distance[near], i

    returns = []
    for i, actor in enumerate(actors):
        hit = labels == i
        if actor.kind in _ANIMAL_RADIUS_M and np.count_nonzero(hit) >= 3:
            measured = np.round(ranges[hit] / _RANGE_STEP_M) * _RANGE_STEP_M
            returns.append(_AnimalReturn(actor.id, actor.kind, rays[hit], measured))
    return tuple(returns)


def _animal_centre(reading, origin):
    """Fit the apparent round footprint using the semantic class's nominal radius."""
    radius = _ANIMAL_RADIUS_M[reading.kind]
    points = reading.directions * reading.ranges_m[:, None]
    first = points[np.linalg.norm(points - points[0], axis=1).argmax()]
    last = points[np.linalg.norm(points - first, axis=1).argmax()]
    chord = last - first
    width = np.linalg.norm(chord)
    normal = chord[::-1] * [-1., 1.] / max(width, 1e-8)
    height = np.sqrt(max(0., radius**2 - width**2 / 4))
    midpoint = (first + last) / 2
    candidates = np.array([midpoint + height * normal, midpoint - height * normal])
    # A visible surface return is the near intersection of its ray. This
    # selects the physical centre when a planter exposes only one side.
    offsets = candidates[:, None] - points
    far_side = np.maximum(0., -(offsets * reading.directions).sum(axis=2))
    errors = np.linalg.norm(offsets, axis=2) - radius
    seed = candidates[np.mean(errors**2 + far_side**2, axis=1).argmin()]
    centre = seed.copy()
    for _ in range(3):
        delta = centre - points
        length = np.linalg.norm(delta, axis=1)
        correction, _, _, _ = np.linalg.lstsq(delta / np.maximum(length[:, None], 1e-8), radius - length, rcond=None)
        proposed = centre + correction
        if np.linalg.norm(proposed - seed) > .10:
            break
        centre = proposed
    return tuple(map(float, centre + origin)), radius + .028


class YardPerception:
    """Produce policy observations using only the current synthetic sensor returns.

    The toy is recognized by the calibrated forward RGB-D camera. The last
    confirmed occupancy stays in the map and policy stream through loss of view.
    A separate 3 m planar range scan supplies quantized dog and hedgehog returns
    when their silhouettes are exposed. The range layer supplies simulated class
    and track identities. It does not read actor programs or future positions.
    """

    def __init__(self, spec, regions):
        self.camera_forward_m = spec.camera_forward_m
        self.seed = spec.seed
        self.faults = spec.observation_faults
        self.solids = tuple(shape.polygon_xy_m for shape in regions.regions if shape.kind == "solid")
        polygons = tuple(np.asarray(solid) for solid in self.solids)
        self._starts = np.vstack(polygons) if polygons else np.empty((0, 2))
        self._edges = np.vstack([np.roll(p, -1, axis=0) - p for p in polygons]) if polygons else np.empty((0, 2))
        self._toy = ToyTracker()
        self._toy_id = "toy-truck"
        self._animal_samples = {}
        self.toy_track: ToyTrack | None = None
        self.toy_history = []
        self.toy_frames = []

    def __call__(self, world, history: ObservationHistory, time_s: float):
        active = tuple(fault for fault in self.faults if fault.start_s <= time_s < fault.end_s)
        toy = next((actor for actor in world.actors if actor.kind == "toy"), None)
        self._observe_toy(world.pose, toy, world.tick, time_s, active)
        animals, history, freshness = self._observe_animals(world, history, time_s, active)

        estimates = animals
        if self.toy_track is not None:
            track = self.toy_track
            estimates += (ActorEstimate(self._toy_id, "toy", (track.x, track.y), (0., 0.),
                                        track.radius + track.uncertainty, track.last_seen_tick / WORLD_HZ),)
        return (Observation(time_s, time_s, world.pose, (world.v_mps, world.omega_radps), estimates, freshness),
                history)

    def _observe_toy(self, pose, toy, tick, time_s, active):
        if tick % _CAMERA_INTERVAL != 0:
            return
        sensor_id = self._toy_id if toy is None else toy.id
        if any(fault.actor_id in (None, sensor_id) for fault in active):
            self.toy_track = self._toy.update(None, tick)
            return
        toy_xy = None if toy is None else toy.xy_m
        frame = render_toy_camera(pose, toy_xy, self.solids, camera_forward_m=self.camera_forward_m)
        detection = estimate_toy(frame, pose, camera_forward_m=self.camera_forward_m)
        self.toy_track = self._toy.update(detection, tick)
        if detection is not None:
            self._toy_id = sensor_id
            self._record_toy(pose, tick, time_s, frame, detection.pixels)

    def _record_toy(self, pose, tick: int, time_s: float, frame: ToyCameraFrame, pixels: int):
        track = self.toy_track
        depth = np.asarray(frame.depth, dtype="<f4").tobytes()
        measure = {"time_s": time_s, "tick": tick, "x_m": track.x, "y_m": track.y,
                   "radius_m": track.radius, "uncertainty_m": track.uncertainty,
                   "pixels": pixels, "pixels_sha256": sha256(frame.rgb + depth).hexdigest()}
        self.toy_history.append(measure)
        if len(self.toy_frames) >= 4:
            return
        if self.toy_frames:
            previous = self.toy_frames[-1]["robot_pose"]
            if hypot(pose[0] - previous[0], pose[1] - previous[1]) < .45 and abs(pose[2] - previous[2]) < .40:
                return
        self.toy_frames.append({**measure, "seed": self.seed, "robot_pose": pose, "width": frame.width,
                                "height": frame.height, "rgb8_base64": b64encode(frame.rgb).decode("ascii"),
                                "depth_f32le_base64": b64encode(depth).decode("ascii")})

    def _observe_animals(self, world, history, time_s, active):
        animal_ids = {actor.id for actor in world.actors if actor.kind in _ANIMAL_RADIUS_M}
        faults = tuple(fault for fault in active if fault.actor_id is None or fault.actor_id in animal_ids)
        old = {actor.id: actor for actor in history.last_good}
        if faults:
            stale = tuple(estimate for actor_id, estimate in old.items()
                          if any(fault.kind == "stale" and fault.actor_id in (None, actor_id) for fault in faults))
            freshness = "dropped" if any(fault.kind == "drop" for fault in faults) or not stale else "stale"
            return (() if freshness == "dropped" else stale), history, freshness

        estimates = []
        for reading in _animal_ranges(world.pose, world.actors, self._starts, self._edges):
            xy, radius = _animal_centre(reading, np.asarray(world.pose[:2]))
            samples = self._animal_samples.setdefault(reading.id, deque(maxlen=8))
            velocity = (0., 0.)
            if samples and .08 <= (dt := time_s - samples[0][0]) <= .38:
                vx, vy = ((now - previous) / dt for now, previous in zip(xy, samples[0][1]))
                if hypot(vx, vy) > .025:
                    velocity = (vx, vy)
            if samples and time_s - samples[-1][0] > .38:
                samples.clear()
            samples.append((time_s, xy))
            estimates.append(ActorEstimate(reading.id, reading.kind, xy, velocity, radius, time_s))
        estimates = tuple(estimates)
        return estimates, ObservationHistory(estimates), "fresh"
