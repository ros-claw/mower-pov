"""World-space paw contacts for absolute-time actor presentation."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import sha256
import json
from math import atan2, cos, hypot, pi, sin, sqrt

import numpy as np

from ..actors.behavior import ActorPose, SampledTrack
from ..actors.gait import DOG_WALK_LEGS, SOLE_TO_ANKLE_M, DogPose, LegPose, solve_knee, walk_leg_targets
from ..cases.regions import polygon_mask
from ..terrain import sample_height


@dataclass(frozen=True)
class SupportPatch:
    id: str
    polygon_xy_m: tuple
    plane: tuple[float, float, float]  # z = ax + by + c in world coordinates

    @cached_property
    def bounds(self):
        points = np.asarray(self.polygon_xy_m)
        return points.min(axis=0), points.max(axis=0)


@dataclass(frozen=True)
class SupportProvider:
    terrain: object
    patches: tuple[SupportPatch, ...] = ()

    def height_m(self, xy):
        xy = np.asarray(xy, dtype=float)
        points = xy.reshape(-1, 2)
        result = np.asarray(sample_height(self.terrain, points))
        for patch in self.patches:
            low, high = patch.bounds
            nearby = np.all((low <= points) & (points <= high), axis=1)
            if nearby.any():
                inside = np.flatnonzero(nearby)[polygon_mask(points[nearby], patch.polygon_xy_m)]
                a, b, c = patch.plane
                result[inside] = np.maximum(result[inside], points[inside] @ (a, b) + c)
        return result.reshape(xy.shape[:-1])

    def _seat(self, center, radius_m):
        """Keep the sole clear of raised hard edges even when its anchor is off the edge."""
        if not self.patches:
            return (*center, float(self.height_m(center)))

        theta = np.arange(24) * (2 * pi / 24)
        direction = np.column_stack((np.cos(theta), np.sin(theta)))
        footprint = radius_m * direction
        z = float(self.height_m(center))
        if float(self.height_m(center + footprint).max()) <= z + .005:
            return (*center, z)

        offsets = np.arange(.004, radius_m + .005, .004)
        candidates = center + (offsets[:, None, None] * direction).reshape(-1, 2)
        candidate_z = self.height_m(candidates)
        surrounding_z = self.height_m(candidates[:, None, :] + footprint).max(axis=1)
        clear = np.flatnonzero(surrounding_z <= candidate_z + .005)
        if len(clear):
            index = int(clear[0])
            return (*candidates[index], float(candidate_z[index]))
        raise ValueError(f"no sole support beside hard surface at {tuple(center)}")

    @classmethod
    def from_bundle(cls, bundle):
        regions = bundle.manifest["identity"].get("hero_regions", ())
        grade = float(bundle.terrain.height_m[0, 0])
        patches = tuple(SupportPatch(region["id"], tuple(map(tuple, region["polygon_xy_m"])),
                                     (0., 0., grade + (.0015 if region["kind"] == "paving" else .0003)))
                        for region in regions if region["kind"] in {"grass", "paving"})
        return cls(bundle.terrain, patches)


@dataclass(frozen=True)
class ActorAsset:
    kind: str
    scale: float = 1.
    groom_binding_digest: str | None = None


@dataclass(frozen=True)
class FootContact:
    foot_world: tuple[float, float, float]
    planted: bool
    stance_id: int | None
    pitch_rad: float = 0.
    yaw_rad: float | None = None


@dataclass(frozen=True)
class _Swing:
    start_s: float
    end_s: float
    origin: tuple[float, float, float]
    landing: tuple[float, float, float]
    lift_m: float
    origin_yaw: float | None = None
    landing_yaw: float | None = None

    def evaluate(self, time, support):
        u = (time - self.start_s) / (self.end_s - self.start_s)
        blend = _blend(u)
        x, y, z = tuple(a + (b - a) * blend for a, b in zip(self.origin, self.landing))
        curve = 16 * (u * (1. - u)) ** 2
        z = max(z, float(support.height_m((x, y)))) + self.lift_m * curve
        yaw = (None if self.origin_yaw is None
               else self.origin_yaw + _angle_delta(self.landing_yaw, self.origin_yaw) * blend)
        pitch = (.40 - .83 * u) * curve if yaw is not None else (.50 - 1.02 * u) * curve
        return FootContact((x, y, z), False, None, pitch, yaw)


@dataclass(frozen=True)
class _FootPlan:
    name: str
    at_rest: tuple[float, float, float]
    steps: tuple[_Swing, ...]
    rest_yaw: float | None = None

    @cached_property
    def liftoffs(self):
        return tuple(step.start_s for step in self.steps)

    def evaluate(self, time, support):
        index = bisect_right(self.liftoffs, time) - 1
        if index < 0:
            return FootContact(self.at_rest, True, 0, yaw_rad=self.rest_yaw)
        step = self.steps[index]
        if time >= step.end_s:
            return FootContact(step.landing, True, index + 1, yaw_rad=step.landing_yaw)
        return step.evaluate(time, support)


@dataclass(frozen=True)
class HedgehogFoot:
    foot_world: tuple[float, float, float]
    planted: bool
    local_center: tuple[float, float, float]


@dataclass(frozen=True)
class HedgehogPose:
    root: ActorPose
    body_z: float
    legs: dict[str, HedgehogFoot]
    head_pitch_rad: float
    head_yaw_rad: float
    breath: float


HEDGEHOG_FEET = {
    "front_right": (.069, -.046),
    "hind_left": (-.092, .047),
    "front_left": (.069, .046),
    "hind_right": (-.092, -.047),
}
HEDGEHOG_SOLE_M = .0105
_PHASE_BY_FOOT = {"front_left": .10, "hind_right": .37, "front_right": .60, "hind_left": .87}
_LATERAL_ORDER = ("hind_left", "front_left", "hind_right", "front_right")


def _blend(u):
    return u ** 3 * (10. + u * (-15. + 6. * u))


def _angle_delta(target, origin):
    return (target - origin + pi) % (2 * pi) - pi


def _axes(heading):
    x, y = cos(heading), sin(heading)
    return np.array((x, y)), np.array((-y, x))


def _rotate_local(point, center, forward, lateral):
    offset = np.asarray(point) - center
    return float(offset @ forward), float(offset @ lateral)


@dataclass(frozen=True)
class ActorMotionCache:
    identity: str
    groom_binding_digest: str | None
    time_s: np.ndarray
    asset: ActorAsset
    xy_m: np.ndarray
    heading_rad: np.ndarray
    distance_m: np.ndarray
    floor_m: np.ndarray
    moving: np.ndarray
    plans: tuple[_FootPlan, ...]
    stop_times_s: tuple[float, ...]
    support: SupportProvider
    attention_track: object | None = None
    gait_cycles: np.ndarray | None = None

    def contacts_at(self, time_s):
        return {plan.name: plan.evaluate(time_s, self.support) for plan in self.plans}

    def root_at(self, time_s):
        x, y = (float(np.interp(time_s, self.time_s, axis)) for axis in self.xy_m.T)
        h, distance, moving = (float(np.interp(time_s, self.time_s, signal))
                               for signal in (self.heading_rad, self.distance_m, self.moving))
        return ActorPose((x, y), h, distance, moving)

    def evaluate(self, time_s):
        root = self.root_at(time_s)
        x, y = root.xy
        h, moving = root.heading, root.moving
        feet = self.contacts_at(time_s)
        age = time_s - self.stop_times_s[bisect_right(self.stop_times_s, time_s) - 1]
        sniff = sin(pi * np.clip((age - .12) / 1.55, 0., 1.)) ** 2 * (1. - moving)
        observe = sin(pi * np.clip((age - .98) / 1.15, 0., 1.)) ** 2 * (1. - moving)
        look = .28 * observe
        if self.attention_track is not None:
            mower_x, mower_y = (float(np.interp(time_s, self.attention_track.time_s, axis))
                                for axis in self.attention_track.position_m[:, :2].T)
            dx, dy = mower_x - x, mower_y - y
            attention = np.clip((2.1 - hypot(dx, dy)) / 1.3, 0., 1.) * (1. - moving)
            bearing = (atan2(dy, dx) - h + pi) % (2 * pi) - pi
            look += attention * np.clip(bearing, -.33, .33)
        floor = float(np.interp(time_s, self.time_s, self.floor_m))
        if self.asset.kind == "dog":
            phase = float(np.interp(time_s, self.time_s, self.gait_cycles)) * (2 * pi)
            return _dog_pose(root, feet, floor, float(sniff), float(look), time_s, phase)
        pitch = .025 * moving + .29 * sniff
        normal_breath = .002 * (1. - moving) * sin(2.8 * time_s)
        return _hedgehog_pose(root, feet, self.asset.scale, floor,
                              float(pitch) * .55, float(look) * .52, normal_breath)


def _dog_pose(root, contacts, floor, sniff, look, time_s, phase):
    forward, lateral = _axes(root.heading)
    body_z = floor + .0024 * root.moving * (1. - cos(2 * phase)) - .008 * sniff
    pitch = .023 * root.moving + sniff * (.57 + .021 * sin(17. * time_s))
    neck = .021 * root.moving * sin(2 * phase - .35) + .29 * sniff
    proposed = []
    for leg in DOG_WALK_LEGS:
        foot = contacts[leg.name]
        x, y, z = foot.foot_world
        px, py = _rotate_local((x, y), root.xy, forward, lateral)
        q = foot.pitch_rad
        yaw = _angle_delta(foot.yaw_rad, root.heading)
        sole_offset = sin(q) * SOLE_TO_ANKLE_M
        ankle = np.array((px + cos(yaw) * sole_offset, py + sin(yaw) * sole_offset,
                          z + cos(q) * SOLE_TO_ANKLE_M))
        hip, hock = walk_leg_targets(leg, ankle, q)
        joint = ankle if hock is None else hock
        span = hypot(*(joint[:2] - hip[:2]))
        reach = leg.upper + leg.lower - .0015
        if span >= reach:
            raise ValueError(f"{leg.name} contact target exceeds horizontal joint reach ({span:.3f} m)")
        body_z = min(body_z, joint[2] - hip[2] + sqrt(reach ** 2 - span ** 2))
        proposed.append((leg, hip, hock, ankle, foot, yaw))
    legs = {}
    for leg, hip, hock, ankle, foot, yaw in proposed:
        ankle[2] -= body_z
        if hock is not None:
            hock[2] -= body_z
        knee = solve_knee(hip, ankle if hock is None else hock, leg)
        legs[leg.name] = LegPose(foot.foot_world, foot.planted, tuple(hip), tuple(knee), tuple(ankle),
                                paw_pitch_rad=foot.pitch_rad, hock=None if hock is None else tuple(hock),
                                paw_yaw_rad=yaw)
    tail = .11 * root.moving * sin(phase - .42) + .09 * look
    return DogPose(root, float(body_z), legs, head_yaw_rad=look, head_pitch_rad=pitch,
                   neck_pitch_rad=neck, tail_yaw_rad=tail,
                   ear_pitch_rad=.06 * root.moving * sin(2 * phase) + .10 * pitch, gait_phase_rad=phase)


def _hedgehog_pose(root, contacts, scale, floor, pitch, look, breath):
    forward, lateral = _axes(root.heading)
    bob = .003 * scale * root.moving * (1. - cos(root.distance * 112.))
    z = floor + bob
    feet = {}
    for name, foot in contacts.items():
        x, y, height = foot.foot_world
        px, py = _rotate_local((x, y), root.xy, forward, lateral)
        local = (px / scale, py / scale, (height - z) / scale + HEDGEHOG_SOLE_M)
        feet[name] = HedgehogFoot(foot.foot_world, foot.planted, local)
    return HedgehogPose(root, z, feet, pitch, look, breath)


def _edge_windows(active, times):
    """Motion intervals are separated by a pause long enough for a new footfall."""
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    intervals = []
    for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if intervals and times[first] - times[intervals[-1][1]] < .13:
            intervals[-1] = intervals[-1][0], int(stop)
        else:
            intervals.append((int(first), int(stop)))
    return tuple(intervals)


def _box_mean(times, values, half_span, lead=0.):
    """Integrate the piecewise-linear keys, including holds beyond either end."""
    duration = np.diff(times)
    sides = np.diff(values) / duration
    integral = np.r_[0., np.cumsum(.5 * (values[1:] + values[:-1]) * duration)]

    def area(unbounded):
        keys = np.clip(unbounded, times[0], times[-1])
        index = np.clip(np.searchsorted(times, keys, side="right") - 1, 0, len(sides) - 1)
        span = keys - times[index]
        tail = (unbounded - keys) * np.where(unbounded < times[0], values[0], values[-1])
        return integral[index] + span * (values[index] + .5 * span * sides[index]) + tail

    center = times + lead
    return (area(center + half_span) - area(center - half_span)) / (2 * half_span)


def _foot_plans(times, xy, headings, metric, windows, feet, support, stride, stance, lift, radius):
    def seat(t, offset):
        center = np.array([np.interp(t, times, row) for row in xy.T])
        forward, lateral = _axes(float(np.interp(t, times, headings)))
        point = center + offset[0] * forward + offset[1] * lateral
        return tuple(map(float, support._seat(point, radius)))

    result = []
    for name, offset in feet.items():
        phase = _PHASE_BY_FOOT[name]
        anchor = at_rest = seat(times[0], offset)
        steps = []
        for start, stop in windows:
            clock = metric[start:stop + 1] - metric[start]
            clock_time = times[start:stop + 1]
            total = float(clock[-1])
            first_liftoff = (stance - phase) % 1 * stride
            if first_liftoff > stance * stride:
                # Begin the part of a diagonal sequence that was already queued.
                first_liftoff = max(.025 * stride, first_liftoff - stance * stride)
            for begin in np.arange(first_liftoff, total - .095 * stride, stride):
                end = min(begin + (1. - stance) * stride, total)
                start_s, end_s = np.interp((begin, end), clock, clock_time)
                if end_s - start_s < .055:
                    continue
                contact_t = np.interp(min(end + .5 * stance * stride, total), clock, clock_time)
                landing = seat(contact_t, offset)
                steps.append(_Swing(float(start_s), float(end_s), anchor, landing,
                                    lift * min(1., (end - begin) / ((1. - stance) * stride))))
                anchor = landing
        result.append(_FootPlan(name, at_rest, tuple(steps)))
    return tuple(result)


def _dog_foot_plans(times, xy, headings, travel, support):
    # Lateral sequence, consistent with the dog walks in Catavitello et al.
    # Uneven motion changes the phase rate. A turn also advances the clock,
    # so planted paws can step around the torso instead of twisting with it.
    speed = travel / np.diff(times)
    turning = abs(np.diff(headings))
    stride = np.interp(speed, (0., .20, .50, .80), (.185, .235, .302, .337))
    windows = []
    for start, stop in _edge_windows((travel > 1e-9) | (turning > 1e-8), times):
        translated = np.flatnonzero(travel[start:stop] > 1e-9)
        if len(translated):
            last_motion = start + int(translated[-1]) + 1
            if turning[last_motion:stop].sum() < .055:
                stop = last_motion  # Finish the feet before the last small neck/body settling turn.
        walked = np.cumsum(travel[start:stop])
        part = _blend(np.clip((walked - .055) / .19, 0., 1.))
        # The first stride leaves a square stand, with no early forefoot reach
        # already stored in the previous stance. Use shorter steps to start.
        stride[start:stop] = .143 + part * (stride[start:stop] - .143)
        windows.append((start, stop))
    metric = np.r_[0., (travel / stride + 1.52 * turning).cumsum()]
    phases = np.zeros_like(times)
    for j, (start, stop) in enumerate(windows):
        phases[start:stop + 1] = metric[start:stop + 1] - metric[start]
        next_start = windows[j + 1][0] if j + 1 < len(windows) else len(times)
        phases[stop + 1:next_start] = phases[stop]

    def seat(t, spec):
        center = np.array([np.interp(t, times, row) for row in xy.T])
        heading = float(np.interp(t, times, headings))
        forward, lateral = _axes(heading)
        point = center + spec.x * forward + spec.y * lateral
        return tuple(map(float, support._seat(point, .068))), heading

    flight = .286
    result = []
    for spec in DOG_WALK_LEGS:
        anchor, angle = seat(times[0], spec)
        at_rest, rest_yaw = anchor, angle
        steps = []
        for start, stop in windows:
            clock = metric[start:stop + 1] - metric[start]
            clock_time = times[start:stop + 1]
            total = float(clock[-1])
            heading_ahead = np.interp(times[start] + .42, clock_time, headings[start:stop + 1])
            order = _LATERAL_ORDER if heading_ahead >= headings[start] else _LATERAL_ORDER[2:] + _LATERAL_ORDER[:2]
            first = .018 + order.index(spec.name) / 4.
            pivots = np.arange(first, total - .044, 1.)
            for index, begin in enumerate(pivots):
                end = min(begin + flight, total)
                start_s, end_s = np.interp((begin, end), clock, clock_time)
                if end_s - start_s < .062:
                    continue
                if end_s - start_s > .32:
                    if end < total - .04:
                        start_s = end_s - .32
                    else:
                        end_s = start_s + .32
                destination = end + (1. - flight) / 2.
                if index == len(pivots) - 1:
                    destination = min(end + .49, max(destination, total - .075))
                contact_t = np.interp(min(destination, total), clock, clock_time)
                landing, yaw = seat(contact_t, spec)
                step = hypot(landing[0] - anchor[0], landing[1] - anchor[1])
                lift = .019 + .045 * min(.29, step)
                steps.append(_Swing(float(start_s), float(end_s), anchor, landing,
                                    lift * min(1., (end - begin) / flight), angle, yaw))
                anchor, angle = landing, yaw
        result.append(_FootPlan(spec.name, at_rest, tuple(steps), rest_yaw))
    phases.setflags(write=False)
    return tuple(result), tuple(windows), phases


def bake_actor_motion(actor: ActorAsset, root_track, support: SupportProvider, seed: int,
                      *, attention_track=None) -> ActorMotionCache:
    """Build fixed contacts from sealed actor poses. This cache is renderer-only."""
    if actor.kind not in {"dog", "hedgehog"} or not actor.scale > 0.:
        raise ValueError("actor contact requires a dog or hedgehog with positive scale")
    if actor.kind == "dog" and actor.scale != 1.:
        raise ValueError("dog contact uses the rig's native lengths and sole offsets")
    if isinstance(root_track, SampledTrack):
        times = np.array(root_track.times, dtype=float, copy=True)
        samples = np.array(root_track.samples, dtype=float, copy=True)
    else:
        times = np.arange(0., max(1., root_track.end_s + 2.), 1 / 120)
        samples = np.array([(*p.xy, p.heading, p.distance, p.moving)
                            for p in map(root_track.evaluate, times)])
    if (len(times) < 2 or samples.shape != (len(times), 5) or not np.isfinite(samples).all()
            or not np.isfinite(times).all() or not (np.diff(times) > 0.).all()):
        raise ValueError("actor root track must contain finite, ordered pose samples")

    xy, source_yaw, distance = samples[:, :2], np.unwrap(samples[:, 2]), samples[:, 3]
    offsets = np.linspace(-.23, .23, 13)
    if actor.kind == "dog":
        # Render-only preparation for the recorded direction change. The
        # position, world clock and actor that enters the policy stay sealed.
        yaw = _box_mean(times, _box_mean(times, source_yaw, .43), .43, lead=.30)
    else:
        weights = (1. - (offsets / .23) ** 2) ** 2
        yaw = np.average([np.interp(times + dt, times, source_yaw) for dt in offsets],
                         axis=0, weights=weights)
    local_offsets = np.linspace(-.095, .095, 5) if actor.kind == "dog" else offsets[4:9]
    moving = np.average([np.interp(times + dt, times, samples[:, 4]) for dt in local_offsets], axis=0)
    moving = np.clip(moving, 0., 1.)
    raw_floor = support.height_m(xy)
    floor_offsets = np.linspace(-.114, .114, 7) if actor.kind == "dog" else offsets[3:10]
    floor = np.average([np.interp(times + dt, times, raw_floor) for dt in floor_offsets], axis=0)
    travel = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    phases = None
    if actor.kind == "dog":
        plans, windows, phases = _dog_foot_plans(times, xy, yaw, travel, support)
    else:
        size = actor.scale
        turning = np.abs(np.diff(yaw))
        metric = np.r_[0., (travel + .053 * size * turning).cumsum()]
        windows = _edge_windows(np.diff(metric) > 1e-10, times)
        feet = {name: (x * size, y * size) for name, (x, y) in HEDGEHOG_FEET.items()}
        plans = _foot_plans(times, xy, yaw, metric, windows, feet, support, .102 * size, .71, .017 * size,
                            .030 * size)
    stops = (-float("inf"), *(float(times[stop]) for _, stop in windows))
    version = "u09-dog-lateral-walk-v2" if actor.kind == "dog" else "u09-world-contact-v1"
    digest = sha256(json.dumps([version, asdict(actor), seed,
                                [asdict(p) for p in support.patches]],
                               sort_keys=True, allow_nan=False).encode())
    for array in (times, samples, support.terrain.height_m, support.terrain.origin_xy_m,
                  np.array([support.terrain.cell_size_m])):
        digest.update(np.ascontiguousarray(array).tobytes())
    if attention_track is not None:
        digest.update(np.ascontiguousarray(attention_track.time_s).tobytes())
        digest.update(np.ascontiguousarray(attention_track.position_m[:, :2]).tobytes())
    for array in (times, xy, yaw, distance, floor, moving):
        array.setflags(write=False)
    return ActorMotionCache(digest.hexdigest(), actor.groom_binding_digest, times, actor, xy, yaw,
                            distance, floor, moving, plans, stops, support, attention_track, phases)


@dataclass(frozen=True)
class StanceAudit:
    paw: str
    stance_id: int
    start_s: float
    end_s: float
    samples: int
    drift_p95_m: float
    drift_max_m: float
    height_error_p95_m: float


@dataclass(frozen=True)
class ActorMotionAudit:
    stances: tuple[StanceAudit, ...]
    observed: bool
    drift_p95_m: float
    drift_max_m: float
    height_error_p95_m: float
    target_error_max_m: float
    passed: bool


def audit_actor_motion(cache: ActorMotionCache, support: SupportProvider, *, observed=None,
                       time_s=None) -> ActorMotionAudit:
    """Measure each stance against physical support and the evaluated paw transform."""
    if observed is not None:
        times = sorted(observed)
    elif time_s is None:
        times = cache.time_s
    else:
        times = time_s
    stances = defaultdict(list)
    convergence = []
    for time in times:
        for name, contact in cache.contacts_at(time).items():
            if not contact.planted:
                continue
            point = contact.foot_world if observed is None else observed[time][name]
            xyz = np.asarray(point, dtype=float)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ValueError(f"invalid measured paw {name} at {time} s")
            stances[(name, contact.stance_id)].append((time, *xyz))
            convergence.append(float(np.linalg.norm(xyz - contact.foot_world)))
    records, drift_values, height_values = [], [], []
    for (name, stance_id), rows in stances.items():
        values = np.asarray(rows)
        time, xy, z = values[:, 0], values[:, 1:3], values[:, 3]
        drift = np.linalg.norm(xy - xy[0], axis=1)
        height = abs(z - support.height_m(xy))
        records.append(StanceAudit(name, stance_id, float(time[0]), float(time[-1]), len(time),
                                   float(np.percentile(drift, 95)), float(drift.max()),
                                   float(np.percentile(height, 95))))
        drift_values.extend(drift)
        height_values.extend(height)
    if not records:
        raise ValueError("actor contact audit requires planted paw samples")
    error = max(convergence)
    passed = (all(r.drift_p95_m <= .005 and r.drift_max_m <= .010
                  and r.height_error_p95_m <= .003 for r in records) and error <= .010)
    return ActorMotionAudit(tuple(records), observed is not None, float(np.percentile(drift_values, 95)),
                            float(max(drift_values)), float(np.percentile(height_values, 95)), error, passed)


def _review_track(times, xy, headings, origin_xy_m, yaw_rad, start_s, normal_speed_mps):
    forward, lateral = _axes(yaw_rad)
    xy = xy @ np.column_stack((forward, lateral)).T + origin_xy_m
    travel = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=1)
    speed = travel / (times[1] - times[0])
    samples = np.column_stack((xy, headings + yaw_rad, np.cumsum(travel),
                               np.clip(speed / normal_speed_mps, 0., 1.)))
    return SampledTrack(times + start_s, samples)


def review_dog_track(origin_xy_m=(0., 0.), yaw_rad=0., start_s=0.):
    """Ten seconds of walk, stop, stand, and a gentle curved departure."""
    times = np.arange(1201) / 120
    approach = _blend(np.clip(times / 3.4, 0., 1.))
    departure = _blend(np.clip((times - 5.2) / 4.4, 0., 1.))
    xy = np.column_stack((1.14 * approach + .91 * departure, .47 * departure ** 2))
    yaw = np.arctan2(.94 * departure, .91)
    return _review_track(times, xy, yaw, origin_xy_m, yaw_rad, start_s, .53)


def review_hedgehog_track(origin_xy_m=(0., 0.), yaw_rad=0., start_s=0.):
    """A stationary inspection and slow departure for the separate rig review."""
    times = np.arange(721) / 120
    advance = _blend(np.clip((times - 1.9) / 3.7, 0., 1.))
    xy = np.column_stack((.51 * advance, .079 * advance ** 2))
    yaw = np.arctan2(.158 * advance, .51)
    return _review_track(times, xy, yaw, origin_xy_m, yaw_rad, start_s, .22)
