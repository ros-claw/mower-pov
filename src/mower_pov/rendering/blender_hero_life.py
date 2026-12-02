"""Hero actors replay the same sealed tracks that produced the numeric evidence."""

from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import numpy as np

from ..actors.behavior import story_track
from ..actors.gait import evaluate_dog
from ..terrain import sample_height
from .blender_course import _garden_ball
from .blender_dog import make_dog
from .blender_life import _hedgehog


def _apply_dog(actor, terrain, track, time):
    actor.apply(evaluate_dog(time, terrain, track))


def _apply_hedgehog(actor, terrain, track, time):
    body, head, feet = actor
    pose = track.evaluate(time)
    body.location = (*pose.xy, float(sample_height(terrain, pose.xy)))
    body.rotation_euler.z = pose.heading
    head.rotation_euler = (.025 * np.sin(4.3 * time), .11 * np.sin(7.2 * time) + .08,
                           .08 * np.sin(3.7 * time))
    for i, (foot, rest_x) in enumerate(zip(feet, (.065, -.094, .065, -.094))):
        phase = pose.distance * 49. + np.pi * (i // 2)
        foot.location.x = rest_x + pose.moving * .023 * np.cos(phase)
        foot.location.z = .016 + pose.moving * .011 * max(0., np.sin(phase))


@dataclass
class RollingBall:
    ball: object
    terrain: object
    track: object
    radius: float
    rotations: tuple

    def apply(self, time):
        pose = self.track.evaluate(time)
        self.ball.location = (*pose.xy, float(sample_height(self.terrain, pose.xy)) + self.radius)
        times = self.track.times
        next_ = int(np.clip(np.searchsorted(times, time, side="right"), 1, len(times) - 1))
        previous = next_ - 1
        blend = float(np.clip((time - times[previous]) / (times[next_] - times[previous]), 0., 1.))
        self.ball.rotation_quaternion = self.rotations[previous].slerp(self.rotations[next_], blend)


def _rolling_ball(bpy, terrain, track, radius_m):
    from mathutils import Quaternion

    start = track.evaluate(0.)
    ball = _garden_ball(bpy, terrain, SimpleNamespace(points=[start.xy], radius_m=radius_m))
    radius = radius_m - .004
    ball.rotation_mode = "QUATERNION"
    rotations = [Quaternion((0., 0., 1.), .23)]
    for dx, dy in np.diff(track.samples[:, :2], axis=0):
        span = float(np.hypot(dx, dy))
        if span > 1e-10:
            rotation = Quaternion((-dy, dx, 0.), span / radius)
            rotations.append(rotation @ rotations[-1])
        else:
            rotations.append(rotations[-1])
    return RollingBall(ball, terrain, track, radius, tuple(rotations))


@dataclass
class HeroLife:
    replays: tuple

    def apply(self, time):
        for replay in self.replays:
            replay(time)


def make_hero_life(bpy, bundle, actors):
    terrain = bundle.terrain
    seed = bundle.resolved_config.seed
    irregular = any(region["id"] == "enclosed-lawn" and len(region["polygon_xy_m"]) > 4
                    for region in bundle.manifest["identity"].get("hero_regions", ()))
    replays = []
    for actor in actors:
        track = story_track(bundle, actor["id"])
        if actor["kind"] == "dog":
            replays.append(partial(_apply_dog, make_dog(bpy, seed), terrain, track))
        elif actor["kind"] == "hedgehog":
            hedgehog = _hedgehog(bpy, seed)
            if irregular:
                # The native mesh's horizontal radius includes quills and the moving snout.
                hedgehog[0].scale = (actor["radius_m"] / .225,) * 3
            replays.append(partial(_apply_hedgehog, hedgehog, terrain, track))
        elif actor["kind"] == "ball":
            replays.append(_rolling_ball(bpy, terrain, track, actor["radius_m"]).apply)
    return HeroLife(tuple(replays))
