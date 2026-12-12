"""Hero actors replay the same sealed tracks that produced the numeric evidence."""

from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace

import numpy as np

from ..actors.behavior import story_track
from ..actors.gait import evaluate_dog
from ..final_closeout.actor_contact import ActorAsset, SupportProvider, bake_actor_motion
from ..terrain import sample_height
from .blender_course import _garden_ball
from .blender_dog import make_dog
from .blender_enclosed import make_toy_truck
from .blender_life import _hedgehog
from .blender_scene import material
from ..cases.toy_vision import TOY_FOOTPRINT_M


def build_dog_replay(bpy, support, track, seed, *, groom=True, clay=False, attention_track=None):
    dog = make_dog(bpy, seed, groom=groom, clay=clay)
    binding = getattr(dog, "groom_binding_digest", None)
    motion = bake_actor_motion(ActorAsset("dog", groom_binding_digest=binding),
                               track, support, seed, attention_track=attention_track)
    return dog, motion


def build_hedgehog_replay(bpy, support, track, seed, *, scale=1., attention_track=None):
    hedgehog = _hedgehog(bpy, seed, fitted=True)
    hedgehog.body.scale = (scale,) * 3
    motion = bake_actor_motion(ActorAsset("hedgehog", scale),
                               track, support, seed, attention_track=attention_track)
    return hedgehog, motion


def apply_grounded_actor(actor, motion, time):
    actor.apply(motion.evaluate(time))


def _apply_dog(actor, terrain, track, time):
    actor.apply(evaluate_dog(time, terrain, track))


def _apply_hedgehog(actor, terrain, track, time, mower=None):
    body, head, feet = actor
    pose = track.evaluate(time)
    body.location = (*pose.xy, float(sample_height(terrain, pose.xy)))
    body.rotation_euler.z = pose.heading
    head.rotation_euler = (.025 * np.sin(4.3 * time), .11 * np.sin(7.2 * time) + .08,
                           .08 * np.sin(3.7 * time))
    if mower is not None:
        xy = np.array([np.interp(time, mower.time_s, axis) for axis in mower.position_m[:, :2].T])
        offset = xy-pose.xy
        alert = float(np.clip((1.65-np.linalg.norm(offset))/.65,0.,1.) * (1.-pose.moving))
        bearing = (np.arctan2(offset[1],offset[0])-pose.heading+np.pi)%(2*np.pi)-np.pi
        head.rotation_euler.z += alert * float(np.clip(bearing,-.56,.56))
        head.rotation_euler.y += alert * (.16 + .07*np.sin(13.5*time))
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
    motions: dict = field(default_factory=dict)

    def apply(self, time):
        for replay in self.replays:
            replay(time)


def _moving_truck(bpy, terrain, track):
    rig = bpy.data.objects.new("World-clock toy truck", None)
    bpy.context.scene.collection.objects.link(rig)
    length, width = TOY_FOOTPRINT_M
    footprint = np.array([(-length,-width),(length,-width),(length,width),(-length,width)]) / 2
    blue = material(bpy, "Scuffed cobalt toy plastic", (.057,.188,.39), .45)
    yellow = material(bpy, "Sun-worn ochre toy plastic", (.59,.275,.029), .48)
    make_toy_truck(bpy, footprint, 0., blue, yellow, parent=rig)

    def apply(time):
        pose = track.evaluate(time)
        z = float(sample_height(terrain, pose.xy)) + .0015*pose.moving*np.sin(72.*pose.distance)
        rig.location = (*pose.xy,z)

    return apply


def collar_mesh():
    """Closed woven strap in the skinned dog's neck rest frame, in metres."""
    axis = np.array([.675, 0., .738])
    down = np.array([axis[2], 0., -axis[0]])
    center = np.array([.228, 0., .444])
    points, faces = [], []
    n = 64
    for i in range(n):
        theta = i * 2 * np.pi / n
        for z, padding in ((-.013, 0.), (.013, 0.), (.013, .005), (-.013, .005)):
            radial = (.081 + padding)*down*np.cos(theta)
            radial[1] = (.072 + padding)*np.sin(theta)
            points.append(center + z*axis + radial)
        for j in range(4):
            a, b = 4*i, 4*((i+1) % n)
            k = (j+1) % 4
            faces.append((a+j, a+k, b+k, b+j))
    return np.asarray(points), faces


def _dress_dog(bpy, dog):
    from .blender_dog_legacy import _bind
    from .blender_scene import mesh_object, material

    webbing = material(bpy, "Teal canvas", (.013, .24, .265), .74)
    piping = material(bpy, "Pale teal piping", (.265, .67, .62), .61)
    brass = material(bpy, "Brushed brass clasp", (.81, .43, .095), .35, .61)
    points, faces = collar_mesh()
    strap = mesh_object(bpy, "River • woven collar", points.tolist(), faces, webbing)
    strap.data.materials.append(piping)
    strap.data.materials.append(brass)
    for i, face in enumerate(strap.data.polygons):
        face.use_smooth = i % 4 == 2
        if i % 4 in (1, 3):
            face.material_index = 1
        if (i // 4) % 32 in (10, 11, 12):
            face.material_index = 2
    _bind(strap, dog.rig, {"neck": np.ones(len(points))})


def make_hero_life(bpy, bundle, actors):
    terrain = bundle.terrain
    seed = bundle.resolved_config.seed
    identity = bundle.manifest["identity"]
    irregular = any(region["id"] == "enclosed-lawn" and len(region["polygon_xy_m"]) > 4
                    for region in identity.get("hero_regions", ()))
    description = identity.get("hero_product", {})
    closeout = any(str(value).lower().startswith("u09") for value in
                   (identity.get("animal_asset_id"), description.get("animal_asset_id"),
                    description.get("vehicle_profile_id")))
    support = SupportProvider.from_bundle(bundle) if closeout else None
    interactive = any(actor["kind"] == "toy" for actor in actors)
    replays, motions = [], {}
    for actor in actors:
        track = story_track(bundle, actor["id"])
        if actor["kind"] == "dog":
            if closeout:
                dog, motion = build_dog_replay(bpy, support, track, seed, attention_track=bundle.trajectory)
                if description.get("art_direction") == "morning-yard":
                    _dress_dog(bpy, dog)
                replays.append(partial(apply_grounded_actor, dog, motion))
                motions["dog"] = motion
            else:
                replays.append(partial(_apply_dog, make_dog(bpy, seed, legacy=True), terrain, track))
        elif actor["kind"] == "hedgehog":
            scale = actor["radius_m"] / .225 if irregular else 1.
            if closeout:
                hedgehog, motion = build_hedgehog_replay(bpy, support, track, seed, scale=scale)
                replays.append(partial(apply_grounded_actor, hedgehog, motion))
                motions["hedgehog"] = motion
            else:
                hedgehog = _hedgehog(bpy, seed)
                hedgehog[0].scale = (scale,) * 3
                replays.append(partial(_apply_hedgehog, hedgehog, terrain, track,
                                      mower=bundle.trajectory if interactive else None))
        elif actor["kind"] == "toy":
            replays.append(_moving_truck(bpy, terrain, track))
        elif actor["kind"] == "ball":
            replays.append(_rolling_ball(bpy, terrain, track, actor["radius_m"]).apply)
    return HeroLife(tuple(replays), motions)
