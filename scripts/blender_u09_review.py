"""Render U09 asset and contact review windows without retiming the world clock."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mower_pov.actors.behavior import story_track
from mower_pov.cases.evidence import hash_file
from mower_pov.final_closeout.actor_contact import (
    SupportProvider, audit_actor_motion, review_dog_track,
)
from mower_pov.rendering.blender_hero_life import build_dog_replay
from mower_pov.rendering.blender_scene import box, build_scene, material, mesh_object
from mower_pov.rendering.blender_worker import configure_device


def _look(camera, point, target, *, lens=None):
    camera.location = tuple(point)
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()
    if lens is not None:
        camera.data.lens = lens
    camera.data.dof.use_dof = False


def _area(scene, name, point, target, power, size, color):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.shape, data.size, data.color = power, "DISK", size, color
    lamp = bpy.data.objects.new(name, data)
    scene.collection.objects.link(lamp)
    lamp.location = point
    lamp.rotation_euler = (Vector(target) - lamp.location).to_track_quat("-Z", "Y").to_euler()


def _studio():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.world = bpy.data.worlds.new("Neutral studio bounce")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (.31, .33, .35, 1.)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = .46
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    floor = material(bpy, "Matte stone floor", (.27, .285, .29), .81)
    count = 64
    circle = np.column_stack((np.cos(np.arange(count) * 2*np.pi/count),
                              np.sin(np.arange(count) * 2*np.pi/count)))
    rim = ((4., 0.), (4.8, .05), (5.45, .28), (5.9, .75), (6.15, 1.4), (6.2, 2.3), (6.2, 6.))
    points = [(float(x), float(y), z) for radius, z in rim for x, y in radius*circle]
    faces = [tuple(range(count))]
    for ring in range(len(rim)-1):
        row = ring * count
        faces.extend((row+i, row+count+i, row+count+(i+1) % count, row+(i+1) % count)
                     for i in range(count))
    backdrop = mesh_object(bpy, "Seamless neutral cyclorama", points, faces, floor)
    for polygon in backdrop.data.polygons[1:]:
        polygon.use_smooth = True
    line = material(bpy, "Stone inlay for reading footfalls", (.11, .125, .13), .82)
    for x in np.arange(-.75, 2.8, .25):
        box(bpy, "Floor seam", (x, -.12, .00008), (.0015, 1.7, .00016), line)
    _area(scene, "Large warm key", (.4, -2.65, 3.75), (.85, .0, .24), 240, 3.4, (1., .96, .91))
    _area(scene, "Soft sky fill", (-1.12, .94, 2.), (.65, 0., .32), 140, 2.7, (.90, .94, 1.))
    _area(scene, "Rim from side window", (2.7, 1.4, 2.7), (1., 0., .28), 185, 2.3, (1., .97, .93))
    camera = bpy.data.objects.new("Neutral inspection camera", bpy.data.cameras.new("Inspection optics"))
    camera.data.clip_start = .01
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera


def _flat_terrain():
    from mower_pov.contracts import Terrain

    return Terrain(np.zeros((11, 11), dtype=float), np.array([-5., -5.]), 1.,
                   np.ones((11, 11), dtype=bool), np.zeros(4))


def _clay_camera(camera, index):
    views = (
        ((.0, -2., .36), (.0, .0, .29)),
        ((2., .0, .36), (.045, .0, .31)),
        ((-1.7, 1.15, .42), (-.02, .0, .30)),
        ((1.58, -1.4, .47), (.05, .0, .31)),
    )
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.16
    _look(camera, *views[index])


def _dog_fixture(kind, folder, bundle, seed):
    if kind == "dog-yard":
        replay = build_scene(str(bundle), "preview")
        scene, camera, terrain = replay.scene, replay.camera, replay.bundle.terrain
        replay.apply(603)
        camera.data.dof.use_dof = False
        x, y = np.asarray(camera.matrix_world.translation)[:2]
        ahead = np.asarray(-camera.matrix_world.to_3x3().col[2])[:2].copy()
        ahead /= np.linalg.norm(ahead)
        lateral = np.array([-ahead[1], ahead[0]])
        heading = float(np.arctan2(lateral[1], lateral[0]))
        # Keep the near-side dog between the camera and the known center planter.
        origin = np.array([x, y]) + 1.53 * ahead - 1.03 * lateral
        track = review_dog_track(origin_xy_m=tuple(origin), yaw_rad=heading)
        (folder / "low-pov-camera.json").write_text(json.dumps({
            "lens_mm": camera.data.lens, "camera_to_world": [list(row) for row in camera.matrix_world],
            "source_pose_s": 20.1, "fixture_origin_m": list(origin), "fixture_heading_rad": heading,
        }, indent=2, default=float))
    else:
        scene, camera = _studio()
        terrain, track = _flat_terrain(), review_dog_track()
    dog, motion = build_dog_replay(bpy, SupportProvider(terrain), track, seed,
                                   groom=kind != "dog-clay", clay=kind == "dog-clay")

    def apply(index):
        time = index / 30
        fixed = kind in {"dog-clay", "dog-face"}
        dog.apply(motion.evaluate(0. if fixed else time))
        if kind == "dog-clay":
            _clay_camera(camera, index)
        elif kind == "dog-face":
            _look(camera, (.84, -.50, .57), (.278, -.008, .47), lens=72)
        elif kind == "dog-studio":
            x, y = track.evaluate(time).xy
            _look(camera, (.67 + x*.62, -2.25 + y*.25, .58), (.24 + x*.77, y*.64, .30), lens=40)
    return scene, apply, (dog, motion)


def _world_fixture(kind, bundle):
    replay = build_scene(str(bundle), "preview")
    scene, camera = replay.scene, replay.camera
    track = story_track(replay.bundle, "hedgehog") if kind.startswith("hedgehog") else None

    def apply(index):
        replay.apply(index)
        if kind == "wheel-dock":
            cx, cy, _ = replay.chassis.matrix_world.translation
            _look(camera, (-2.88, -1.66, .27), (cx*.66 - 1.04, cy, .108), lens=37)
        elif kind == "wheel-roll":
            cx, cy, _ = replay.chassis.matrix_world.translation
            _look(camera, (cx+.23, cy-.56, .21), (cx+.030, cy-.05, .084), lens=40)
        elif kind == "hedgehog-study":
            x, y = track.evaluate(index / 30).xy
            _look(camera, (x-.62, y-.53, .23), (x+.012, y, .062), lens=42)
        else:
            camera.data.dof.use_dof = False

    return scene, apply, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=(
        "wheel-dock", "wheel-roll", "dog-clay", "dog-face", "dog-studio", "dog-yard",
        "hedgehog-study", "hedgehog-pov", "dog-live",
    ))
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--review-plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    provenance = {}
    if args.review_plan is not None:
        root = Path(__file__).resolve().parents[1]
        review = json.loads(args.review_plan.read_text())
        for name, expected in review["render_source_sha256"].items():
            if hash_file(root / name) != expected:
                raise ValueError(f"review source changed after the render plan: {name}")
        first_bundle = review["dog_empty_yard"] if args.kind == "dog-yard" else review["world_bundle"]
        if args.bundle is not None and args.bundle.resolve() != Path(first_bundle).resolve():
            raise ValueError("review scene does not match the registered review bundle")
        provenance = {"review_digest": review["review_digest"], "source_world_state": review["world_state_id"],
                      "bundle": args.bundle.name if args.bundle is not None else None}
    if args.kind in {"dog-clay", "dog-face", "dog-studio", "dog-yard"}:
        scene, apply, dog_motion = _dog_fixture(args.kind, folder, args.bundle, args.seed)
    else:
        scene, apply, dog_motion = _world_fixture(args.kind, args.bundle)
    device = configure_device(scene, "OPTIX", args.gpu)
    scene.render.fps = 30
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = (
        (1000, 760) if args.kind in {"dog-clay", "dog-face"} else (960, 540)
    )
    scene.render.threads_mode, scene.render.threads = "FIXED", 4
    scene.render.use_persistent_data = True
    scene.cycles.use_denoising = True
    scene.cycles.samples = 36 if args.kind in {"dog-clay", "dog-face"} else 16
    scene.cycles.seed = args.seed
    scene.cycles.use_animated_seed = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    anchors = {}
    with (folder / "frames.jsonl").open("w") as ledger:
        print(json.dumps({"blender": bpy.app.version_string, "device": device,
                          "kind": args.kind, **provenance}), file=ledger, flush=True)
        for index in range(args.first, args.stop):
            apply(index)
            bpy.context.view_layer.update()
            if dog_motion is not None and args.kind in {"dog-studio", "dog-yard"}:
                anchors[index / 30] = dog_motion[0].paw_anchors()
            png = folder / f"frame-{index:06d}.png"
            temporary = png.with_name(f".{png.stem}.pending.png")
            scene.render.filepath = str(temporary)
            bpy.ops.render.render(write_still=True)
            os.replace(temporary, png)
            print(json.dumps({"frame": index, "time_s": index / 30, "file": png.name,
                              "sha256": hash_file(png)}), file=ledger, flush=True)
    if anchors:
        _, motion = dog_motion
        report = audit_actor_motion(motion, motion.support, observed=anchors)
        (folder / "rig-contact.json").write_text(json.dumps(asdict(report), indent=2, allow_nan=False,
                                                             default=float))


if __name__ == "__main__":
    main()
