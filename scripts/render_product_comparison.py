"""Render fixed-tripod, same-location before/after views of two U04 cuts."""

from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from mower_pov.cases.evidence import hash_file, write_json
from mower_pov.rendering.blender_scene import build_scene
from mower_pov.rendering.blender_worker import configure_device


def main():
    import bpy
    from mathutils import Vector

    bundle, course, results = (Path(arg) for arg in sys.argv[sys.argv.index("--")+1:])
    stage = json.loads(course.read_text())
    replay = build_scene(str(bundle), "continuous")
    device = configure_device(replay.scene, "OPTIX", 0)
    replay.scene.cycles.samples = 32
    replay.scene.cycles.seed = replay.bundle.resolved_config.seed % 2147483647
    replay.scene.render.use_persistent_data = True
    replay.camera.data.dof.use_dof = False
    replay.camera.data.lens = 34.
    results.mkdir(parents=True, exist_ok=True)
    if "inner_perimeter" in stage:
        edge_camera = (-.88, 1.70, 1.0), (-.88, 1.26, .03)
        outer = ("outer", *edge_camera,
                 (("before", stage["inner_start_s"]-1.),
                  ("after-inner", stage["inner_done_s"]+.25),
                  ("after", stage["return_start_s"]+22.)))
    else:
        outer = ("outer", (-1.68, 1.71, .39), (-.09, 1.03, .035),
                 (("before", stage["trim_start_s"]-1.), ("after", stage["return_start_s"])))
    shots = (
        outer,
        ("deferred", (-1.85, -1.46, .40), (-.35, -.78, .04),
         (("before", stage["primary_stop_s"]), ("after", stage["recovery_done_s"]+.25))),
    )
    frames = []
    for name, location, target, moments in shots:
        for state, instant in moments:
            index = round(instant*replay.scene.render.fps)
            replay.apply(index)
            cam = replay.camera
            cam.location = location
            cam.rotation_euler = (Vector(target)-cam.location).to_track_quat("-Z","Y").to_euler()
            path = results/f"U04-{name}-{state}.png"
            replay.scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            frames.append({"case":name, "status":state, "frame":index,
                           "absolute_s":index/replay.scene.render.fps, "position_m":location,
                           "point_of_aim_m":target, "file":path.name, "sha256":hash_file(path)})
    write_json(results/"tripod-views.json",{
        "device":device, "blender":bpy.app.version_string, "replay_bundle_id":replay.bundle.run_id,
        "state_id":replay.bundle.manifest["identity"]["state_id"], "frames":frames})


if __name__ == "__main__":
    main()
