"""Export the original U04 mower and charger as appendable Blender collections.

Run with blender -b -P scripts/export_u04_product_asset.py -- output.blend.
"""

import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mower_pov.cases.contracts_v2 import BASE_ROBOT
from mower_pov.contracts import MowerConfig
from mower_pov.rendering.blender_product import make_charging_station, make_product_body
from mower_pov.rendering.blender_scene import box, material


def _collection(bpy, scene, root, label):
    collection = bpy.data.collections.new(label)
    scene.collection.children.link(collection)
    for obj in (root, *root.children_recursive):
        for old in tuple(obj.users_collection):
            old.objects.unlink(obj)
        collection.objects.link(obj)


def main():
    import bpy
    from mathutils import Vector

    output = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"

    cfg = MowerConfig(**asdict(BASE_ROBOT), blade_xy_m=(0.0, 0.0), row_spacing_m=0.25)
    mower, _, _, indicator = make_product_body(bpy, scene, cfg)
    indicator.default_value = 0.55
    _collection(bpy, scene, mower, "U04 Mower")
    charging = make_charging_station(bpy, scene, (0.0, 0.0, 0.0), 0.0)
    charging.default_value = 1.5
    dock = bpy.data.objects["Physical docking frame"]
    _collection(bpy, scene, dock, "U04 Charging Station")

    key = bpy.data.lights.new("Large warm key", "AREA")
    key.energy, key.shape, key.size = 160, "DISK", 1.4
    obj = bpy.data.objects.new(key.name, key)
    scene.collection.objects.link(obj)
    obj.location = (0.1, -1.3, 1.45)
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()
    fill = bpy.data.lights.new("Cool diffuse fill", "AREA")
    fill.color, fill.energy, fill.size = (0.75, 0.86, 1.0), 50, 1.0
    obj = bpy.data.objects.new(fill.name, fill)
    scene.collection.objects.link(obj)
    obj.location = (-0.8, 0.8, 0.95)
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()
    material_floor = material(bpy, "Neutral inspection background", (0.21, 0.23, 0.22), 0.90)
    box(bpy, "Asset preview backdrop", (0, 0, -0.020), (200, 200, 0.038), material_floor)
    camera_data = bpy.data.cameras.new("Asset preview")
    camera_data.lens = 49
    camera = bpy.data.objects.new(camera_data.name, camera_data)
    scene.collection.objects.link(camera)
    camera.location = (-0.74, 1.09, 0.69)
    camera.rotation_euler = (
        (Vector((-0.02, 0.0, 0.08)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    scene.camera = camera
    for area in bpy.data.workspaces["Layout"].screens[0].areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)


if __name__ == "__main__":
    main()
