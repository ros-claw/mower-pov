"""Export the family dog as a Blender collection and audit its sampled asset poses."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mower_pov.contracts import Terrain
from mower_pov.final_closeout.actor_contact import ActorAsset, SupportProvider, bake_actor_motion, review_dog_track
from mower_pov.rendering.blender_dog import make_dog


def _points(obj):
    if obj.type == "MESH":
        coordinates, prop = obj.data.vertices, "co"
    else:
        coordinates, prop = obj.data.attributes["position"].data, "vector"
    array = np.empty((len(coordinates), 3), dtype="f")
    coordinates.foreach_get(prop, array.ravel())
    return array


def _skin_reference(dog):
    points = _points(dog.surface)
    edges = np.empty((len(dog.surface.data.edges), 2), dtype="i")
    dog.surface.data.edges.foreach_get("vertices", edges.ravel())
    length = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
    x, y, z = points[edges].mean(axis=1).T
    regions = {
        "ventral_torso": (np.abs(x) < .18) & (np.abs(y) < .04) & (z > .215) & (z < .326),
        "shoulder_and_haunch": (np.abs(x) > .095) & (np.abs(x) < .24)
        & (np.abs(y) > .048) & (z > .247) & (z < .409),
        "legs_and_paws": z < .220,
    }
    return edges, length, {name: mask & (length > .002) for name, mask in regions.items()}


def _pose_measurement(dog, reference, time=None):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    to_root = dog.rig.matrix_world.inverted()
    shapes = []
    for obj in dog.rig.children_recursive:
        evaluated = obj.evaluated_get(depsgraph)
        transform = to_root @ evaluated.matrix_world
        geometry = _points(evaluated)
        shapes.append(geometry @ np.asarray(transform.to_3x3()).T + np.asarray(transform.translation))
    xyz = np.concatenate(shapes)
    curves = dog.groom.evaluated_get(depsgraph)
    skin = BVHTree.FromObject(dog.surface, depsgraph)
    # Sample distributed roots rather than points farther up each strand.
    roots = [curves.data.curves[i].points[0].position for i in range(0, len(curves.data.curves), 13)]
    residuals = np.array([skin.find_nearest(root)[3] for root in roots])
    hair_radius = max(float(item.value) for item in curves.data.attributes["radius"].data)
    edges, rest_length, regions = reference
    posed_skin = _points(dog.surface.evaluated_get(depsgraph))
    posed_length = np.linalg.norm(posed_skin[edges[:, 1]] - posed_skin[edges[:, 0]], axis=1)
    strain = {}
    for name, mask in regions.items():
        ratio = posed_length[mask] / rest_length[mask]
        p01, p05, p95, p99 = np.quantile(ratio, [.01, .05, .95, .99])
        strain[name] = {
            "edge_count": int(mask.sum()),
            "posed_to_rest_length_p01": float(p01), "posed_to_rest_length_p05": float(p05),
            "posed_to_rest_length_p95": float(p95), "posed_to_rest_length_p99": float(p99),
            "edges_with_ratio_below_half_or_above_1_5": int(((ratio < .5) | (ratio > 1.5)).sum()),
        }
    return {
        "absolute_s": time,
        "bounds_m": [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
        "maximum_horizontal_radius_m": float(np.linalg.norm(xyz[:, :2], axis=1).max() + hair_radius),
        "sampled_curve_roots": len(roots),
        "groom_root_distance_p95_m": float(np.quantile(residuals, .95)),
        "groom_root_distance_max_m": float(residuals.max()),
        "skin_edge_length_ratios": strain,
    }


def _collection(dog, scene):
    asset = bpy.data.collections.new("Warm short-haired family dog")
    scene.collection.children.link(asset)
    for obj in (dog.rig, *dog.rig.children_recursive):
        for group in tuple(obj.users_collection):
            group.objects.unlink(obj)
        asset.objects.link(obj)
    asset.asset_mark()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.
    scene.render.engine = "CYCLES"
    bpy.context.preferences.filepaths.save_version = 0
    dog = make_dog(bpy, args.seed)
    _collection(dog, scene)
    reference = _skin_reference(dog)
    rest = _pose_measurement(dog, reference)

    terrain = Terrain(np.zeros((100, 120)), np.array([-6., -5.]), .1,
                      np.ones((100, 120), dtype=bool), (50., 50., 51., 51.))
    actor = ActorAsset("dog", groom_binding_digest=dog.groom_binding_digest)
    motion = bake_actor_motion(actor, review_dog_track(), SupportProvider(terrain), args.seed)
    action_times = {
        "stance": 0., "first_step": 1.15, "loaded_walk": 2.25, "flexed_walk": 2.8,
        "deceleration": 3.35, "sniff": 4.15, "head_turn": 5.6, "resume": 8.15,
        "late_walk": 9.15,
    }
    poses = {}
    for name, time in action_times.items():
        dog.apply(motion.evaluate(time))
        poses[name] = _pose_measurement(dog, reference, time)

    limits = [rest, *poses.values()]
    if max(row["maximum_horizontal_radius_m"] for row in limits) > .46:
        raise ValueError("evaluated dog exceeds the sealed 0.46 m horizontal actor radius")
    if max(row["groom_root_distance_max_m"] for row in limits) > 5e-4:
        raise ValueError("a sampled hair root detached from the evaluated skin")

    dog.rig.location = (0., 0., 0.)
    dog.rig.rotation_euler = (0., 0., 0.)
    for bone in dog.rig.pose.bones:
        bone.matrix_basis.identity()
    for key in (dog.surface.data.shape_keys.key_blocks if dog.surface.data.shape_keys else ()):
        key.value = 0.
    bpy.context.view_layer.update()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()), compress=True)
    with args.output.open("rb") as blend:
        blend_digest = file_digest(blend, "sha256").hexdigest()
    report = {
        "asset": args.output.name, "sha256": blend_digest, "blender": bpy.app.version_string,
        "seed": args.seed, "units": "m", "meters_per_unit": scene.unit_settings.scale_length,
        "skin_vertices": len(dog.surface.data.vertices), "skin_faces": len(dog.surface.data.polygons),
        "bones": {bone.name: (bone.parent.name if bone.parent else None) for bone in dog.rig.data.bones},
        "bound_guides": sum(marker.value for marker in dog.groom.data.attributes["groom_guide"].data),
        "total_strands": len(dog.groom.data.curves), "groom_binding_sha256": dog.groom_binding_digest,
        "rest": rest, "posed_checks": poses,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
