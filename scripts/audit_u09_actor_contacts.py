"""Measure actual Blender paw transforms and skin over synthetic and sealed actor replays."""

import argparse
from dataclasses import asdict
from math import ceil, floor
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mower_pov.actors.behavior import story_track
from mower_pov.actors.gait import DOG_LEGS
from mower_pov.cache import load_bundle
from mower_pov.contracts import Terrain
from mower_pov.final_closeout.actor_contact import (
    SupportPatch, SupportProvider, audit_actor_motion, review_dog_track, review_hedgehog_track,
)
from mower_pov.rendering.blender_hero_life import build_dog_replay, build_hedgehog_replay


def _point_array(mesh):
    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    return vertices.reshape(-1, 3)


def _radial_extent(evaluated, origin):
    kind = evaluated.type
    matrix = np.asarray(evaluated.matrix_world)
    radii = 0.
    if kind == "CURVES":
        data = evaluated.data.attributes
        points = np.empty(len(data["position"].data) * 3, dtype=np.float32)
        data["position"].data.foreach_get("vector", points)
        points = points.reshape(-1, 3)
        radii = np.zeros(len(points), dtype=np.float32)
        if "radius" in data:
            data["radius"].data.foreach_get("value", radii)
            radii *= np.linalg.norm(matrix[:3, :3], ord=2)
    elif kind == "CURVE":
        mesh = evaluated.to_mesh()
        points = _point_array(mesh)
        evaluated.to_mesh_clear()
    else:
        points = _point_array(evaluated.data)
    world = points @ matrix[:3, :3].T + matrix[:3, 3]
    return float((np.linalg.norm(world[:, :2] - origin, axis=1) + radii).max())


def _soles(skin):
    rest = _point_array(skin.data)
    soles = {}
    for leg in DOG_LEGS:
        group = skin.vertex_groups[leg.name + ".paw"].index
        verts = [v.index for v in skin.data.vertices
                 if any(g.group == group and g.weight > .98 for g in v.groups)]
        candidate = np.asarray(verts, dtype=int)
        if len(candidate) < 4:
            raise ValueError(f"insufficient evaluated sole vertices for {leg.name}")
        z = rest[candidate, 2]
        soles[leg.name] = candidate[z <= z.min() + .0026]
    return soles


def _hedgehog_sole_parts(rig):
    """Use the actual pad and toe meshes beneath each named animated paw."""
    result = {}
    for name, paw in rig.paws.items():
        parts = (paw, *(obj for obj in paw.children if obj.type == "MESH"))
        result[name] = tuple((obj, np.flatnonzero(_point_array(obj.data)[:, 2] <= -.34))
                             for obj in parts)
    return result


def _ground_gap(evaluated, indices, support):
    matrix = np.asarray(evaluated.matrix_world)
    vertices = _point_array(evaluated.data)[indices]
    world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
    return float((world[:, 2] - support.height_m(world[:, :2])).min())


def _measure(rig, cache, times, proxy_radius):
    observed, sole_errors, world_jumps, joints = {}, [], [], []
    skin = getattr(rig, "surface", None)
    soles = _soles(skin) if skin is not None else {}
    hedgehog_soles = _hedgehog_sole_parts(rig) if hasattr(rig, "paws") else {}
    sole_counts = ({name: len(verts) for name, verts in soles.items()} if soles else
                   {name: sum(len(verts) for _, verts in parts) for name, parts in hedgehog_soles.items()})
    part_extents = {}
    root_parts = [obj for obj in bpy.context.scene.objects if obj.type in {"MESH", "CURVES", "CURVE"}]
    for i, sample in enumerate(times):
        t = float(sample)
        pose = cache.evaluate(t)
        rig.apply(pose)
        bpy.context.view_layer.update()
        observed[t] = {name: tuple(point) for name, point in rig.paw_anchors().items()}
        if i % 13 == 0:
            before = observed[t]
            rig.apply(cache.evaluate(float(times[-i - 1])))
            bpy.context.view_layer.update()
            rig.apply(pose)
            bpy.context.view_layer.update()
            world_jumps.extend(np.linalg.norm(np.asarray(rig.paw_anchors()[name]) - point)
                               for name, point in before.items())
        depsgraph = bpy.context.evaluated_depsgraph_get()
        if skin is not None:
            eval_skin = skin.evaluated_get(depsgraph)
            vertices = _point_array(eval_skin.data)
            matrix = np.asarray(eval_skin.matrix_world)
            for name, leg in pose.legs.items():
                lower = rig.rig.pose.bones[name + ".lower"]
                joints.append(np.linalg.norm(np.asarray(lower.tail) - leg.ankle))
                if leg.planted:
                    world = vertices[soles[name]] @ matrix[:3, :3].T + matrix[:3, 3]
                    gap = world[:, 2] - cache.support.height_m(world[:, :2])
                    sole_errors.append(float(gap.min()))
        elif hedgehog_soles:
            for name, foot in pose.legs.items():
                if foot.planted:
                    sole_errors.append(min(_ground_gap(part.evaluated_get(depsgraph), vertices, cache.support)
                                           for part, vertices in hedgehog_soles[name]))
        if i % 8 == 0:
            for part in root_parts:
                extent = _radial_extent(part.evaluated_get(depsgraph), pose.root.xy)
                part_extents[part.name] = max(part_extents.get(part.name, 0.), extent)
    span = max(part_extents.values())
    penetration = max(0., -min(sole_errors)) if sole_errors else None
    sole_passed = penetration <= .005 if penetration is not None else None
    audit = asdict(audit_actor_motion(cache, cache.support, observed=observed))
    return {
        "motion_cache_id": cache.identity, "groom_binding_digest": cache.groom_binding_digest,
        "window_s": [float(times[0]), float(times[-1])], "contact": audit,
        "maximum_measured_out_of_order_difference_m": max(world_jumps, default=0.),
        "maximum_measured_joint_error_m": max(joints, default=None),
        "visual_proxy_radius_m": proxy_radius, "horizontal_mesh_extent_sampled_m": span,
        "sampled_horizontal_mesh_envelope_pass": span <= proxy_radius + 1e-6,
        "limiting_mesh": max(part_extents, key=part_extents.get),
        "sampled_radial_extent_by_object_m": part_extents,
        "planted_sole_mesh_sample_count": len(sole_errors),
        "planted_sole_mesh_vertex_count": sole_counts,
        "sole_mesh_absolute_ground_gap_p95_m": (float(np.percentile(np.abs(sole_errors), 95))
                                              if sole_errors else None),
        "sole_mesh_largest_penetration_m": penetration,
        "sole_mesh_pass": sole_passed,
        "sole_mesh_status": ("NOT_EVALUATED" if sole_passed is None else "PASS" if sole_passed else "FAIL"),
    }


def _sample(kind, track, support, seed, window, proxy_radius, *, groom, attention_track=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind == "dog":
        rig, cache = build_dog_replay(bpy, support, track, seed, groom=groom, attention_track=attention_track)
    else:
        rig, cache = build_hedgehog_replay(bpy, support, track, seed, scale=proxy_radius / .225)
    result = _measure(rig, cache, np.arange(window[0] * 30, window[1] * 30 + 1) / 30, proxy_radius)
    return {**result, "render_seed": seed,
            "uses_mower_trajectory_for_attention": attention_track is not None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--no-groom", action="store_true")
    parser.add_argument("--presentation", action="store_true",
                        help="audit the selected sealed presentation bundle without studio fixtures")
    parser.add_argument("--case-id")
    parser.add_argument("--studio-dog-seed", type=int, default=20261202)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.presentation and args.state is None:
        parser.error("--presentation requires --state")
    terrain = Terrain(np.zeros((42, 64)), np.array([-2., -2.]), .1,
                      np.ones((42, 64), bool), (-9., -9., -8., -8.))
    hard = SupportPatch("Sandstone practice slab", ((.79, -1.), (4., -1.), (4., 2.), (.79, 2.)),
                        (0., 0., .024))
    support = SupportProvider(terrain, (hard,))
    groom = not args.no_groom
    results = {"blender_version": bpy.app.version_string, "measurement_sample_hz": 30}
    if not args.presentation:
        results.update(
            studio_dog=_sample("dog", review_dog_track(), support, args.studio_dog_seed,
                               (0, 10), .46, groom=groom),
            studio_hedgehog=_sample("hedgehog", review_hedgehog_track(), support, 20261207, (0, 6),
                                   .16, groom=groom),
        )
    if args.state:
        bundle = load_bundle(args.state)
        identity = bundle.manifest["identity"]
        support = SupportProvider.from_bundle(bundle)
        for actor in identity["hero_actors"]:
            kind = actor["kind"]
            if kind not in ("dog", "hedgehog"):
                continue
            track = story_track(bundle, actor["id"])
            moving = np.flatnonzero(np.diff(track.samples[:, 3]) > 1e-10)
            if moving.size:
                first, last = track.times[moving[0]], track.times[moving[-1] + 1]
                window = max(ceil(track.times[0]), floor(first - .6)), min(ceil(last + 1.), floor(track.times[-1]))
            else:
                window = ceil(track.times[0]), min(ceil(track.times[0]) + 2, floor(track.times[-1]))
            label = "presentation" if args.presentation else "sealed_u08"
            results[f"{label}_{kind}"] = _sample(
                kind, track, support, bundle.resolved_config.seed, window, actor["radius_m"],
                groom=groom, attention_track=bundle.trajectory if args.presentation and kind == "dog" else None,
            )
        results["sealed_state_id"] = identity["state_id"]
        results["render_bundle_id"] = bundle.run_id
        results["case_id"] = args.case_id
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    failed = [name for name, row in results.items() if isinstance(row, dict) and "contact" in row
              and (not row["contact"]["passed"] or not row["sampled_horizontal_mesh_envelope_pass"]
                   or row["sole_mesh_pass"] is not True)]
    if failed:
        raise AssertionError(f"Contact or proxy envelope gate failed in {failed}")


if __name__ == "__main__":
    main()
