"""Extract evaluated Blender meshes for the U09 packaging and contact audit."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mower_pov.final_closeout.geometry_audit import presentation_280_profile, research_408_profile
from mower_pov.rendering.blender_product import make_charging_station, make_product_body


def _evaluated(objects, graph):
    for obj in objects:
        if obj.type == "MESH":
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            mesh.calc_loop_triangles()
            vertices = np.asarray([tuple(evaluated.matrix_world @ vertex.co) for vertex in mesh.vertices])
            triangles = np.asarray([tuple(loop.vertices) for loop in mesh.loop_triangles])
            evaluated.to_mesh_clear()
            if len(vertices) and len(triangles):
                yield obj.name, vertices, triangles


def _cut_sections(vertices, triangles, elevations):
    points = vertices[triangles]
    following = np.roll(points, -1, axis=1)
    sections = {}
    for z in elevations:
        crosses = (points[..., 2] - z) * (following[..., 2] - z) < 0.
        paired = crosses.sum(axis=1) == 2
        if not paired.any():
            continue
        start, end = points[paired][crosses[paired]], following[paired][crosses[paired]]
        factor = (z - start[:, 2]) / (end[:, 2] - start[:, 2])
        segments = (start + factor[:, None] * (end - start)).reshape(-1, 2, 3)
        # Compare the interior of the sliced segments as well as their endpoints.
        origin = segments[:, 0]
        tangent = segments[:, 1] - origin
        length2 = np.einsum("ij,ij->i", tangent[:, :2], tangent[:, :2])
        along = np.divide(-np.einsum("ij,ij->i", origin[:, :2], tangent[:, :2]), length2,
                          out=np.zeros_like(length2), where=length2 > 1.e-18)
        witnesses = origin + np.clip(along, 0., 1.)[:, None] * tangent
        radius = np.linalg.norm(witnesses[:, :2], axis=1)
        closest = int(radius.argmin())
        sections[str(z)] = {"nearest_radius_m": float(radius[closest]),
                            "witness_xyz_m": witnesses[closest].tolist()}
    return sections


def _summary(parts, elevations):
    vertices = np.concatenate([vertices for _, vertices, _ in parts])
    return {
        "bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        "parts": {name: {"bounds_m": [v.min(axis=0).tolist(), v.max(axis=0).tolist()],
                         "max_planar_radius_m": float(np.linalg.norm(v[:, :2], axis=1).max()),
                         "cut_sections": _cut_sections(v, triangles, elevations),
                         "vertices": len(v), "triangles": len(triangles)}
                  for name, v, triangles in parts},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("u08-research-408", "u09-presentation-280"), required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--npz", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    historical = args.profile == "u08-research-408"
    profile = research_408_profile() if historical else presentation_280_profile()
    authored = None if historical else profile
    mower = SimpleNamespace(**{name: getattr(profile, name) for name in (
        "length_m", "width_m", "track_m", "blade_radius_m", "blade_xy_m",
    )})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    body, wheels, _, _ = make_product_body(bpy, scene, mower, profile=authored)
    make_charging_station(bpy, scene, (0., 0., 0.), 0., profile=authored)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    body_parts = tuple(_evaluated(body.children_recursive, graph))
    dock_parts = tuple(_evaluated((obj for obj in scene.objects if obj.parent and
                                  obj.parent.name == "Physical docking frame"), graph))
    center = sum(profile.blade_z_m) / 2
    elevations = (center - .0013, center, center + .0013)
    wheel_parts = {key: tuple(_evaluated(axle.children_recursive, graph))
                   for key, axle in zip(("left", "right", "caster"), wheels)}
    if historical:
        wheel_parts.update({key: tuple(part for part in body_parts if part[0] == name) for key, name in (
            ("caster", "Protected rear caster"), ("front_roller", "Underbody front support roller"),
        )})
    rolling_names = {name for parts in wheel_parts.values() for name, _, _ in parts}
    steering = () if historical else tuple(
        _evaluated((obj for obj in wheels[-1].parent.children if obj != wheels[-1]), graph))
    steering_names = {name for name, _, _ in steering}
    arrays = {f"wheel_{key}": np.concatenate([vertices for _, vertices, _ in parts])
              for key, parts in wheel_parts.items()}
    arrays["body"] = np.concatenate([vertices for _, vertices, _ in body_parts])
    arrays["body_fixed"] = np.concatenate([vertices for name, vertices, _ in body_parts
                                           if name not in rolling_names | steering_names])
    arrays["lower_housing"] = np.concatenate([vertices for name, vertices, _ in body_parts if name.startswith(
        ("Solid lower drive and impact housing", "Elastomer-edged floating impact skirt"))])
    if steering:
        arrays["caster_support"] = np.concatenate([vertices for _, vertices, _ in steering])
    arrays["cutters"] = np.concatenate([vertices for name, vertices, _ in body_parts
                                        if name.startswith(("Low-profile guarded cutter tip", "Measured cutter lip"))])
    arrays["guard"] = np.concatenate([vertices for name, vertices, _ in body_parts
                                      if name.startswith("Recessed protective cutting shroud")])
    arrays["dock"] = np.concatenate([vertices for _, vertices, _ in dock_parts])
    out = {
        "profile_id": profile.id, "blender": bpy.app.version_string,
        "effective_radius_m": profile.blade_radius_m, "sample_cut_heights_m": elevations,
        "body": _summary(body_parts, elevations),
        "wheels": {key: _summary(parts, elevations) for key, parts in wheel_parts.items()},
        "dock": _summary(dock_parts, ()),
        "caster_support": _summary(steering, ()) if steering else None,
        "axles": [{"origin_m": list(wheel.matrix_world.translation),
                    "positive_lateral_axis": list(wheel.matrix_world.to_3x3().col[1]),
                    "basis_determinant": wheel.matrix_world.to_3x3().determinant()}
                   for wheel in wheels],
    }
    clearance = {}
    for key, parts in wheel_parts.items():
        blade = [section["nearest_radius_m"] - profile.blade_radius_m for _, vertices, triangles in parts
                 for section in _cut_sections(vertices, triangles, elevations).values()]
        guard = [section["nearest_radius_m"] - profile.guard_radius_m for _, vertices, triangles in parts
                 for section in _cut_sections(vertices, triangles, profile.guard_z_m).values()]
        clearance[key] = {"min_blade_section_margin_m": min(blade, default=None),
                          "min_guard_section_margin_m": min(guard, default=None)}
        if key in {"left", "right"}:
            inner_face = float(abs(arrays[f"wheel_{key}"][:, 1]).min())
            clearance[key].update({"inner_face_abs_y_m": inner_face,
                                   "blade_margin_all_roll_angles_m": inner_face - profile.blade_radius_m,
                                   "guard_margin_all_roll_angles_m": inner_face - profile.guard_radius_m})
    out["evaluated_cut_clearance"] = clearance
    args.json.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.npz, **arrays)


if __name__ == "__main__":
    main()
