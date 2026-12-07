"""Bony orbital rims, nose, claws and inner paw pads for the family dog."""

import numpy as np

from ..actors.gait import DOG_LEGS
from .blender_dog import _bind, _coat_colors, _color_attribute, _ease, _fit_distal_profile, _sweep
from .blender_scene import material, mesh_object


def _detail(bpy, rig, bone, name, points, faces, finish):
    detail = mesh_object(bpy, name, points.tolist(), faces, finish)
    detail.data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    _bind(detail, rig, {bone: np.ones(len(points))})
    return detail


def _color_finish(bpy, name, rgb, roughness):
    finish = material(bpy, name, rgb, roughness)
    nodes, links = finish.node_tree.nodes, finish.node_tree.links
    attribute = nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = "Coat"
    bsdf = nodes.get("Principled BSDF")
    links.new(attribute.outputs["Color"], bsdf.inputs["Base Color"])
    return finish, bsdf


def _ring_faces(count, levels, sign):
    faces = [(i * count + k, i * count + (k + 1) % count,
              (i + 1) * count + (k + 1) % count, (i + 1) * count + k)
             for i in range(levels - 1) for k in range(count)]
    return faces if sign > 0 else [tuple(reversed(face)) for face in faces]


def _eye(bpy, rig, skin, sign, eye_finish, skin_finish):
    count = 48
    theta = np.arange(count) * (2 * np.pi / count)
    front = np.cos(theta)
    up = np.sin(theta)
    arc_x = .0124 * front
    arc_z = .0079 * up * (1. - .32 * abs(front)) - .0016 * front + .0011 * up**2
    center_x, center_z = .330 + .0007 * sign, .509 + .0004 * sign

    def skin_line(radius, lift):
        x, z = center_x + radius * arc_x, center_z + radius * arc_z
        hits = [skin.ray_cast((a, sign * .20, b), (0, -sign, 0)) for a, b in zip(x, z)]
        outward = np.array([hit[0][1] if hit[0] is not None else sign * .053 for hit in hits])
        return np.column_stack((x, outward + sign * lift, z))

    orbit = skin_line(1., .00039)
    depth = sign * orbit[:, 1]
    radii = np.linspace(.009, 1., 12)
    eye = np.concatenate([
        np.column_stack((center_x + r * arc_x,
                         sign * (depth * r**2 + (.0627 + .0010 * front) * (1. - r**2)),
                         center_z + r * arc_z))
        for r in radii
    ])
    shell = _detail(bpy, rig, "head", "Inset eye globe and cornea", eye,
                    _ring_faces(count, len(radii), sign) + [
                        tuple(reversed(range(count))) if sign > 0 else tuple(range(count))
                    ], eye_finish)
    x, _, z = eye.T
    x, z = x - center_x - .0012, z - center_z - .0004
    radius = np.hypot(x, z)
    pupil = 1. - _ease(.0034, .00435, radius)
    iris = 1. - _ease(.0066, .0088, radius)
    limbus = np.exp(-((radius - .0072) / .0012)**2)
    streaks = .77 + .20 * np.sin(21 * np.arctan2(z, x) + 370 * radius)
    sclera = np.tile((.089, .052, .032), (len(eye), 1))
    hazel = np.array([.193, .088, .036]) * streaks[:, None]
    colors = sclera + iris[:, None] * (hazel - sclera)
    colors *= (1. - .39 * limbus)[:, None]
    colors += pupil[:, None] * (np.array([.0048, .0028, .0021]) - colors)
    _color_attribute(shell, colors)

    lid = np.vstack((orbit, skin_line(1.08, .00058), skin_line(1.19, .00025),
                     skin_line(1.31, -.0013)))
    eyelid = _detail(bpy, rig, "head", "Folded upper and lower eyelids", lid,
                     _ring_faces(count, 4, sign), skin_finish)
    tint = _coat_colors(lid)
    tint[:count] *= (.22 + .15 * _ease(-.10, -.80, up))[:, None]
    tint[count:2 * count] *= .74
    tint[2 * count:3 * count] *= .92
    _color_attribute(eyelid, tint)


def _nose(bpy, rig):
    finish, bsdf = _color_finish(bpy, "Peat nose leather and nostril pigment", (.039, .023, .018), .55)
    nodes, links = finish.node_tree.nodes, finish.node_tree.links
    coords = nodes.new("ShaderNodeTexCoord")
    grain = nodes.new("ShaderNodeTexVoronoi")
    grain.feature = "DISTANCE_TO_EDGE"
    grain.inputs["Scale"].default_value = 920.
    links.new(coords.outputs["Object"], grain.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .00068
    bump.inputs["Strength"].default_value = .42
    links.new(grain.outputs["Distance"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Coat Weight"].default_value = .055
    points, faces = _sweep([
        (.435, 0., .474, .012, .009), (.440, 0., .475, .022, .014),
        (.447, 0., .477, .026, .014), (.454, 0., .478, .024, .012),
        (.461, 0., .478, .015, .009), (.464, 0., .479, .006, .005),
    ], segments=48)
    x, y, z = points.T
    aperture = (((np.abs(y) - .015) / .0075) ** 2
                + ((z - .480 + .12 * (np.abs(y) - .015)) / .0039) ** 2)
    pit = np.exp(-2.3 * aperture) * _ease(.448, .458, x)
    philtrum = np.exp(-(y / .0032)**2) * (1. - _ease(.474, .478, z)) * _ease(.450, .460, x)
    x -= .0041 * pit + .0017 * philtrum
    tones = np.tile((.046, .029, .022), (len(x), 1))
    tones *= (.81 + .24 * np.sin(76 * y + 127 * z) + .15 * _ease(.475, .491, z))[:, None]
    tones *= (1. - .90 * np.maximum(pit, .54 * philtrum))[:, None]
    x[:] = _fit_distal_profile(x)
    nose = _detail(bpy, rig, "head", "Sculpted nose mirror with two nostril recesses", points, faces, finish)
    _color_attribute(nose, tones)


def _paws(bpy, rig):
    claw = material(bpy, "Short worn keratin claws", (.103, .073, .050), .58,
                    surface_noise=(262., .20, .0004))
    pad = material(bpy, "Paw-pad leather", (.067, .044, .035), .79,
                   surface_noise=(341., .26, .0007))
    for leg in DOG_LEGS:
        x, y, _ = rig.data.bones[leg.name + ".paw"].head_local
        for lateral, forward in ((-.014, .028), (-.0056, .035), (.0056, .035), (.014, .028)):
            toe = x + forward
            points, faces = _sweep([
                (toe - .005, y + lateral, .013, .0023, .0026),
                (toe, y + lateral, .0115, .0029, .0029),
                (toe + .0055, y + lateral, .008, .0020, .0016),
                (toe + .007, y + lateral, .0065, .0010, .0010),
            ], segments=12)
            _detail(bpy, rig, leg.name + ".paw", "Tapered claw", points, faces, claw)
        points, faces = _sweep([
            (x - .020, y, .004, .005, .0015), (x - .011, y, .0047, .015, .0041),
            (x + .004, y, .0048, .015, .0041), (x + .013, y, .0047, .008, .0025),
        ], segments=16)
        _detail(bpy, rig, leg.name + ".paw", "Metapodial pad", points, faces, pad)


def make_details(bpy, rig, surface, points):
    from mathutils.bvhtree import BVHTree

    eye, bsdf = _color_finish(bpy, "Hazel eye under corneal coat", (.055, .020, .011), .37)
    bsdf.inputs["IOR"].default_value = 1.382
    bsdf.inputs["Specular IOR Level"].default_value = .30
    bsdf.inputs["Coat Weight"].default_value = .13
    bsdf.inputs["Coat Roughness"].default_value = .30
    eyelid, _ = _color_finish(bpy, "Soft pigmentation around the eyelid", (.115, .052, .034), .74)
    skin = BVHTree.FromPolygons(points.tolist(), [tuple(face.vertices) for face in surface.data.polygons])
    for sign in (-1, 1):
        _eye(bpy, rig, skin, sign, eye, eyelid)
    _nose(bpy, rig)
    _paws(bpy, rig)
