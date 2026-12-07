"""Stable regional guides and short Cycles strands bound to the deforming dog skin."""

from hashlib import sha256

import numpy as np


_GROOM_UV = "Dog grooming rest atlas"
# Coat, neck and chest, ears, face, legs and tail have distinct length and grain.
_REGIONS = (
    ((-.90, .00, -.28), .0050, 1.00, 96),
    ((-.22, .00, -.91), .0074, 1.28, 56),
    ((-.10, .00, -.97), .0038, .76, 52),
    (( .91, .00, -.18), .0018, 1.02, 64),
    ((-.10, .00, -.99), .0035, .84, 60),
    ((-.92, .00,  .28), .0074, .90, 28),
)


def _region(points):
    x, y, z = points.T
    region = np.zeros(len(points), dtype=np.int8)
    region[(x > .115) & (x < .303) & (z > .232) & (z < .471)] = 1
    region[(z < .224) | ((z < .28) & (np.abs(y) > .065))] = 4
    region[x > .299] = 3
    region[(np.abs(y) > .075) & (z > .438) & (x > .208) & (x < .310)] = 2
    region[x < -.294] = 5
    return region


def _uv_atlas(surface):
    """Give each rest face a nonoverlapping, deterministic UV chart."""
    mesh = surface.data
    sizes = np.empty(len(mesh.polygons), dtype="i")
    mesh.polygons.foreach_get("loop_total", sizes)
    face = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    angles = (np.arange(len(face)) - starts[face]) * (2. * np.pi / sizes[face])
    side = int(np.ceil(np.sqrt(len(sizes))))
    tile = np.column_stack((face % side, face // side))
    uv = (tile + .5 + .40 * np.column_stack((np.cos(angles), np.sin(angles)))) / side
    mesh.uv_layers.new(name=_GROOM_UV).uv.foreach_set("vector", uv.astype("f").ravel())
    surface.add_rest_position_attribute = True
    return uv


def _guides(roots, normals, region, rng):
    directions = np.empty_like(roots)
    lengths = np.zeros(len(roots))
    guides = np.zeros(len(roots), dtype=bool)
    for group, (flow, length, _, count) in enumerate(_REGIONS):
        selected = np.flatnonzero(region == group)
        if not len(selected):
            continue
        guide = rng.choice(selected, min(count, len(selected)), replace=False)
        guides[guide] = True
        x, y, z = roots[guide].T
        guide_flow = np.tile(flow, (len(guide), 1))
        guide_flow[:, 1] += .12 * np.sin(31 * x - 27 * z) + .13 * np.sign(y)
        guide_flow[:, 2] += .14 * np.sin(35 * x + 11 * y)
        guide_length = length * (.88 + .29 * rng.random(len(guide)))
        for block in np.array_split(selected, max(1, (len(selected) + 2047) // 2048)):
            offset = roots[block, None, :] - roots[guide][None, :, :]
            distances = np.einsum("ijk,ijk->ij", offset, offset)
            k = min(3, len(guide))
            near = np.argpartition(distances, k - 1, axis=1)[:, :k]
            weight = 1. / np.maximum(np.take_along_axis(distances, near, axis=1), 1e-8)
            weight /= weight.sum(axis=1, keepdims=True)
            directions[block] = np.einsum("ij,ijk->ik", weight, guide_flow[near])
            lengths[block] = np.einsum("ij,ij->i", weight, guide_length[near])

    directions += rng.normal(0., .105, directions.shape)
    directions -= np.einsum("ij,ij->i", directions, normals)[:, None] * normals
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    lengths *= rng.uniform(.61, 1.42, len(roots))
    return directions, lengths, guides


def _hair_material(bpy):
    mat = bpy.data.materials.new("Short hound coat · melanin and shade")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    hair = nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.parametrization = "COLOR"
    hair.inputs["Roughness"].default_value = .61
    hair.inputs["Radial Roughness"].default_value = .67
    hair.inputs["Coat"].default_value = .0
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = "groom_pigment"
    links.new(attribute.outputs["Color"], hair.inputs["Color"])
    links.new(attribute.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = .84
    bsdf.inputs["Specular IOR Level"].default_value = .13
    scatter = nodes.new("ShaderNodeMixShader")
    scatter.inputs[0].default_value = .24
    links.new(bsdf.outputs[0], scatter.inputs[1])
    links.new(hair.outputs[0], scatter.inputs[2])
    links.new(scatter.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return mat


def _deform_with_skin(bpy, groom):
    tree = bpy.data.node_groups.new("Dog hair roots follow the skinned rest atlas", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    entry = tree.nodes.new("NodeGroupInput")
    deform = tree.nodes.new("GeometryNodeDeformCurvesOnSurface")
    result = tree.nodes.new("NodeGroupOutput")
    tree.links.new(entry.outputs["Geometry"], deform.inputs["Curves"])
    tree.links.new(deform.outputs["Curves"], result.inputs["Geometry"])
    modifier = groom.modifiers.new("Bind strands to evaluated dog skin", "NODES")
    modifier.node_group = tree


def make_groom(bpy, surface, rig, points, colors, seed):
    rng = np.random.default_rng([seed, 613])
    chart = _uv_atlas(surface)
    mesh = surface.data
    mesh.calc_loop_triangles()
    indices = np.asarray([tuple(t.vertices) for t in mesh.loop_triangles])
    loops = np.asarray([tuple(t.loops) for t in mesh.loop_triangles])
    triangles = points[indices]
    centers = triangles.mean(axis=1)
    x, y, z = centers.T
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1)
    eyes = (((x - .330) / .014) ** 2 + ((z - .510) / .009) ** 2 < 1.) & (np.abs(y) > .044)
    lips = (x > .352) & (z < .451 + .12 * (x - .352)) & (np.abs(y) > .023)
    eligible = (z > .023) & (x < .445) & ~eyes & ~lips & (area > 1e-12)
    density = np.asarray([data[2] for data in _REGIONS])[_region(centers)]
    probability = area * density * eligible
    count = 56_000
    choice = rng.choice(len(indices), count, p=probability / probability.sum())
    uv = rng.random((count, 2))
    uv = np.where(uv.sum(axis=1, keepdims=True) > 1., 1. - uv, uv)
    factors = np.column_stack((1. - uv.sum(axis=1), uv))
    triangle_ids = indices[choice]
    roots = np.einsum("ij,ijk->ik", factors, points[triangle_ids])
    coordinates = np.einsum("ij,ijk->ik", factors, chart[loops[choice]])
    vertex_normals = np.empty((len(points), 3), dtype="f")
    mesh.vertices.foreach_get("normal", vertex_normals.ravel())
    normals = np.einsum("ij,ijk->ik", factors, vertex_normals[triangle_ids])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    region = _region(roots)
    direction, length, guides = _guides(roots, normals, region, rng)
    span = np.linspace(0., 1., 5)
    rise = .24 * span + .10 * np.sin(np.pi * span)
    strand = roots[:, None, :] + length[:, None, None] * (
        direction[:, None, :] * span[None, :, None] + normals[:, None, :] * rise[None, :, None])
    radius = rng.uniform(.000058, .000103, count)[:, None] * np.array([1., .86, .61, .35, .08])
    pigment = np.einsum("ij,ijk->ik", factors, colors[triangle_ids])
    pigment *= rng.uniform(.57, 1.07, (count, 1))
    pigment = np.column_stack((np.minimum(pigment, .94), np.ones(count)))

    curves = bpy.data.hair_curves.new("Dog coat interpolated over regional guides")
    curves.add_curves([5] * count)
    curves.attributes["position"].data.foreach_set("vector", strand.astype("f").ravel())
    for name, kind, domain, prop, data in (
        ("surface_uv_coordinate", "FLOAT2", "CURVE", "vector", coordinates.astype("f")),
        ("radius", "FLOAT", "POINT", "value", radius.astype("f")),
        ("groom_guide", "BOOLEAN", "CURVE", "value", guides),
        ("groom_region", "INT", "CURVE", "value", region.astype("i")),
        ("groom_pigment", "FLOAT_COLOR", "CURVE", "color", pigment.astype("f")),
    ):
        curves.attributes.new(name, kind, domain).data.foreach_set(prop, data.ravel())
    curves.materials.append(_hair_material(bpy))
    curves.surface, curves.surface_uv_map = surface, _GROOM_UV
    groom = bpy.data.objects.new("Hound short coat · surface-bound curves", curves)
    bpy.context.scene.collection.objects.link(groom)
    groom.parent = rig
    digest = sha256()
    for data in (triangle_ids.astype("<i4"), factors.astype("<f4"), chart.astype("<f4"), guides):
        digest.update(data.tobytes())
    groom["binding_sha256"] = digest.hexdigest()
    _deform_with_skin(bpy, groom)
    return groom
