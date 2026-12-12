"""Backyard surfaces for flat hero cases, using their recorded world polygons."""

import numpy as np

from .blender_house import assets_for_house
from .blender_scene import _flowers, _foliage, box, material, mesh_object, tube


def _ccw(points):
    xy = np.asarray(points, dtype=float)
    x, y = xy.T
    twice_area = x @ np.roll(y, -1) - y @ np.roll(x, -1)
    return xy if twice_area > 0 else xy[::-1]


def _jointed(bpy, name, colors, dimensions, joint, stagger, finish=None):
    """Show grooves in the shading without changing the physical surface."""
    mat = material(bpy, name, colors[0], .83)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    coords = nodes.new("ShaderNodeTexCoord")
    bricks = nodes.new("ShaderNodeTexBrick")
    bricks.offset = stagger
    for key, value in zip(("Color1", "Color2", "Mortar"), colors):
        bricks.inputs[key].default_value = (*value, 1.)
    bricks.inputs["Scale"].default_value = 1.
    bricks.inputs["Brick Width"].default_value, bricks.inputs["Row Height"].default_value = dimensions
    bricks.inputs["Mortar Size"].default_value = joint
    bricks.inputs["Mortar Smooth"].default_value = joint * .35
    links.new(coords.outputs["UV"], bricks.inputs["Vector"])

    pores = nodes.new("ShaderNodeTexNoise")
    pores.inputs["Scale"].default_value = 174.
    pores.inputs["Roughness"].default_value = .72
    links.new(coords.outputs["Object"], pores.inputs["Vector"])
    color = nodes.new("ShaderNodeMixRGB")
    color.blend_type = "MULTIPLY"
    color.inputs[0].default_value = .24
    links.new(bricks.outputs["Color"], color.inputs[1])
    links.new(pores.outputs["Fac"], color.inputs[2])

    grooves = nodes.new("ShaderNodeBump")
    grooves.invert = True
    grooves.inputs["Strength"].default_value = .55
    grooves.inputs["Distance"].default_value = joint * .7
    links.new(bricks.outputs["Fac"], grooves.inputs["Height"])
    texture = nodes.new("ShaderNodeBump")
    texture.inputs["Strength"].default_value = .24
    texture.inputs["Distance"].default_value = .002
    links.new(pores.outputs["Fac"], texture.inputs["Height"])
    links.new(grooves.outputs["Normal"], texture.inputs["Normal"])
    bsdf = nodes.get("Principled BSDF")
    links.new(color.outputs[0], bsdf.inputs["Base Color"])
    links.new(texture.outputs["Normal"], bsdf.inputs["Normal"])
    if finish is not None:
        mapping = nodes.new("ShaderNodeVectorMath")
        mapping.operation = "SCALE"
        mapping.inputs["Scale"].default_value = 1 / finish["tile_m"]
        links.new(coords.outputs["UV"], mapping.inputs[0])
        for channel, slot in (("base_color", "Base Color"), ("roughness", "Roughness"),
                              ("normal", "Normal")):
            data = finish["channels"][channel]
            image = nodes.new("ShaderNodeTexImage")
            image.image = bpy.data.images.load(str(data["path"]), check_existing=True)
            image.image.colorspace_settings.name = data["colorspace"]
            links.new(mapping.outputs[0], image.inputs["Vector"])
            if channel == "base_color":
                tint = nodes.new("ShaderNodeMixRGB")
                tint.blend_type = "MULTIPLY"
                tint.inputs[0].default_value = .66
                links.new(color.outputs[0], tint.inputs[1])
                links.new(image.outputs["Color"], tint.inputs[2])
                links.new(tint.outputs[0], bsdf.inputs[slot])
            elif channel == "normal":
                normal = nodes.new("ShaderNodeNormalMap")
                normal.inputs["Strength"].default_value = .32
                links.new(image.outputs["Color"], normal.inputs["Color"])
                links.new(normal.outputs["Normal"], grooves.inputs["Normal"])
            else:
                links.new(image.outputs["Color"], bsdf.inputs[slot])
    return mat


def _flat_surface(bpy, name, xy, height, mat):
    return mesh_object(bpy, name, [(x, y, height) for x, y in xy],
                       [tuple(range(len(xy)))], mat)


def _planter(bpy, name, xy, grade, brick, stone, soil):
    """Build vertical courses and a filled top from a possibly concave footprint."""
    height = (.0, .253, .292)
    count = len(xy)
    vertices = [(x, y, grade + z) for z in height for x, y in xy]
    faces, wall_uv = [], []
    edge_lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    distance = np.r_[.013, .013 + np.cumsum(edge_lengths)]
    for level, (low, high) in enumerate(zip(height, height[1:])):
        for i in range(count):
            j = (i + 1) % count
            faces.append((level * count + i, level * count + j,
                          (level + 1) * count + j, (level + 1) * count + i))
            wall_uv.append(((distance[i], low), (distance[i + 1], low),
                            (distance[i + 1], high), (distance[i], high)))
    faces.append(tuple(range(2 * count, 3 * count)))
    obj = mesh_object(bpy, name, vertices, faces, brick)
    obj.data.materials.append(stone)
    obj.data.materials.append(soil)
    uv = obj.data.uv_layers.new(name="Masonry courses")
    for face, coords in zip(obj.data.polygons, wall_uv):
        face.material_index = int(face.index >= count)
        for index, point in zip(face.loop_indices, coords):
            uv.uv[index].vector = point
    obj.data.polygons[-1].material_index = 2
    return height[-1]


def _planter_foliage(xy, top):
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon

    clusters, flowers = [], []
    # A triangle's inscribed circle gives a conservative distance to the bed edge.
    # Keep the leaves, including their breeze motion, inside that circle.
    local = [Vector((x, y)) for x, y in xy]
    by_coordinate = {tuple(vector): i for i, vector in enumerate(local)}
    for face in tessellate_polygon([local]):
        indices = [vertex if isinstance(vertex, int) else by_coordinate[tuple(vertex)]
                   for vertex in face]
        triangle = xy[indices]
        sides = np.linalg.norm(np.roll(triangle, -1, axis=0) - np.roll(triangle, -2, axis=0), axis=1)
        a, b = triangle[1:] - triangle[0]
        radius = abs(a[0] * b[1] - a[1] * b[0]) / sides.sum()
        if radius >= .086:
            x, y = np.average(triangle, axis=0, weights=sides)
            spread = radius * .39
            clusters.append(((x, y, top + .108), (spread, spread, .139), 130, (.026, spread)))
            for k, theta in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
                root = (x + np.cos(theta) * spread * .66,
                        y + np.sin(theta) * spread * .66, top)
                flowers.append((root, .19 + k * .011, "salvia" if k % 3 else "daisy"))
    return clusters, flowers


def hose_centerline(regions):
    """Decode numbered hose span rectangles with square ends and radii in millimeters."""
    spans = []
    radii = set()
    for name, polygon in sorted(regions, key=lambda region: region[0]):
        radius = .012 if name == "hose-obstacle" else int(name.rsplit("-r", 1)[1]) / 1000
        radii.add(radius)
        xy = np.asarray(polygon)
        edges = np.roll(xy, -1, axis=0) - xy
        widths = np.linalg.norm(edges, axis=1)
        end_faces = np.argsort(widths)[:2]
        feet = xy[end_faces] + .5 * edges[end_faces]
        direction = feet[1] - feet[0]
        padding = .5 * widths[end_faces[0]]
        offset = direction / np.linalg.norm(direction) * padding
        spans.append(np.asarray([feet[0] + offset, feet[1] - offset]))
    if len(radii) != 1:
        raise ValueError("Numbered hose spans must share one visual radius")
    if len(spans) > 1 and np.min(np.linalg.norm(spans[1] - spans[0][0], axis=1)) < 1e-5:
        spans[0] = spans[0][::-1]
    path = list(spans[0])
    for span in spans[1:]:
        close = np.argmin(np.linalg.norm(span - path[-1], axis=1))
        if np.linalg.norm(span[close] - path[-1]) >= 1e-5:
            raise ValueError("Numbered hose spans do not join")
        path.append(span[1 - close])
    return np.asarray(path), radii.pop()


def _hose(bpy, rows, grade):
    from .blender_life import _ring_curve

    xy, radius = hose_centerline(rows)
    spans = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    distance = np.r_[0., np.cumsum(spans)]
    sample = np.sort(np.r_[distance, np.linspace(0., distance[-1], 49)[1:-1]])
    section = np.minimum(sample, distance[-1] - sample)
    # The ends sit near the soil. The light, unpressurized spans rest higher on the turf.
    support = .007 + .031 * (1 - np.exp(-section / .063))
    center = np.column_stack((np.interp(sample, distance, xy[:, 0]),
                              np.interp(sample, distance, xy[:, 1]),
                              grade + radius + support))
    rubber = material(bpy, "Deep teal reinforced hose rubber", (.025, .099, .094), .38,
                      surface_noise=(310, .21, .0004))
    stripe = material(bpy, "Thin warm hose tracer", (.69, .403, .084), .39)
    brass = material(bpy, "Worn brass hose connector", (.37, .213, .055), .36, .67)
    obj = _ring_curve(bpy, "Numbered hose span sheath", [center], radius, rubber)
    obj.data.use_fill_caps = True
    _ring_curve(bpy, "Yellow hose tracer stripe",
                [center + [0, 0, radius * .96]], radius * .13, stripe)
    for i, j in ((0, np.searchsorted(sample, .055)),
                 (-1, np.searchsorted(sample, sample[-1] - .055))):
        axis = center[j] - center[i]
        axis /= np.linalg.norm(axis)
        tube(bpy, "Brass hose end", center[i], center[i] + .039 * axis, radius * 1.18,
             radius * 1.18, brass, 16)


def _toy_obstacle(bpy, name, xy, grade, body, trim):
    # Keep the full footprint of each fixture, including both H05 passage faces.
    top = .245 if name.startswith("toy-gap") else .17
    vertices = [(x, y, grade + z) for z in (.0, top - .035, top) for x, y in xy]
    count = len(xy)
    faces = [(row * count + i, row * count + (i + 1) % count,
              (row + 1) * count + (i + 1) % count, (row + 1) * count + i)
             for row in range(2) for i in range(count)]
    faces.append(tuple(range(2 * count, 3 * count)))
    obj = mesh_object(bpy, name, vertices, faces, body)
    obj.data.materials.append(trim)
    for face in obj.data.polygons[count:2 * count]:
        face.material_index = 1
    if count != 4:
        return
    edges = np.roll(xy, -1, axis=0) - xy
    spans = np.linalg.norm(edges, axis=1)
    principal = int(np.argmax(spans))
    along = edges[principal] / spans[principal]
    length, width = spans[principal], spans[(principal + 1) % 4]
    yaw = np.arctan2(along[1], along[0])
    for offset in (-.27, 0., .27):
        center = xy.mean(axis=0) + offset * length * along
        rib = box(bpy, "Rounded molded fixture tread", (*center, grade + top + .008),
                  (.112 * length, .71 * width, .024), body, .009)
        rib.rotation_euler.z = yaw


def make_hero_yard(bpy, bundle, regions, ground, *, expected_digest=None, morning=False):
    from .blender_enclosed import make_angled_flower_beds, make_split_level_deck, make_stone_edging, make_toy_truck
    from .blender_hero_garden import make_garden_edges

    enclosed = next((_ccw(region["polygon_xy_m"]) for region in regions
                     if region["kind"] == "grass" and region["id"] == "enclosed-lawn"), None)
    grade = float(bundle.terrain.height_m[0, 0])
    rng = np.random.default_rng([bundle.resolved_config.seed, 151])
    base_green = (.034, .083, .028) if morning else (.105, .160, .038)
    turf = material(bpy, "Loam and basal turf", base_green, .91,
                    surface_noise=(96, .38, .006))
    leaves = [material(bpy, name, color, .64, translucency=.31) for name, color in (
        ("Sunlit garden leaves", (.238, .348, .058)),
        ("Olive garden leaves", (.133, .252, .047)),
        ("Shaded garden leaves", (.061, .157, .041)),
        ("Golden new leaves", (.274, .315, .069)))]
    if morning:
        leaves = [material(bpy, f"Garden green {i}", color, .51, translucency=.34)
                  for i, color in enumerate(((.08, .196, .048), (.026, .102, .035),
                                             (.052, .142, .045), (.176, .272, .050)))]
    assets, digest = assets_for_house()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Hero texture catalog changed after render preflight")
    concrete = _jointed(bpy, "Weathered honey-limestone pavers",
                        ((.57, .416, .261), (.75, .58, .395), (.19, .145, .105)),
                        (.51, .39), .003, 0., assets["concrete_floor_worn_001"])
    patches = [(region["id"], _ccw(region["polygon_xy_m"]))
               for region in regions if region["kind"] == "paving"]
    if patches:
        # Give abutting polygons the same joint grid, including in rotated layouts.
        origin = patches[0][1][0]
        edge = patches[0][1][1] - origin
        u = edge / np.linalg.norm(edge)
        basis = np.column_stack((u, (-u[1], u[0])))
        for name, xy in patches:
            obj = _flat_surface(bpy, name, xy, grade + .0015, concrete)
            uv = obj.data.uv_layers.new(name="Concrete paver joints")
            for index, point in enumerate((xy - origin) @ basis + [.057, .093]):
                uv.uv[index].vector = point
    solids = [(region["id"], _ccw(region["polygon_xy_m"]))
              for region in regions if region["kind"] == "solid" and region["id"] != "u04-dock-back"]
    bed_plants, bed_blooms, hose = [], [], []
    if solids:
        brick = _jointed(bpy, "Russet garden masonry",
                         ((.39, .150, .079), (.249, .089, .047), (.29, .260, .217)),
                         (.207, .058), .0032, .5, assets["red_brick"])
        stone = material(bpy, "Planter coping stone", (.348, .270, .186),
                         surface_noise=(64, .41, .013))
        mulch = material(bpy, "Dark planter soil", (.056, .034, .016),
                         surface_noise=(86, .37, .012))
        blue = material(bpy, "Satin blue outdoor play fixture", (.034, .155, .328), .38,
                        surface_noise=(110, .31, .003))
        ochre = material(bpy, "Ochre molded fixture trim", (.57, .292, .061), .38,
                         surface_noise=(105, .24, .003))
        if enclosed is not None:
            cedar = _jointed(bpy, "Oil-stained raised planter cedar",
                             ((.312, .145, .066), (.239, .108, .047), (.068, .046, .025)),
                             (.49, .078), .0019, .35)
        for name, xy in solids:
            if name == "hose-obstacle" or (
                name.startswith("hose-") and name.rsplit("-r", 1)[-1].isdigit()
            ):
                hose.append((name, xy))
            elif enclosed is not None and name == "toy-blue-truck":
                make_toy_truck(bpy, xy, grade, blue, ochre)
            elif name.startswith("toy"):
                _toy_obstacle(bpy, name, xy, grade, blue, ochre)
            else:
                wall = cedar if enclosed is not None and name == "brick-raised-planter-island" else brick
                if morning and enclosed is not None and name == "brick-raised-planter-island":
                    from .blender_morning import cedar_planter

                    height = cedar_planter(bpy, xy, grade, mulch)
                    center = xy.mean(axis=0)
                    bed_plants.append(((*center, grade + height + .081), (.118, .074, .103), 132, (.021, .049)))
                    for i in range(9):
                        bed_blooms.append(((*center, grade + height), rng.uniform(.16, .27), "cosmos"))
                else:
                    height = _planter(bpy, name, xy, grade, wall, stone, mulch)
                plants, flowers = _planter_foliage(xy, grade + height)
                bed_plants.extend(plants)
                bed_blooms.extend(flowers)
        if hose:
            _hose(bpy, hose, grade)
    for region in regions:
        if region["kind"] == "grass":
            _flat_surface(bpy, region["id"], _ccw(region["polygon_xy_m"]), grade + .0003, turf)
    outline = np.asarray([point for region in regions
                          for point in region["polygon_xy_m"]])
    low, high = outline.min(axis=0), outline.max(axis=0)
    if enclosed is not None:
        # Place the cottage against the deck. The plantings sit in the paved
        # yard around the registered lawn, leaving the mowing area clear.
        low = enclosed.min(axis=0) - [.50, .65]
        high = enclosed.max(axis=0) + [.30, .56]

    def slab(name, xy, height, mat):
        return _flat_surface(bpy, name, xy, height, mat)

    foliage = make_garden_edges(bpy, (low[0], high[0], low[1], high[1]), grade,
                                rng, leaves, assets, ground, concrete, slab, morning=morning)
    if enclosed is not None:
        segmented = len(enclosed) > 4
        make_stone_edging(bpy, enclosed, grade, segmented=segmented)
        make_split_level_deck(bpy, enclosed, grade, morning=morning)
        if segmented:
            pockets = [] if morning else None
            corner_flowers = make_angled_flower_beds(bpy, enclosed, grade, rng, groundcover=pockets)
            if pockets:
                foliage.append(_foliage(bpy, "Corner foliage", rng, pockets, leaves, .23))
            if corner_flowers is not None:
                foliage.append(corner_flowers)
    if bed_plants:
        foliage.append(_foliage(bpy, "Low planting inside masonry", rng, bed_plants, leaves, .14))
        foliage.append(_flowers(bpy, rng, bed_blooms))
    return foliage
