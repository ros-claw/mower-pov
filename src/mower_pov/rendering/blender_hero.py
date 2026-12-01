"""Backyard surfaces for flat hero cases, using their recorded world polygons."""

import numpy as np

from .blender_scene import _fence, _foliage, material, mesh_object, tube


def _ccw(points):
    xy = np.asarray(points, dtype=float)
    x, y = xy.T
    twice_area = x @ np.roll(y, -1) - y @ np.roll(x, -1)
    return xy if twice_area > 0 else xy[::-1]


def _jointed(bpy, name, colors, dimensions, joint, stagger):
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
    return mat


def _flat_surface(bpy, name, xy, height, mat):
    return mesh_object(bpy, name, [(x, y, height) for x, y in xy],
                       [tuple(range(len(xy)))], mat)


def _planter(bpy, name, xy, grade, brick, stone, soil):
    """Build vertical courses and a filled top from a possibly concave footprint."""
    height = (.0, .183, .225)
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
    from mathutils.geometry import tessellate_polygon

    clusters = []
    # A triangle's inscribed circle gives a conservative distance to the bed edge.
    # Keep the leaves, including their breeze motion, inside that circle.
    for indices in tessellate_polygon([xy.tolist()]):
        triangle = xy[list(indices)]
        sides = np.linalg.norm(np.roll(triangle, -1, axis=0) - np.roll(triangle, -2, axis=0), axis=1)
        a, b = triangle[1:] - triangle[0]
        radius = abs(a[0] * b[1] - a[1] * b[0]) / sides.sum()
        if radius >= .12:
            x, y = np.average(triangle, axis=0, weights=sides)
            clusters.append(((x, y, top + .09), (.052, .047, .10), 70, (.025, .048)))
    return clusters


def _backyard(bpy, bundle, rng, ground, grade, leaves):
    """Give the low camera a yard horizon beyond the declared work area."""
    _fence(bpy, bundle, rng, open_north=False, outside_m=.54)
    world = bundle.resolved_config.world
    half_width, half_depth = world.width_m / 2, world.depth_m / 2
    x, y = half_width + 12., half_depth + 12.
    _flat_surface(bpy, "Continuing garden ground", ((-x, -y), (x, -y), (x, y), (-x, y)),
                  grade - .004, ground)
    bark = material(bpy, "Weathered garden tree bark", (.116, .082, .056),
                    surface_noise=(21, .38, .026), grain=(1.4, 1.4, .2))
    shrubs, crowns = [], []
    for axis, (cross, along) in enumerate(((half_width, half_depth), (half_depth, half_width))):
        for sign in (-1, 1):
            for local in np.linspace(-along * .88, along * .88, 15):
                position = np.empty(2)
                position[axis] = sign * (cross + .28)
                position[1 - axis] = local + rng.uniform(-.09, .09)
                scale = [0.27, .27, rng.uniform(.20, .38)]
                scale[axis] = .13
                shrubs.append(([*position, grade + scale[2] * .83], scale, 82, (.025, .059)))
            for local in np.linspace(-along * .8, along * .8, 4):
                position = np.empty(2)
                position[axis] = sign * (cross + rng.uniform(1.25, 1.90))
                position[1 - axis] = local + rng.uniform(-.32, .32)
                base = np.r_[position, grade - .01]
                tip = base + [rng.uniform(-.16, .16), rng.uniform(-.16, .16), rng.uniform(2.05, 3.14)]
                tube(bpy, "Orchard tree trunk", base, tip, .085, .023, bark, 8)
                for i in range(4):
                    angle = i * np.pi / 2 + rng.uniform(-.36, .36)
                    end = tip + [.41 * np.cos(angle), .41 * np.sin(angle), rng.uniform(.07, .36)]
                    tube(bpy, "Orchard branch", .28 * base + .72 * tip, end, .027, .006, bark, 7)
                    crowns.append((end, (.48, .48, .43), 142, (.036, .113)))
    return [_foliage(bpy, "Fenceline shrubs", rng, shrubs, leaves, .26),
            _foliage(bpy, "Backyard tree crowns", rng, crowns, leaves, .22)]


def make_hero_yard(bpy, bundle, regions, ground):
    grade = float(bundle.terrain.height_m[0, 0])
    rng = np.random.default_rng([bundle.resolved_config.seed, 151])
    turf = material(bpy, "Loam and basal turf", (.070, .092, .031),
                    surface_noise=(24, .27, .008))
    leaves = [material(bpy, name, color, .65, translucency=.22) for name, color in (
        ("Sunlit garden leaves", (.157, .225, .068)),
        ("Olive garden leaves", (.113, .180, .046)),
        ("Shaded garden leaves", (.066, .137, .035)))]
    patches = [(region["id"], _ccw(region["polygon_xy_m"]))
               for region in regions if region["kind"] == "paving"]
    if patches:
        concrete = _jointed(bpy, "Weathered concrete pavers",
                            ((.32, .30, .25), (.39, .366, .310), (.145, .128, .102)),
                            (.61, .46), .003, 0.)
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
              for region in regions if region["kind"] == "solid"]
    bed_plants = []
    if solids:
        brick = _jointed(bpy, "Terra-cotta garden brick",
                         ((.34, .140, .078), (.244, .084, .046), (.30, .258, .197)),
                         (.212, .061), .005, .5)
        stone = material(bpy, "Planter coping stone", (.237, .194, .147),
                         surface_noise=(63, .32, .006))
        mulch = material(bpy, "Dark planter soil", (.056, .034, .016),
                         surface_noise=(86, .37, .012))
        for name, xy in solids:
            height = _planter(bpy, name, xy, grade, brick, stone, mulch)
            bed_plants.extend(_planter_foliage(xy, grade + height))
    for region in regions:
        if region["kind"] == "grass":
            _flat_surface(bpy, region["id"], _ccw(region["polygon_xy_m"]), grade + .0003, turf)
    foliage = _backyard(bpy, bundle, rng, ground, grade, leaves)
    if bed_plants:
        foliage.append(_foliage(bpy, "Low planting inside masonry", rng, bed_plants, leaves, .14))
    return foliage
