"""Joinery and planting for the morning cottage. All dimensions are in metres."""

import numpy as np

from .blender_scene import box, material, mesh_object, tube


def timber(bpy, name, rgb, axis, roughness=.57):
    """Stretch two scales of fibres along the board, with gently bending grain."""
    grain = np.full(3, 1.)
    grain[axis] = .108
    mat = material(bpy, name, rgb, roughness, surface_noise=(72, .25, .0016), grain=tuple(grain))
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    fibres = nodes.get("Noise Texture")
    fibres.inputs["Distortion"].default_value = .67
    coarse = nodes.new("ShaderNodeTexNoise")
    coarse.inputs["Scale"].default_value = 12.
    coarse.inputs["Detail"].default_value = 2.
    coarse.inputs["Distortion"].default_value = 1.1
    links.new(nodes.get("Vector Math").outputs["Vector"], coarse.inputs["Vector"])
    mix = nodes.new("ShaderNodeMixRGB")
    mix.inputs[0].default_value = .32
    links.new(fibres.outputs["Fac"], mix.inputs[1])
    links.new(coarse.outputs["Fac"], mix.inputs[2])
    ramp = nodes.get("Color Ramp")
    ramp.color_ramp.elements[0].position = .327
    ramp.color_ramp.elements[1].position = .63
    links.new(mix.outputs[0], ramp.inputs[0])
    return mat


def cottage(bpy, root, wall, trim, roof, glass):
    """Extend the porch into a gabled building with working scales of joinery."""
    oak = timber(bpy, "Oiled oak lintels", (.238, .104, .036), 0)
    pine = timber(bpy, "Honey window boxes", (.33, .136, .051), 0)
    louver = timber(bpy, "Cypress painted louvres", (.043, .112, .081), 0)
    copper = material(bpy, "Weathering copper", (.453, .172, .071), .36, .79,
                      surface_noise=(54, .11, .0007))
    metal = material(bpy, "Patinated lamp frame", (.055, .041, .026), .34, .65)
    milk = material(bpy, "Frosted lamp glass", (.73, .562, .273), .36, .08)
    slate = material(bpy, "Dark overlapping slate", (.044, .065, .081), .69,
                     surface_noise=(29, .33, .003))
    panes = glass.node_tree.nodes.get("Principled BSDF")
    panes.inputs["Base Color"].default_value = (.013, .033, .036, 1.)
    panes.inputs["Metallic"].default_value = .56
    panes.inputs["Roughness"].default_value = .092

    def part(name, xyz, size, mat, bevel=.004):
        return box(bpy, name, xyz, size, mat, bevel, root)

    part("Cottage side walls", (0, 1.69, 1.19), (4.84, 3.14, 2.4), wall)
    # Each projecting lower lap casts a narrow shadow on the board below.
    slope = .448
    ridge = 2.46 + 2.46 * slope
    for z in np.arange(2.51, ridge, .15):
        span = min(4.88, 2 * (ridge - z + .071) / slope)
        row = part("Gable clapboard", (0., .052, z), (span, .13, .161), wall)
        row.rotation_euler.x = -.093
    for side in (-1, 1):
        length = 2.69 * np.hypot(1, slope)
        center = (side * 1.33, 1.50, ridge - slope * 1.33)
        pitch = side * np.arctan(slope)
        part("Pitched slate", center, (length, 3.86, .107), slate, .008).rotation_euler.y = pitch
        part("Sawn verge", (center[0], -.453, center[2] - .018),
             (length, .082, .164), trim, .005).rotation_euler.y = pitch
        part("Slate drip edge", (center[0], -.504, center[2] + .066),
             (length, .099, .031), roof).rotation_euler.y = pitch
        for x in (.68, 1.36, 2.12):
            part("Exposed oak rafter", (side * x, -.196, ridge - slope * x - .108),
                 (.084, .451, .14), oak)
        x = side * 2.68
        tube(bpy, "Half-round copper gutter", (x, -.45, 2.34), (x, 3.43, 2.34),
             .058, .058, copper, 16, root)
        drain = [(x, -.14, 2.34), (x, -.14, 2.19), (side * 2.386, -.14, 2.0),
                 (side * 2.386, -.14, .185), (side * 2.386, -.336, .09)]
        for a, b in zip(drain, drain[1:]):
            tube(bpy, "Copper downpipe", a, b, .041, .041, copper, 16, root)
        for z in (.32, 1., 1.92):
            x = side * 2.386
            tube(bpy, "Rainwater pipe clip", (x, -.14, z), (x, -.14, z + .026),
                 .048, .048, metal, 16, root)
    part("Gable vent trim", (0, -.031, 2.931), (.51, .094, .374), trim)
    part("Shadow in the attic vent", (0, -.087, 2.931), (.438, .029, .295), metal)
    for z in np.arange(2.81, 3.08, .049):
        part("Vent blade", (0, -.113, z), (.439, .062, .025), oak).rotation_euler.x = .36

    # Window boxes face the lawn. Painted shutters fit the wall to either side of the door.
    roots = []
    for x, sign in ((-1.55, -1), (1.76, 1)):
        part("Sash hood", (x, -.092, 1.956), (.944, .244, .066), trim, .009)
        part("Cedar window planter", (x, -.222, 1.055), (.893, .277, .184), pine)
        part("Rebated planter rim", (x, -.223, 1.14), (.929, .321, .047), oak)
        for dx in (-.31, .31):
            part("Copper flowerbox strap", (x + dx, -.365, 1.052), (.026, .015, .19), copper)
            part("Oak box support", (x + dx, -.142, .928), (.046, .286, .071), oak)
        roots.extend((x + dx, -.249, 1.162) for dx in np.linspace(-.344, .344, 6))
        for side in (-1, 1):
            width = .21 if x < 0 else .111
            sx = x + side * (.425 + width / 2)
            part("Cypress shutter", (sx, -.034, 1.551), (width, .057, .762), louver)
            for z in np.arange(1.244, 1.901, .074):
                part("Tilted shutter louvre", (sx, -.072, z),
                     (width * .85, .036, .063), louver, .001).rotation_euler.x = -.42

    part("Door lintel", (.31, -.084, 2.259), (1.91, .226, .116), oak)
    part("Copper hood over the doors", (.31, -.183, 2.339), (2.06, .424, .042),
         copper).rotation_euler.x = .205
    for x in (-.075, .695):
        for dx in (-.268, .268):
            part("Panel bead", (x + dx, -.093, .588), (.031, .026, .602), oak)
        for z in (.3, .871):
            part("Panel bead return", (x, -.092, z), (.54, .026, .033), oak)
    x = -.878
    part("Porch light bracket", (x, -.098, 1.692), (.076, .23, .071), metal)
    part("Pressed lamp cap", (x, -.215, 1.699), (.201, .20, .036), copper)
    part("Amber porch glass", (x, -.215, 1.569), (.141, .141, .232), milk)
    part("Lantern foot", (x, -.215, 1.449), (.16, .161, .028), metal)
    for dx in (-.07, .07):
        part("Lantern cage", (x + dx, -.284, 1.57), (.013, .012, .24), metal)
    # Map the local planting locations through the cottage's quarter turn.
    return [(root.location.x + y, root.location.y - x, root.location.z + z) for x, y, z in roots]


def cedar_planter(bpy, xy, grade, mulch):
    """Rebated slats and embedded fasteners within the registered rectangular box."""
    origin = xy.mean(axis=0)
    width, depth = np.ptp(xy, axis=0)
    head = material(bpy, "Oxidised bronze screw heads", (.099, .061, .031), .36, .59)
    material_set = [[timber(bpy, f"Oiled garden cedar {axis}-{i}", color, axis)
                     for i, color in enumerate(((.279, .103, .048), (.202, .079, .035),
                                                (.332, .156, .065)))] for axis in (0, 1)]
    box(bpy, "Planter filled with soil", (*origin, grade + .146),
        (width - .046, depth - .046, .292), mulch, .003)
    for axis in (0, 1):
        normal = np.eye(2)[1 - axis]
        along = np.eye(2)[axis]
        length, span = (width, depth) if axis == 0 else (depth, width)
        for side in (-1, 1):
            for i, (height, thick) in enumerate(((.042, .084), (.126, .083), (.210, .083), (.272, .040))):
                cap = i == 3
                inset = 0. if cap else .003
                size = .033 if cap else .025
                offset = span / 2 - size / 2 - inset
                center = origin + (side * offset) * normal
                section = normal * size + along * (length - 2 * (inset + size * axis))
                z = grade + height
                board = material_set[axis][2 if cap else (i + axis) % 2]
                box(bpy, "Rounded cedar wall slat", (*center, z), (*section, thick), board, .0025)
                if cap:
                    continue
                for end in (-1, 1):
                    p = origin + end * (length / 2 - .048) * along + side * (span / 2 - .004) * normal
                    tube(bpy, "Recessed planter screw", (*p, z), (*(p + side * .002 * normal), z),
                         .0052, .0043, head, 12)
    return .292
