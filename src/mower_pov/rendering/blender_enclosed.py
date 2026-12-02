"""Outdoor features for the enclosed-lawn film."""

import numpy as np

from .blender_scene import box, material, mesh_object, tube


def make_stone_edging(bpy, lawn, grade):
    """Put a flush, visible mowing boundary along the exterior of the turf."""
    edges = np.roll(lawn, -1, axis=0) - lawn
    outward = np.column_stack((edges[:, 1], -edges[:, 0])) / np.linalg.norm(edges, axis=1)[:, None]
    previous = np.roll(outward, 1, axis=0)
    miter = (outward + previous) / (1. + np.sum(previous * outward, axis=1)[:, None])
    count = len(lawn)
    faces = [(i, count + i, count + (i + 1) % count, (i + 1) % count) for i in range(count)]
    for name, rgb, inner, outer, roughness in (
            ("Shadow at the stone joint", (.054, .048, .036), 0., .013, .94),
            ("Honed granite edging", (.315, .295, .242), .013, .109, .88),
    ):
        mat = material(bpy, name, rgb, roughness, surface_noise=(182, .36, .002))
        xy = np.concatenate((lawn + inner * miter, lawn + outer * miter))
        mesh_object(bpy, name, [(*point, grade + .003) for point in xy], faces, mat)


def make_toy_truck(bpy, footprint, grade, body, trim):
    """Model a toy dump truck inside the rectangular registered solid."""
    x, y = footprint.mean(axis=0)
    length, width = np.ptp(footprint, axis=0)
    glass = material(bpy, "Smoked toy windshield", (.022, .054, .072), .31)
    tires = material(bpy, "Mud-scuffed soft toy rubber", (.037, .030, .022), .85,
                     surface_noise=(127, .38, .001))
    bucket = material(bpy, "Scratched polypropylene truck bed", (.032, .071, .152), .55,
                      surface_noise=(208, .21, .001))
    lamp = material(bpy, "Cream colored molded toy headlamps", (.72, .62, .37), .43)

    def part(name, center, size, surface, bevel=.004):
        dx, dy, z = center
        sx, sy, sz = size
        box(bpy, "Toy dump truck " + name, (x + dx * length, y + dy * width, grade + z),
            (sx * length, sy * width, sz), surface, bevel)

    part("chassis", (0, 0, .059), (.87, .64, .039), tires)
    part("cab", (-.234, 0, .111), (.377, .67, .109), trim, .010)
    part("front windshield", (-.420, 0, .138), (.017, .55, .036), glass)
    for side in (-1, 1):
        part("side window", (-.233, side * .337, .134), (.19, .027, .043), glass)
        part("headlamp", (-.427, side * .20, .093), (.035, .103, .023), lamp)
        part("blue bucket side", (.193, side * .304, .114), (.505, .078, .069), body)
    part("bed floor", (.193, 0, .086), (.526, .668, .028), bucket)
    for end in (-.046, .434):
        part("bucket bulkhead", (end, 0, .116), (.066, .679, .072), body)
    radius = min(.037, .129 * length)
    for offset in (-.314, .285):
        for side in (-1, 1):
            axle_x = x + offset * length
            outer = grade + radius
            start = (axle_x, y + side * .289 * width, outer)
            end = (axle_x, y + side * .460 * width, outer)
            tube(bpy, "Toy dump truck rubber wheel", start, end, radius, radius, tires, 18)
            hub = (axle_x, y + side * .484 * width, outer)
            tube(bpy, "Toy dump truck amber hub", end, hub, radius * .55, radius * .55, trim, 14)


def make_split_level_deck(bpy, lawn, grade):
    """Frame the east headland with a timber terrace outside the lawn."""
    max_x = lawn[:, 0].max()
    front, back = max_x + .76, max_x + 2.79
    left, right = lawn[:, 1].min() + .08, lawn[:, 1].max() + .55
    cedar = [material(bpy, label, color, .76, surface_noise=(19, .29, .003),
                      grain=(.17, 3.2, 1.1)) for label, color in (
        ("New cedar patio board", (.277, .156, .069)),
        ("Weather exposed deck board", (.232, .145, .082)),
        ("Dark end-grain deck timber", (.157, .090, .046)),
    )]
    box(bpy, "Cedar patio front fascia", (front + .027, (left + right) / 2, grade + .098),
        (.055, right - left, .185), cedar[2], .005)
    box(bpy, "Wide timber entrance step", (front - .125, (left + right) / 2, grade + .041),
        (.30, .97, .081), cedar[1], .007)
    for i, y in enumerate(np.arange(left + .063, right - .02, .130)):
        box(bpy, "Cedar patio floor board", ((front + back) / 2, y, grade + .184),
            (back - front, .124, .033), cedar[(i % 5) // 3], .003)
    for y in (left + .057, right - .057):
        for x in (front + .43, back - .08):
            box(bpy, "Deck rail square post", (x, y, grade + .58), (.088, .088, .82), cedar[2], .006)
        for z in (.51, .91):
            box(bpy, "Cedar deck rail", ((front + .43 + back - .08) / 2, y, grade + z),
                (back - front - .44, .073, .061), cedar[0], .008)
        for x in np.arange(front + .54, back - .18, .17):
            box(bpy, "Slim timber deck baluster", (x, y, grade + .715),
                (.025, .039, .36), cedar[1])
