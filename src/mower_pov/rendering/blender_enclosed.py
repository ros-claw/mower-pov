"""Outdoor features for the enclosed-lawn film."""

import numpy as np

from .blender_scene import _flowers, box, material, mesh_object, tube


def make_stone_edging(bpy, lawn, grade, *, segmented=False):
    """Put a flush, visible mowing boundary along the exterior of the turf."""
    edges = np.roll(lawn, -1, axis=0) - lawn
    outward = np.column_stack((edges[:, 1], -edges[:, 0])) / np.linalg.norm(edges, axis=1)[:, None]
    previous = np.roll(outward, 1, axis=0)
    miter = (outward + previous) / (1. + np.sum(previous * outward, axis=1)[:, None])
    count = len(lawn)
    faces = [(i, count + i, count + (i + 1) % count, (i + 1) % count) for i in range(count)]
    layers = [("Shadow at the stone joint", (.054, .048, .036),
               0., .146 if segmented else .013, .94)]
    if not segmented:
        layers.append(("Honed granite edging", (.315, .295, .242), .013, .109, .88))
    for name, rgb, inner, outer, roughness in layers:
        mat = material(bpy, name, rgb, roughness, surface_noise=(182, .36, .002))
        xy = np.concatenate((lawn + inner * miter, lawn + outer * miter))
        mesh_object(bpy, name, [(*point, grade + (.002 if segmented else .003)) for point in xy], faces, mat)
    if segmented:
        _lay_limestone(bpy, lawn + .009 * miter, lawn + .140 * miter, grade)


def _lay_limestone(bpy, inner, outer, grade):
    """Cut physical tile joints and miters into the flush mowing strip."""
    tiles = ([], [])
    for i, start in enumerate(inner):
        j = (i + 1) % len(inner)
        span = np.linalg.norm(inner[j] - start)
        count = max(1, int(np.ceil(span / .41)))
        joint = min(.008 / span, .15 / count)
        for index in range(count):
            left = index / count + joint * (.5 if index == 0 else 1.)
            right = (index + 1) / count - joint * (.5 if index == count - 1 else 1.)
            corners = (start + left * (inner[j] - start),
                       outer[i] + left * (outer[j] - outer[i]),
                       outer[i] + right * (outer[j] - outer[i]),
                       start + right * (inner[j] - start))
            tiles[int((index + 2 * i) % 5 in (0, 2))].extend(corners)
    for points, (name, rgb) in zip(tiles, (
            ("Pale limestone mowing stones", (.52, .455, .343)),
            ("Fossil-gray limestone mowing stones", (.34, .316, .273)),
    ), strict=True):
        faces = [tuple(range(i, i + 4)) for i in range(0, len(points), 4)]
        stone = material(bpy, name, rgb, .86, surface_noise=(146, .40, .0023))
        mesh_object(bpy, name, [(*point, grade + .0035) for point in points], faces, stone)


def make_angled_flower_beds(bpy, lawn, grade, rng, *, groundcover=None):
    """Mark the oblique sides with planted pockets on the paving side."""
    coping = material(bpy, "Pale weathered sandstone", (.49, .356, .209), .84,
                      surface_noise=(76, .34, .006))
    mulch = material(bpy, "Bark between the corner flowers", (.074, .042, .021), .88,
                     surface_noise=(84, .40, .016))
    theta = np.linspace(0., -2 * np.pi, 12, endpoint=False)
    roots = []
    for i, (start, end) in enumerate(zip(lawn, np.roll(lawn, -1, axis=0), strict=True)):
        direction = end - start
        length = np.linalg.norm(direction)
        tangent = direction / length
        if np.min(abs(tangent)) < .32:
            continue
        outside = np.array((tangent[1], -tangent[0]))
        center = (start + end) * .5 + .62 * outside
        half_length = min(.38, .49 * length)
        ring = np.cos(theta)[:, None] * half_length * tangent + np.sin(theta)[:, None] * .228 * outside
        rims = np.concatenate((center + ring, center + ring, center + .84 * ring))
        count = len(ring)
        wall = [(j, (j+1)%count, count+(j+1)%count, count+j) for j in range(count)]
        cap = [(count+j, count+(j+1)%count, 2*count+(j+1)%count, 2*count+j)
               for j in range(count)]
        heights = [grade + z for z in (.006, .108, .108) for _ in ring]
        mesh_object(bpy, f"Diagonal flower bed {i + 1} sandstone coping",
                    [(*xy, z) for xy, z in zip(rims, heights, strict=True)], wall + cap, coping)
        mesh_object(bpy, f"Diagonal flower bed {i + 1} mulch",
                    [(*xy, grade + .091) for xy in center + .84 * ring],
                    [tuple(range(count))], mulch)
        if groundcover is not None:
            for offset in (-.54, 0., .54):
                base = center + tangent * offset * half_length
                groundcover.append(((*base, grade + .184), (.145, .142, .117), 145, (.024, .066)))
            for _ in range(14):
                base = center + tangent * rng.uniform(-.59, .59) * half_length + outside * rng.uniform(-.078, .078)
                roots.append(((*base, grade + .092), rng.uniform(.22, .413), "cosmos"))
        for j in range(13):
            root = center + tangent * rng.uniform(-.60, .60) * half_length + outside * rng.uniform(-.10, .10)
            species = "daisy" if (i + j//3) % 3 else "salvia"
            height = rng.uniform(.18, .39) if species == "daisy" else rng.uniform(.32, .53)
            roots.append(((*root, grade + .092), height, species))
    return _flowers(bpy, rng, roots) if roots else None


def make_toy_truck(bpy, footprint, grade, body, trim, parent=None):
    """Model a toy dump truck inside the rectangular registered solid."""
    x, y = footprint.mean(axis=0)
    length, width = np.ptp(footprint, axis=0)
    glass = material(bpy, "Smoked toy windshield", (.022, .054, .072), .31)
    tires = material(bpy, "Mud-scuffed soft toy rubber", (.037, .030, .022), .85,
                     surface_noise=(127, .38, .001))
    bucket = material(bpy, "Scratched polypropylene truck bed", (.032, .071, .152), .55,
                      surface_noise=(208, .21, .001))
    lamp = material(bpy, "Cream colored molded toy headlamps", (.72, .62, .37), .43)
    attachment = {"parent": parent} if parent is not None else {}

    def part(name, center, size, surface, bevel=.004):
        dx, dy, z = center
        sx, sy, sz = size
        box(bpy, "Toy dump truck " + name, (x + dx * length, y + dy * width, grade + z),
            (sx * length, sy * width, sz), surface, bevel, **attachment)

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
            tube(bpy, "Toy dump truck rubber wheel", start, end, radius, radius, tires, 18, **attachment)
            hub = (axle_x, y + side * .484 * width, outer)
            tube(bpy, "Toy dump truck amber hub", end, hub, radius * .55, radius * .55, trim, 14, **attachment)


def make_split_level_deck(bpy, lawn, grade, *, morning=False):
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
    fascia, tread = cedar[2], cedar[1]
    if morning:
        from .blender_morning import timber

        fascia = timber(bpy, "Ebonised cedar fascia", (.164, .069, .034), 1)
        tread = timber(bpy, "Hand-planed step", (.292, .136, .051), 1)
        center = (left + right) / 2
        mat = material(bpy, "Braided coir", (.125, .059, .028), .88,
                       surface_noise=(215, .62, .004), grain=(1.9, .8, 1.))
        border = material(bpy, "Marine blue woven trim", (.018, .052, .058), .92)
        box(bpy, "Coir doormat", (back - .404, center, grade + .207), (.54, 1.04, .013), mat, .006)
        for sign in (-1, 1):
            for margin in (.42, .459):
                box(bpy, "Woven doormat stripe", (back - .404, center + sign * margin, grade + .2138),
                    (.533, .021, .001), border)
        box(bpy, "Overhanging stair tread", (front - .137, center, grade + .089),
            (.312, .994, .024), tread, .005)
    box(bpy, "Cedar patio front fascia", (front + .027, (left + right) / 2, grade + .098),
        (.055, right - left, .185), fascia, .005)
    box(bpy, "Wide timber entrance step", (front - .125, (left + right) / 2, grade + .041),
        (.30, .97, .081), tread, .007)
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
