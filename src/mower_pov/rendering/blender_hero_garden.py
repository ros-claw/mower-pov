"""Layered garden scenery around the recorded operating surfaces."""

import numpy as np

from .blender_house import _map_box, _surface_material
from .blender_scene import _flowers, _foliage, box, material, mesh_object, tube



def _garden_house(bpy, assets, house_x, grade):
    """The cottage sits to the east. Its porch faces the working lawn."""
    from .blender_life import _empty

    root = _empty(bpy, "Cottage facade anchor", position=(house_x, .22, grade))
    root.rotation_euler.z = -np.pi / 2
    stone = _surface_material(bpy, assets["red_brick"], .59)
    wood = material(bpy, "Petrol-blue painted garden doors", (.038, .134, .137), .58,
                    surface_noise=(61, .25, .002), grain=(2., 1., .15))
    trim = material(bpy, "Cream-painted timber trim", (.70, .61, .44), .56,
                    surface_noise=(91, .17, .0009))
    glass = material(bpy, "Blue garden door glass", (.027, .063, .081), .17, .35)
    brass = material(bpy, "Old brass hardware", (.42, .242, .076), .30, .72)
    siding = material(bpy, "Warm ivory cottage siding", (.59, .524, .378), .75,
                      surface_noise=(28, .20, .0015), grain=(.20, 1., 2.))
    roof = material(bpy, "Lapped roof shingles", (.078, .091, .094), .82,
                    surface_noise=(27, .25, .008))

    def part(name, center, size, mat, bevel=.005):
        return box(bpy, name, center, size, mat, bevel, root)

    footing = part("Brick cottage foundation", (0., .07, .18), (4.9, .28, .37), stone, .011)
    _map_box(footing, (0, 2), assets["red_brick"]["tile_m"])
    for z in np.arange(.415, 2.43, .15):
        part("Overlapping painted clapboard", (0., .067, z), (4.88, .13, .162), siding)
    part("Porch fascia", (0., -.18, 2.48), (5.24, .25, .13), trim, .012)
    eave = part("Broad sloped eave above terrace", (0., .24, 2.63), (5.31, 1.15, .12), roof, .019)
    eave.rotation_euler.x = .28
    part("French-door opening", (.31, -.015, 1.16), (1.65, .043, 2.10), trim, .015)
    for x in (-.075, .695):
        part("Painted French door stile and lower panel", (x, -.048, 1.145),
             (.737, .049, 2.01), wood)
        for row in range(3):
            for column in (-1, 1):
                part("Glazing in a French-door light", (x + column * .166, -.079, 1.16 + row * .306),
                     (.288, .016, .267), glass)
        part("Painted recessed toe panel", (x, -.079, .539), (.49, .020, .48), wood, .009)
    part("Brass French-door latch", (.248, -.095, .924), (.106, .052, .029), brass, .013)
    part("French-door limestone sill", (.31, -.11, .21), (1.69, .28, .114), trim, .008)
    for x in (-1.55, 1.76):
        part("Cottage sash window surround", (x, -.033, 1.54), (.82, .097, .75), trim, .015)
        part("Garden reflection in a sash window", (x, -.09, 1.54), (.70, .032, .62), glass)
        part("Painted sash meeting rail", (x, -.113, 1.56), (.71, .028, .036), trim, .002)
        part("Painted sash muntin", (x, -.112, 1.54), (.023, .029, .626), trim, .002)
        part("Stone sill", (x, -.091, 1.143), (.88, .19, .10), trim, .009)
    for x in (-2.38, 2.38):
        part("Cottage corner board", (x, -.012, 1.38), (.113, .081, 2.23), trim, .005)


def _pot(bpy, rng, name, xy, grade, size, mat, dirt, shrub, flowers):
    x, y = xy
    rim = grade + size * 1.09
    tube(bpy, name, (x, y, grade), (x, y, rim), size * .70, size, mat, 34)
    tube(bpy, "Rolled clay planter lip", (x, y, rim - .053), (x, y, rim + .013),
         size * 1.04, size * 1.05, mat, 34)
    tube(bpy, "Soil inside rim", (x, y, rim + .008), (x, y, rim + .016),
         size * .88, size * .88, dirt, 28)
    shrub.append(((x, y, rim + size * .35), (size * .83, size * .79, size * .65),
                  170, (.026, .082)))
    for _ in range(14):
        a = rng.uniform(0., 2. * np.pi)
        r = size * rng.uniform(.08, .68)
        species = "salvia" if _ % 3 == 0 else "daisy"
        flowers.append(((x + r * np.cos(a), y + r * np.sin(a), rim),
                        rng.uniform(.22, .48), species))


def _north_fence(bpy, bounds, grade, rng, wood, gate):
    min_x, max_x, _, max_y = bounds
    left, right = min_x - 1.61, max_x + 2.25
    y = max_y + 1.55
    opening = min_x + .72
    pitch = .116
    vertices, faces, slots = [], [], []
    for x in np.arange(left, right, pitch):
        is_gate = abs(x - opening) < .51
        height = (1.10 + .12 * np.cos((x - opening) * 2.9)
                  if is_gate else 1.35 + rng.uniform(-.038, .037))
        k = len(vertices)
        vertices.extend((x + dx, y + dy, grade + dz)
                        for dz in (.025, height) for dy in (-.024, .025)
                        for dx in (-.055, .055))
        faces.extend(tuple(k + i for i in face) for face in (
            (0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
            (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)))
        slots.extend([2 if is_gate else int(rng.integers(2))] * 6)
    panel = mesh_object(bpy, "Cedar screen and arched sage garden gate", vertices, faces, wood[0])
    for mat in (wood[1], gate):
        panel.data.materials.append(mat)
    panel.data.polygons.foreach_set("material_index", np.asarray(slots, dtype="i"))
    for x in (left, opening - .56, opening + .56, right):
        box(bpy, "Cedar fence post", (x, y - .066, grade + .715),
            (.132, .146, 1.43), wood[1], .010)
    for start, end in ((left, opening - .54), (opening + .54, right)):
        for z in (.27, .93):
            box(bpy, "Cedar panel crossrail", ((start + end) / 2, y - .031, grade + z),
                (end - start, .074, .069), wood[0], .007)
    for z in (.25, .88):
        box(bpy, "Garden gate horizontal frame", (opening, y - .047, grade + z),
            (1.006, .050, .083), gate, .006)
    box(bpy, "Garden gate latch", (opening + .37, y - .083, grade + .83),
        (.111, .054, .025), wood[1], .009)


def _west_bench(bpy, bounds, grade, wood):
    min_x, _, min_y, max_y = bounds
    x, y = min_x - 1.12, .63 * min_y + .37 * max_y
    for shift in (-.52, .52):
        box(bpy, "Garden bench leg", (x + .13, y + shift, grade + .226),
            (.087, .089, .45), wood[1], .012)
        box(bpy, "Garden bench rear leg and upright", (x - .173, y + shift, grade + .437),
            (.082, .090, .86), wood[1], .012)
        box(bpy, "Garden bench armrest", (x - .005, y + shift, grade + .654),
            (.407, .087, .053), wood[0], .015)
    for z in (.57, .69, .809):
        box(bpy, "Weathered cedar garden bench back", (x - .167, y, grade + z),
            (.060, 1.19, .087), wood[0], .012)
    for offset in (-.13, -.04, .05, .14):
        box(bpy, "Weathered cedar garden bench seat", (x + offset, y, grade + .451),
            (.081, 1.21, .050), wood[0], .011)
    return x, y


def _dense_hedges(bpy, rng, clumps):
    """Join the shaded interior of the hedgerow under the individual leaf surfaces."""
    foliage = material(bpy, "Deep foliage and twigs inside hedge", (.053, .109, .026), .86,
                       surface_noise=(100, .57, .016))
    azimuth = np.linspace(0, 2 * np.pi, 26, endpoint=False)
    bands = np.linspace(.035, np.pi - .035, 15)
    theta, phi = np.meshgrid(azimuth, bands)
    globe = np.stack((np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                      np.cos(phi)), axis=-1)
    vertices, faces = [], []
    width = len(azimuth)
    for center, extent in clumps:
        steps = rng.uniform(.96, 1.04, (len(bands), width, 1))
        k = len(vertices)
        vertices.extend((center + extent * globe * steps).reshape(-1, 3))
        for band in range(len(bands) - 1):
            a = k + band * width
            b = a + width
            faces.extend((a + i, b + i, b + (i + 1) % width, a + (i + 1) % width)
                         for i in range(width))
        faces.append(tuple(range(k, k + width)))
        faces.append(tuple(range(k + len(bands) * width - 1, k + (len(bands) - 1) * width - 1, -1)))
    obj = mesh_object(bpy, "Continuous interior of mature hedgerow", vertices, faces, foliage)
    obj.data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))


def make_garden_edges(bpy, bounds, grade, rng, leaves, assets, ground, paving, slab):
    """Place all foliage and scenery beyond the bounding box of modeled surfaces."""
    min_x, max_x, min_y, max_y = bounds
    x0, x1, y0, y1 = min_x - 16., max_x + 16., min_y - 16., max_y + 16.
    slab("Continuing garden ground", ((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
         grade - .004, ground)
    _garden_house(bpy, assets, max_x + 2.61, grade)

    wood = [material(bpy, name, color, .75, surface_noise=(16, .29, .005),
                     grain=(1.2, 1.2, .13)) for name, color in (
        ("Silvered cedar heartwood", (.240, .154, .089)),
        ("Brown cedar sapwood", (.160, .101, .061)),
    )]
    gate = material(bpy, "Sage-painted garden gate", (.098, .188, .144), .62,
                    surface_noise=(44, .21, .0018), grain=(1.3, 1.3, .19))
    dirt = material(bpy, "Composted border bark mulch", (.058, .043, .025), .89,
                    surface_noise=(78, .30, .013))
    terracotta = material(bpy, "Mottled warm terracotta", (.36, .096, .039), .76,
                          surface_noise=(87, .36, .010))
    glazed = material(bpy, "Green oxide glazed ceramic", (.055, .192, .161), .35,
                      surface_noise=(43, .36, .006))
    _north_fence(bpy, bounds, grade, rng, wood, gate)
    bench_x, bench_y = _west_bench(bpy, bounds, grade, wood)

    # A quieter shadow under the dining terrace and a deliberate rear walkway.
    for name, x0, x1, y0, y1 in (
        ("Path beside cottage", max_x + .18, max_x + 2.68, min_y - 1.56, max_y + 1.31),
        ("Stone path to west bench", min_x - 1.58, min_x - .27, bench_y - .83, bench_y + .87),
    ):
        obj = slab(name, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), grade + .001, paving)
        uv = obj.data.uv_layers.new(name="Terrace slab coordinates")
        for loop in obj.data.loops:
            uv.uv[loop.index].vector = obj.data.vertices[loop.vertex_index].co.xy

    shrubs, blossoms, canopy = [], [], []
    _pot(bpy, rng, "Glazed porch planter", (max_x + 1.33, min_y - .58),
         grade, .30, glazed, dirt, shrubs, blossoms)
    _pot(bpy, rng, "Earthen terrace planter", (max_x + 1.51, max_y + .52),
         grade, .26, terracotta, dirt, shrubs, blossoms)
    _pot(bpy, rng, "Terracotta flower pot beside bench", (bench_x + .19, bench_y - 1.10),
         grade, .23, terracotta, dirt, shrubs, blossoms)

    border_runs = (
        (1, min_y - .88, min_x - .61, max_x + .18),
        (1, max_y + .78, min_x - .33, min_x + .07),
        (1, max_y + .79, min_x + 1.42, max_x + .18),
        (0, min_x - .79, min_y + .04, bench_y - .84),
        (0, min_x - .86, bench_y + .86, max_y + .19),
    )
    for axis, cross, start, stop in border_runs:
        along = 1 - axis
        distance = stop - start
        if distance < .25:
            continue
        boundary = np.zeros((4, 2))
        boundary[:, axis] = cross + np.array([-.39, .50, .50, -.39])
        boundary[:, along] = (start - .18, start - .18, stop + .25, stop + .25)
        if axis == 1:
            boundary = boundary[::-1]
        slab("Mulched planting border", boundary, grade + .0017, dirt)
        for i, local in enumerate(np.linspace(start, stop, max(2, int(distance / .43)))):
            position = np.zeros(2)
            position[axis] = cross + rng.uniform(-.075, .07)
            position[along] = local + rng.uniform(-.09, .09)
            height = rng.uniform(.17, .37)
            if i % 4 == 0:
                height *= 1.42
            shrubs.append(((*position, grade + height * .70), (.30, .32, height),
                           210, (.027, .093)))
            for j in range(10):
                root = position + rng.uniform(-.145, .145, 2)
                species = "salvia" if i % 4 < 2 else "daisy"
                blossoms.append(((*root, grade), rng.uniform(.16, .62), species))

    bark = material(bpy, "Rough orchard bark", (.124, .086, .053), .87,
                    surface_noise=(25, .46, .052), grain=(1.7, 1.7, .20))
    trees = [(min_x - 1.72, min_y - 1.63, 1.05), (max_x + .76, min_y - 1.79, .80),
             (max_x + 1.57, max_y + 2.03, .96), (min_x - .35, max_y + 2.40, 1.21),
             (min_x - 1.95, max_y + .19, .80)]
    for x, y, scale in trees:
        root = np.asarray((x, y, grade - .035))
        lean = np.asarray((rng.uniform(-.24, .24), rng.uniform(-.23, .23), 2.46)) * scale
        tube(bpy, "Tapered mature orchard trunk", root, root + lean, .122 * scale, .047 * scale,
             bark, 11)
        for i in range(9):
            angle = i * 2.39996 + rng.uniform(-.20, .20)
            direction = np.array((np.cos(angle), np.sin(angle), 0.))
            start = root + lean * rng.uniform(.55, .89)
            end = root + lean + scale * (direction * rng.uniform(.62, 1.31)
                                         + [0., 0., rng.uniform(-.13, .90)])
            tube(bpy, "Spreading timber branch", start, end, .041 * scale, .009 * scale, bark, 7)
            for j in range(2):
                offset = np.array([*rng.uniform(-.19, .19, 2), .16 * j]) + direction * .27 * j
                canopy.append((end + offset, np.array([.65, .58, .47]) * scale,
                               155, (.053, .145)))

    # Dense leaves and a shaded interior hide the ground line between trees.
    hedge_leaves, shade = [], []
    for axis, cross, start, stop in ((1, min_y - 2.64, min_x - 3.8, max_x + 5.3),
                                    (1, max_y + 3.30, min_x - 4., max_x + 4.),
                                    (0, min_x - 2.73, min_y - 3.2, max_y + 4.1)):
        for distance in np.arange(start, stop, .83):
            pos = np.zeros(2)
            pos[axis] = cross + rng.uniform(-.43, .43)
            pos[1 - axis] = distance + rng.uniform(-.22, .32)
            h = rng.uniform(.68, 1.18)
            center = np.asarray((*pos, grade + h * .66))
            extent = np.asarray((rng.uniform(.64, .86), rng.uniform(.64, .87), h * .91))
            hedge_leaves.append((center, extent, 490, (.043, .120)))
            shade.append((center, extent * .81))
    _dense_hedges(bpy, rng, shade)

    return [_foliage(bpy, "Perennial leaves around the garden edge", rng, shrubs, leaves, .28),
            _flowers(bpy, rng, blossoms),
            _foliage(bpy, "Orchard canopy", rng, canopy, leaves, .19),
            _foliage(bpy, "Individual hedge leaves", rng, hedge_leaves, leaves, .14, shell=True)]
