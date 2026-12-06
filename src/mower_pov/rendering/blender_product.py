"""Original mower body and forward-entry charging station for the product episode."""

from dataclasses import dataclass
from math import cos, sin, tau

import numpy as np

from ..terrain import sample_height
from .blender_scene import box, material, mesh_object, tube

_WHEEL_RADIUS_M = 0.086
_TIRE_HALF_WIDTH_M = 0.042
_PAD_X_M = -0.178
_PAD_HALF_SPACING_M = 0.036
_PAD_CONTACT_Z_M = 0.021


def _section(theta, x0, length, width, z, waist=0.0, arch=0.0, nose=0.0):
    c, s = np.cos(theta), np.sin(theta)
    t = np.copysign(abs(c) ** 0.65, c)
    side = np.copysign(abs(s) ** 0.63, s)
    x = x0 + length * t
    axle = np.exp(-((x / 0.087) ** 4))
    y = width * side * (1 - 0.12 * np.maximum(t, 0) ** 2) - waist * axle * side
    height = z + arch * axle * abs(side) - nose * np.maximum(t, 0) ** 1.9
    return np.column_stack((x, y, height))


def enclosure_rings(mower):
    """Rounded cross sections expressed in the physical mower's local frame."""
    theta = np.arange(88) * (tau / 88)
    ll, ww = mower.length_m, mower.width_m
    profiles = (
        # Lower deck and separate impact skirt wrap slightly inward at the axle.
        (
            (-0.002, 0.45, 0.427, 0.040, 0.040, 0.027, 0.0),
            (-0.001, 0.49, 0.451, 0.054, 0.057, 0.045, 0.0),
            (0.0, 0.50, 0.460, 0.088, 0.064, 0.052, 0.004),
            (0.0, 0.497, 0.467, 0.118, 0.046, 0.052, 0.006),
            (-0.001, 0.478, 0.451, 0.137, 0.019, 0.037, 0.009),
        ),
        # Injection-molded top broadens behind its low, dropped nose.
        (
            (-0.003, 0.463, 0.444, 0.137, 0.013, 0.037, 0.009),
            (-0.004, 0.477, 0.449, 0.148, 0.006, 0.034, 0.014),
            (-0.010, 0.461, 0.432, 0.187, 0.0, 0.014, 0.023),
            (-0.021, 0.419, 0.387, 0.218, 0.0, 0.002, 0.045),
            (-0.029, 0.331, 0.315, 0.229, 0.0, 0.0, 0.046),
            (-0.040, 0.176, 0.174, 0.231, 0.0, 0.0, 0.032),
        ),
    )
    return tuple(
        tuple(
            _section(theta, x, hl * ll, hw * ww, z, waist, arch, nose)
            for x, hl, hw, z, waist, arch, nose in profile
        )
        for profile in profiles
    )


def _loft(bpy, name, rings, finish, parent):
    rings = tuple(rings)
    count = len(rings[0])
    layers = len(rings)
    faces = [tuple(reversed(range(count)))]
    faces.extend(
        (
            row * count + i,
            row * count + (i + 1) % count,
            (row + 1) * count + (i + 1) % count,
            (row + 1) * count + i,
        )
        for row in range(layers - 1)
        for i in range(count)
    )
    faces.append(tuple(range((layers - 1) * count, layers * count)))
    obj = mesh_object(bpy, name, np.concatenate(rings).tolist(), faces, finish)
    obj.parent = parent
    for poly in obj.data.polygons:
        poly.use_smooth = len(poly.vertices) == 4
    return obj


def _weathering(mat):
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    existing = bsdf.inputs["Base Color"].links[0].from_socket
    coord = nodes.new("ShaderNodeTexCoord")
    texture = nodes.new("ShaderNodeTexNoise")
    texture.inputs["Scale"].default_value = 340.0
    texture.inputs["Detail"].default_value = 2.0
    links.new(coord.outputs["Object"], texture.inputs["Vector"])
    mottling = nodes.new("ShaderNodeValToRGB")
    mottling.color_ramp.elements[0].position = 0.67
    mottling.color_ramp.elements[1].position = 0.80
    links.new(texture.outputs["Fac"], mottling.inputs["Fac"])
    blend = nodes.new("ShaderNodeMixRGB")
    blend.inputs[2].default_value = (0.22, 0.158, 0.076, 1.0)
    links.new(existing, blend.inputs[1])
    links.new(mottling.outputs["Color"], blend.inputs[0])
    links.new(blend.outputs[0], bsdf.inputs["Base Color"])


def _micrograin(mat):
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 630.0
    noise.inputs["Detail"].default_value = 2.0
    coords = nodes.new("ShaderNodeTexCoord")
    links.new(coords.outputs["Object"], noise.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.000055
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], nodes.get("Principled BSDF").inputs["Normal"])


def _light(bpy, name, rgb):
    mat = material(bpy, name, rgb, 0.25)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
    return mat, bsdf.inputs["Emission Strength"]


def _profile_tire(bpy, name, tire, parent):
    count = 80
    theta = np.arange(count) * tau / count
    radius = _WHEEL_RADIUS_M
    profile = [
        (-0.042, 0.057),
        (-0.042, 0.073),
        (-0.038, 0.081),
        (-0.032, radius - 0.005),
        (0.032, radius - 0.005),
        (0.038, 0.081),
        (0.042, 0.073),
        (0.042, 0.057),
    ]
    vertices = [(float(r * cos(a)), width, float(r * sin(a))) for width, r in profile for a in theta]
    faces = [
        (i * count + j, i * count + (j + 1) % count, (i + 1) * count + (j + 1) % count, (i + 1) * count + j)
        for i in range(len(profile) - 1)
        for j in range(count)
    ]
    mesh = mesh_object(bpy, name, vertices, [tuple(reversed(face)) for face in faces], tire)
    mesh.parent = parent
    for poly in mesh.data.polygons:
        poly.use_smooth = True
    return mesh


def _wheel(bpy, chassis, sign, track, finishes):
    rubber, tread, alloy, black, accent = finishes
    wheel = bpy.data.objects.new(("Left" if sign == 1 else "Right") + " independent drive axis", None)
    bpy.context.scene.collection.objects.link(wheel)
    wheel.parent = chassis
    wheel.location = (0.0, sign * track / 2, _WHEEL_RADIUS_M - 0.001)
    _profile_tire(bpy, "Rounded rubber sidewall", rubber, wheel)

    # Alternating blocks form a genuine dimensional tread around the rim.
    vertices, faces = [], []
    quads = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    for step in range(29):
        theta = step * tau / 29
        for side in (-1, 1):
            origin = len(vertices)
            angle = theta + side * 0.026
            normal = np.array((cos(angle), 0.0, sin(angle)))
            tangent = np.array((-sin(angle), 0.0, cos(angle)))
            for r in (_WHEEL_RADIUS_M - 0.006, _WHEEL_RADIUS_M + 0.001):
                for offset in (-0.008, 0.008):
                    for lateral in (-0.015, 0.015):
                        y = side * 0.017 + lateral
                        vertices.append(
                            tuple(r * normal + (offset + 0.22 * side * lateral) * tangent + (0, y, 0))
                        )
            faces.extend(tuple(origin + i for i in face) for face in quads)
    blocks = mesh_object(bpy, "Staggered molded traction blocks", vertices, faces, tread)
    blocks.parent = wheel
    bevel = blocks.modifiers.new("Rounded tread shoulders", "BEVEL")
    bevel.width, bevel.segments = 0.0016, 2
    tube(
        bpy,
        "Pressed dark wheel dish",
        (0.0, -0.037, 0.0),
        (0.0, 0.037, 0.0),
        0.064,
        0.064,
        black,
        64,
        wheel,
    )
    tube(
        bpy,
        "Thin muted sage hub reveal",
        (0.0, sign * 0.037, 0.0),
        (0.0, sign * 0.040, 0.0),
        0.0485,
        0.0485,
        accent,
        64,
        wheel,
    )
    tube(
        bpy,
        "Recessed alloy motor cover",
        (0.0, sign * 0.040, 0.0),
        (0.0, sign * 0.0414, 0.0),
        0.0463,
        0.046,
        alloy,
        64,
        wheel,
    )
    tube(
        bpy,
        "Sealed axle cap",
        (0.0, sign * 0.0414, 0.0),
        (0.0, sign * 0.046, 0.0),
        0.018,
        0.018,
        black,
        40,
        wheel,
    )
    for n in range(5):
        theta = n * tau / 5 + 0.12
        x, z = 0.034 * cos(theta), 0.034 * sin(theta)
        tube(
            bpy,
            "Axle flange fixings",
            (x, sign * 0.0415, z),
            (x, sign * 0.0431, z),
            0.0034,
            0.0034,
            black,
            8,
            wheel,
        )
    return wheel


def wheel_distance(trajectory):
    """Signed axle travel, from the same samples that drive sound and pose."""
    dt = np.diff(trajectory.time_s)[:, None]
    rates = np.asarray(trajectory.wheel_speeds)
    return np.vstack((np.zeros((1, 2)), np.cumsum((rates[:-1] + rates[1:]) * 0.5 * dt, axis=0)))


@dataclass
class ProductReplay:
    times: np.ndarray
    distances: np.ndarray
    wheels: tuple
    disc: object
    rotor_travel: np.ndarray
    mower_light: object
    dock_light: object
    undock_s: float
    charging_start_s: float

    def apply(self, time):
        for index, wheel in enumerate(self.wheels):
            wheel.rotation_euler.y = np.interp(time, self.times, self.distances[:, index]) / _WHEEL_RADIUS_M
        self.disc.rotation_euler.z = np.interp(time, self.times, self.rotor_travel)
        charging = time < self.undock_s or time >= self.charging_start_s
        self.mower_light.default_value = 0.55 if charging else 0.30
        self.dock_light.default_value = 1.5 + 0.22 * sin(tau * 0.65 * time) if charging else 0.23


def make_product_body(bpy, scene, mower):
    chassis = bpy.data.objects.new("Product body aligned to sealed pose", None)
    scene.collection.objects.link(chassis)
    graphite = material(
        bpy,
        "Fine-grain charcoal impact polymer",
        (0.037, 0.049, 0.049),
        0.59,
        surface_noise=(515, 0.26, 0.0012),
    )
    _weathering(graphite)
    ivory = material(bpy, "Warm mineral matte injection shell", (0.57, 0.56, 0.51), 0.36)
    _micrograin(ivory)
    soft = material(bpy, "Soot black gasket and molded trim", (0.013, 0.019, 0.020), 0.50)
    optical = material(bpy, "Smoke-grey optical polycarbonate", (0.011, 0.025, 0.030), 0.21, 0.23)
    iris = material(bpy, "Coated lens glass", (0.033, 0.070, 0.071), 0.12, 0.45)
    alloy = material(bpy, "Bead-blasted alloy hub", (0.094, 0.108, 0.104), 0.37, 0.59)
    tread = material(
        bpy, "Scrubbed tire tread", (0.024, 0.030, 0.027), 0.81, surface_noise=(164, 0.28, 0.0015)
    )
    rubber = material(bpy, "Satin rubber sidewall", (0.012, 0.016, 0.015), 0.57)
    accent = material(bpy, "Muted sage inlay", (0.105, 0.248, 0.150), 0.53)
    warm = material(
        bpy, "Recessed safety stop vermilion", (0.55, 0.036, 0.023), 0.38, surface_noise=(410, 0.12, 0.0004)
    )
    copper = material(bpy, "Flush satin copper contact", (0.46, 0.235, 0.085), 0.32, 0.72)
    running, running_signal = _light(bpy, "Low front indicator", (0.29, 0.73, 0.43))
    lower, upper = enclosure_rings(mower)
    _loft(bpy, "Elastomer-edged floating impact skirt", lower, graphite, chassis)
    _loft(bpy, "Sculpted pearl-grey maintenance cover", upper, ivory, chassis)

    # Nose and optics stay below the body-mounted point of view.
    box(
        bpy,
        "Recessed panoramic optical surround",
        (0.219, 0.0, 0.143),
        (0.036, 0.190, 0.050),
        soft,
        0.015,
        chassis,
    )
    box(bpy, "Smoked camera window", (0.235, 0.0, 0.146), (0.009, 0.150, 0.027), optical, 0.010, chassis)
    for y in (-0.052, 0.0, 0.052):
        r = 0.014 if y == 0 else 0.009
        tube(bpy, "Front sensor aperture", (0.237, y, 0.146), (0.243, y, 0.146), r, r, soft, 28, chassis)
        tube(
            bpy,
            "Recessed glass element",
            (0.243, y, 0.146),
            (0.245, y, 0.146),
            r * 0.70,
            r * 0.67,
            iris,
            28,
            chassis,
        )
    for side in (-1, 1):
        lens = box(
            bpy,
            "Thin front running status light",
            (0.211, side * 0.098, 0.119),
            (0.037, 0.025, 0.008),
            running,
            0.004,
            chassis,
        )
        lens.rotation_euler.z = -side * 0.39

    # Cover and button form their own pieces in the plastic assembly.
    plate = box(
        bpy,
        "Graphite service panel perimeter",
        (-0.064, 0.0, 0.221),
        (0.223, 0.139, 0.021),
        soft,
        0.015,
        chassis,
    )
    plate.rotation_euler.y = 0.034
    inset = box(
        bpy,
        "Inset maintenance cover",
        (-0.052, 0.0, 0.230),
        (0.175, 0.116, 0.009),
        graphite,
        0.004,
        chassis,
    )
    inset.rotation_euler.y = 0.034
    box(
        bpy,
        "Safety stop rubber surround",
        (-0.147, 0.0, 0.226),
        (0.068, 0.049, 0.018),
        soft,
        0.009,
        chassis,
    )
    box(
        bpy,
        "Red mechanical emergency stop",
        (-0.147, 0.0, 0.240),
        (0.053, 0.034, 0.016),
        warm,
        0.006,
        chassis,
    )
    box(bpy, "Low navigation pod", (0.017, 0.0, 0.218), (0.083, 0.091, 0.047), graphite, 0.014, chassis)
    box(
        bpy,
        "Navigation pod optical slit",
        (0.055, 0.0, 0.223),
        (0.012, 0.058, 0.016),
        optical,
        0.006,
        chassis,
    )
    box(bpy, "Top status glazing", (-0.084, 0.0, 0.237), (0.018, 0.034, 0.003), running, 0.001, chassis)

    wheels = tuple(
        _wheel(bpy, chassis, sign, mower.track_m, (rubber, tread, alloy, soft, accent)) for sign in (1, -1)
    )
    tube(
        bpy,
        "Rear support swivel pin",
        (-0.177, 0.0, 0.026),
        (-0.177, 0.0, 0.070),
        0.016,
        0.016,
        alloy,
        20,
        chassis,
    )
    tube(
        bpy,
        "Protected rear caster",
        (-0.173, -0.018, 0.030),
        (-0.173, 0.018, 0.030),
        0.030,
        0.030,
        rubber,
        30,
        chassis,
    )
    tube(
        bpy,
        "Underbody front support roller",
        (0.164, -0.022, 0.033),
        (0.164, 0.022, 0.033),
        0.033,
        0.033,
        rubber,
        30,
        chassis,
    )
    for side in (-1, 1):
        box(
            bpy,
            "Underbody contact carrier",
            (_PAD_X_M, side * _PAD_HALF_SPACING_M, 0.028),
            (0.037, 0.022, 0.018),
            soft,
            0.004,
            chassis,
        )
        box(
            bpy,
            "Mower-side copper charge pad",
            (_PAD_X_M, side * _PAD_HALF_SPACING_M, _PAD_CONTACT_Z_M + 0.001),
            (0.024, 0.013, 0.003),
            copper,
            0.001,
            chassis,
        )

    bx, by = mower.blade_xy_m
    deck_radius = mower.blade_radius_m
    shroud_radius = min(deck_radius + .012, mower.width_m / 2 - .001)
    tube(
        bpy,
        "Recessed protective cutting shroud",
        (bx, by, 0.038),
        (bx, by, 0.047),
        shroud_radius - .001,
        shroud_radius,
        soft,
        72,
        chassis,
    )
    disc = bpy.data.objects.new("Blade deck animated by sealed rotor envelope", None)
    scene.collection.objects.link(disc)
    disc.parent = chassis
    disc.location = (bx, by, 0.031)
    tube(
        bpy,
        "Stamped cutter plate",
        (0, 0, 0.0),
        (0, 0, 0.005),
        deck_radius * 0.81,
        deck_radius * 0.82,
        alloy,
        56,
        disc,
    )
    for i in range(3):
        theta = i * tau / 3
        x, y = (deck_radius - 0.018) * cos(theta), (deck_radius - 0.018) * sin(theta)
        blade = box(
            bpy,
            "Low-profile guarded cutter tip",
            (x, y, -0.001),
            (0.033, 0.013, 0.003),
            alloy,
            0.0011,
            disc,
        )
        blade.rotation_euler.z = theta
    return chassis, wheels, disc, running_signal


def _cable(bpy, parent, finish):
    points = (
        (0.354, -0.127, 0.052),
        (0.401, -0.179, 0.027),
        (0.516, -0.294, 0.021),
        (0.559, -0.332, 0.070),
        (0.569, -0.334, 0.243),
    )
    curve = bpy.data.curves.new("Sheathed garage supply", "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 18
    curve.bevel_depth = 0.006
    curve.bevel_resolution = 3
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for point, xyz in zip(spline.bezier_points, points):
        point.co = xyz
        point.handle_left_type = point.handle_right_type = "AUTO"
    cable = bpy.data.objects.new("Tucked outdoor charging cable", curve)
    bpy.context.scene.collection.objects.link(cable)
    cable.parent = parent
    curve.materials.append(finish)


def make_charging_station(bpy, scene, anchor, grade):
    root = bpy.data.objects.new("Physical docking frame", None)
    scene.collection.objects.link(root)
    x, y, yaw = anchor
    root.location = (x, y, grade)
    root.rotation_euler.z = yaw
    polymer = material(
        bpy,
        "Textured graphite charging base",
        (0.055, 0.062, 0.067),
        0.55,
        surface_noise=(460, 0.16, 0.0016),
    )
    back = material(
        bpy, "Graphite station casing", (0.075, 0.091, 0.095), 0.44, surface_noise=(570, 0.12, 0.00052)
    )
    anodized = material(bpy, "Station brushed aluminum nameplate", (0.19, 0.22, 0.23), 0.34, 0.67)
    soft = material(bpy, "Outdoor cable rubber and die-cut grip", (0.015, 0.022, 0.026), 0.68)
    copper = material(bpy, "Spring contact bronze", (0.48, 0.265, 0.107), 0.31, 0.78)
    accent = material(bpy, "Baked sage dock rail detail", (0.098, 0.213, 0.146), 0.51)
    masonry = material(
        bpy, "Courtyard masonry power pillar", (0.196, 0.174, 0.145), 0.81, surface_noise=(73, 0.46, 0.004)
    )
    charge, indicator = _light(bpy, "Charging contact LED", (0.32, 0.79, 0.49))

    # Side rails are outboard of the robot. Wheelways sit at grade around the pad.
    box(
        bpy,
        "Low central charging platform",
        (-0.021, 0.0, 0.006),
        (0.645, 0.232, 0.012),
        polymer,
        0.004,
        root,
    )
    for side in (-1, 1):
        box(
            bpy,
            "Slate inset wheelway",
            (-0.010, side * 0.164, 0.001),
            (0.669, 0.105, 0.002),
            polymer,
            0.00085,
            root,
        )
        box(
            bpy,
            "Raised guide outside wheel sweep",
            (0.060, side * 0.226, 0.015),
            (0.360, 0.031, 0.028),
            polymer,
            0.010,
            root,
        )
        box(
            bpy,
            "Flush tapered entry rail",
            (-0.213, side * 0.226, 0.003),
            (0.205, 0.030, 0.006),
            polymer,
            0.002,
            root,
        )
        box(
            bpy,
            "Dock rail status inlay",
            (-0.246, side * 0.227, 0.006),
            (0.091, 0.014, 0.002),
            accent,
            0.0008,
            root,
        )
        for n in range(5):
            box(
                bpy,
                "Molded anti-slip entry rib",
                (-0.304 + 0.020 * n, side * 0.143, 0.003),
                (0.008, 0.076, 0.003),
                soft,
                0.001,
                root,
            )
        box(
            bpy,
            "Recessed retaining foot screw",
            (0.227, side * 0.222, 0.027),
            (0.010, 0.010, 0.003),
            anodized,
            0.001,
            root,
        )
        box(
            bpy,
            "Charging seat pad guide",
            (_PAD_X_M, side * _PAD_HALF_SPACING_M, 0.012),
            (0.044, 0.025, 0.012),
            soft,
            0.004,
            root,
        )
        box(
            bpy,
            "Isolated mating contact",
            (_PAD_X_M, side * _PAD_HALF_SPACING_M, 0.018),
            (0.025, 0.013, 0.006),
            copper,
            0.001,
            root,
        )

    box(bpy, "Charging station backplate", (0.333, 0.0, 0.157), (0.074, 0.468, 0.310), back, 0.027, root)
    box(
        bpy,
        "Inset front of the charging pedestal",
        (0.300, 0.0, 0.177),
        (0.012, 0.351, 0.205),
        polymer,
        0.019,
        root,
    )
    box(
        bpy,
        "Shielded green charging indicator",
        (0.2925, 0.0, 0.251),
        (0.005, 0.129, 0.012),
        charge,
        0.002,
        root,
    )
    box(
        bpy,
        "Weatherproof socket pedestal",
        (0.620, -0.333, 0.153),
        (0.10, 0.127, 0.306),
        masonry,
        0.007,
        root,
    )
    box(
        bpy,
        "Weatherproof electrical service box",
        (0.562, -0.335, 0.249),
        (0.036, 0.109, 0.100),
        anodized,
        0.010,
        root,
    )
    _cable(bpy, root, soft)
    return indicator


def make_product(bpy, scene, bundle, description):
    chassis, wheels, disc, running = make_product_body(bpy, scene, bundle.resolved_config.mower)
    dock_pose = description["dock_pose"]
    grade = float(sample_height(bundle.terrain, np.array([dock_pose[:2]]))[0])
    dock_light = make_charging_station(bpy, scene, dock_pose, grade)
    trajectory = bundle.trajectory
    rotor = bundle.story.rotor_fraction
    t = trajectory.time_s
    rotor_travel = np.r_[0.0, np.cumsum((rotor[:-1] + rotor[1:]) * 0.5 * np.diff(t) * tau * 48)]
    replay = ProductReplay(
        t,
        wheel_distance(trajectory),
        wheels,
        disc,
        rotor_travel,
        running,
        dock_light,
        float(description["undock_s"]),
        float(description["charging_start_s"]),
    )
    return chassis, replay
