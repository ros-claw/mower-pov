"""Original mower body and forward-entry charging station for the product episode."""

from dataclasses import dataclass
from math import asin, cos, sin, tau

import numpy as np

from ..final_closeout.geometry_audit import resolved_profile
from ..final_closeout.surface_contact import (
    DOCK_PLATFORM_Z_M,
    PlanarSurface,
    TerrainSurface,
    dock_support_surfaces,
    solve_support,
)
from ..final_closeout.wheel_replay import caster_commands, sample_wheel_angles, wheel_angles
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


def _loft(bpy, name, rings, finish, parent, *, triangulated_caps=False):
    rings = tuple(rings)
    count = len(rings[0])
    layers = len(rings)
    vertices = np.concatenate(rings)
    faces = [
        (row * count + i, row * count + (i + 1) % count,
         (row + 1) * count + (i + 1) % count, (row + 1) * count + i)
        for row in range(layers - 1) for i in range(count)
    ]
    if triangulated_caps:
        # The wheel-arch tool needs closed caps, even on the arched non-planar rings.
        root, crown = len(vertices), len(vertices) + 1
        vertices = np.vstack((vertices, rings[0].mean(axis=0), rings[-1].mean(axis=0)))
        offset = (layers - 1) * count
        faces.extend((root, (i + 1) % count, i) for i in range(count))
        faces.extend((crown, offset + i, offset + (i + 1) % count) for i in range(count))
    else:
        faces.insert(0, tuple(reversed(range(count))))
        faces.append(tuple(range((layers - 1) * count, layers * count)))
    obj = mesh_object(bpy, name, vertices.tolist(), faces, finish)
    obj.parent = parent
    for poly in obj.data.polygons:
        poly.use_smooth = len(poly.vertices) == 4
    return obj


def _lower_housing(bpy, chassis, authored_rings, profile, graphite, soft):
    """Build the drive recesses and open cutter pocket into the housing mesh."""
    rings = np.stack(authored_rings)
    rings[:, :, 0] *= .966
    drive = profile.wheels[0]
    inner_tire = drive.center_m[1] - drive.half_width_m
    shoulder = np.clip((abs(rings[:, :, 0]) - .100) / .035, 0., 1.)
    waist = inner_tire - .0009
    side_limit = waist + (.207 - waist) * shoulder ** 2 * (3. - 2. * shoulder)
    aperture = profile.guard_radius_m + .00095
    bottom = rings[0, :, :2]
    bottom *= np.maximum(1., (aperture + .00045) / np.linalg.norm(bottom, axis=1))[:, None]
    rings[:, :, 1] = np.clip(rings[:, :, 1], -side_limit, side_limit)
    opening = rings[0].copy()
    opening[:, :2] *= (aperture / np.linalg.norm(opening[:, :2], axis=1))[:, None]
    roof_height = max(rings[0, :, 2].max(), profile.guard_z_m[1]) + .004
    roof = opening.copy()
    roof[:, 2] = roof_height
    layers, count, _ = rings.shape
    top = (layers - 1) * count
    opening_start = layers * count
    roof_start = opening_start + count
    crown = roof_start + count
    vertices = np.vstack((rings.reshape(-1, 3), opening, roof, rings[-1].mean(axis=0), (0., 0., roof_height)))
    faces = [(row * count + i, row * count + (i + 1) % count,
              (row + 1) * count + (i + 1) % count, (row + 1) * count + i)
             for row in range(layers - 1) for i in range(count)]
    for i in range(count):
        j = (i + 1) % count
        faces.extend(((crown, top + i, top + j),
                      (i, opening_start + i, opening_start + j, j),
                      (opening_start + i, roof_start + i, roof_start + j, opening_start + j),
                      (crown + 1, roof_start + j, roof_start + i)))
    obj = mesh_object(bpy, "Solid lower drive and impact housing", vertices.tolist(), faces, graphite)
    obj.parent = chassis
    obj.data.materials.append(soft)
    for face in obj.data.polygons:
        face.use_smooth = face.index < (layers - 1) * count
        if count <= face.index < 2 * count:
            face.material_index = 1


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


def _profile_tire(bpy, name, tire, parent, profile=None):
    count = 80
    theta = np.arange(count) * tau / count
    radius = _WHEEL_RADIUS_M
    if profile is None:
        profile = (
        (-0.042, 0.057),
        (-0.042, 0.073),
        (-0.038, 0.081),
        (-0.032, radius - 0.005),
        (0.032, radius - 0.005),
        (0.038, 0.081),
        (0.042, 0.073),
        (0.042, 0.057),
        )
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


def _rolling_axis(bpy, name, parent, center):
    axle = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(axle)
    axle.parent = parent
    axle.location = center
    return axle


def _presentation_wheel(bpy, chassis, volume, finishes):
    rubber, tread, alloy, black, accent = finishes
    sign = np.sign(volume.center_m[1])
    axle = _rolling_axis(bpy, f"{volume.id.title()} drive axle +Y", chassis, volume.center_m)
    radius, width = volume.radius_m, volume.half_width_m
    land = width * .48
    sections = (
        (-width, radius * .61), (-width, radius - .012),
        (-width * .83, radius - .0055), (-land, radius),
        (land, radius), (width * .83, radius - .0055),
        (width, radius - .012), (width, radius * .61),
    )
    _profile_tire(bpy, f"{volume.id.title()} narrow molded sidewall", rubber, axle, sections)
    # Thin radial land blocks carry the wheel at the declared rolling radius.
    vertices, faces = [], []
    block_faces = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                   (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    for i in range(36):
        angle = i * tau / 36
        for side in (-1., 1.):
            start = len(vertices)
            for sink in (.004, 0.):
                for phase in (-.061, .061):
                    for y in (land * .42, width * .94):
                        shoulder = .0037 * max(0., y - land) / (width * .94 - land)
                        r = radius - shoulder - sink
                        a = angle + phase + side * (.023 + 2.5 * (y - land))
                        vertices.append((r * cos(a), side * y, r * sin(a)))
            faces.extend(tuple(start + j for j in face) for face in block_faces)
    blocks = mesh_object(bpy, f"{volume.id.title()} radial traction lands", vertices, faces, tread)
    blocks.parent = axle
    tube(bpy, "Sealed traction motor dish", (0., -width + .002, 0.), (0., width - .002, 0.),
         .052, .052, black, 64, axle)
    tube(bpy, "Hub seal ring", (0., sign * .011, 0.), (0., sign * .0145, 0.),
         .047, .047, accent, 56, axle)
    tube(bpy, "Alloy hub cap", (0., sign * .0145, 0.), (0., sign * .0175, 0.),
         .041, .040, alloy, 56, axle)
    tube(bpy, "Bearing end cap", (0., sign * .0175, 0.), (0., sign * volume.hub_outboard_m, 0.),
         .015, .015, black, 36, axle)
    for index in range(5):
        theta = index * tau / 5
        x, z = .031 * cos(theta), .031 * sin(theta)
        tube(bpy, "Hub mounting screw", (x, sign * .0173, z), (x, sign * .0188, z),
             .0026, .0026, black, 16, axle)
    witness = box(bpy, "Molded hub index", (.027, sign * .0182, .018),
                  (.011, .0010, .0034), accent, .0006, axle)
    witness.rotation_euler.y = -.58
    return axle


def _presentation_caster(bpy, chassis, volume, rubber, alloy, black):
    x, y, z = volume.center_m
    swivel = _rolling_axis(bpy, "Rear caster swivel about +Z", chassis, (x, y, z))
    axle = _rolling_axis(bpy, "Rear caster axle +Y", swivel, (0., 0., 0.))
    radius, width = volume.radius_m, volume.half_width_m
    tube(bpy, "Rear support swivel spindle", (0., 0., .013), (0., 0., .040),
         .008, .008, alloy, 24, swivel)
    for side in (-1., 1.):
        box(bpy, "Small caster fork cheek", (0., side * .010, .009), (.024, .003, .026),
            black, .0015, swivel)
    _profile_tire(bpy, "Profiled caster tire", rubber, axle, (
        (-width, radius - .004), (-width, radius - .002),
        (-.48 * width, radius), (.48 * width, radius),
        (width, radius - .002), (width, radius - .004),
    ))
    tube(bpy, "Caster bearing", (0., -width, 0.), (0., width, 0.),
         .011, .011, alloy, 32, axle)
    return axle


def _machine_wheel_arches(bpy, parts, volume):
    """Machine the casing with the same local envelope used by the new drive wheel."""
    x, y, z = volume.center_m
    sign = np.sign(y)
    inside = abs(y) - volume.half_width_m - .0015
    outside = .232
    bpy.ops.mesh.primitive_cylinder_add(vertices=80, radius=volume.radius_m + .002,
                                       depth=outside - inside,
                                       location=(x, sign * (inside + outside) * .5, z),
                                       rotation=(tau / 4, 0., 0.))
    tool = bpy.context.object
    for part in parts:
        bpy.context.view_layer.objects.active = part
        cut = part.modifiers.new("Wheel arch clearance", "BOOLEAN")
        cut.operation = "DIFFERENCE"
        cut.object = tool
        bpy.ops.object.modifier_apply(modifier=cut.name)
    bpy.data.objects.remove(tool, do_unlink=True)


def _wheel_arch_lining(bpy, chassis, volume, finish):
    x, y, z = volume.center_m
    sign = np.sign(y)
    theta = np.linspace(.04, np.pi - .04, 54)
    radius = volume.radius_m + .0024
    width = (abs(y) - volume.half_width_m - .0014, abs(y) + volume.half_width_m + .0038)
    vertices = [(x + radius * cos(a), sign * v, z + radius * sin(a)) for v in width for a in theta]
    count = len(theta)
    faces = [(i, i + 1, count + i + 1, count + i) for i in range(count - 1)]
    lining = mesh_object(bpy, "Recessed wheelhouse liner", vertices, faces, finish)
    lining.parent = chassis
    for face in lining.data.polygons:
        face.use_smooth = True


def wheel_distance(trajectory):
    """Signed axle travel, from the same samples that drive sound and pose."""
    return wheel_angles(trajectory.time_s, trajectory.wheel_speeds, np.ones(2), np.zeros(2))


@dataclass
class ProductReplay:
    times: np.ndarray
    rates: np.ndarray
    wheel_radii: np.ndarray
    angles: np.ndarray
    wheels: tuple
    disc: object
    rotor_travel: np.ndarray
    mower_light: object
    dock_light: object
    undock_s: float
    charging_start_s: float
    chassis: object = None
    trajectory: object = None
    profile: object = None
    surfaces: tuple = ()
    caster_yaw: np.ndarray | None = None

    def support_at(self, time):
        if self.caster_yaw is None:
            return None
        x, y = (np.interp(time, self.times, pos) for pos in self.trajectory.position_m[:, :2].T)
        yaw = np.interp(time, self.times, self.trajectory.unwrapped_yaw)
        return solve_support(self.profile, (x, y, yaw), self.surfaces,
                             caster_yaw=np.interp(time, self.times, self.caster_yaw))

    def apply(self, time):
        angles = sample_wheel_angles(time, self.times, self.rates, self.wheel_radii, self.angles)
        for wheel, angle in zip(self.wheels, angles, strict=True):
            wheel.rotation_euler.y = angle
        if self.caster_yaw is not None:
            from mathutils import Matrix

            self.wheels[2].parent.rotation_euler.z = np.interp(time, self.times, self.caster_yaw)
            self.chassis.matrix_world = Matrix(self.support_at(time).body_matrix.tolist())
        self.disc.rotation_euler.z = np.interp(time, self.times, self.rotor_travel)
        charging = time < self.undock_s or time >= self.charging_start_s
        self.mower_light.default_value = 0.55 if charging else 0.30
        self.dock_light.default_value = 1.5 + 0.22 * sin(tau * 0.65 * time) if charging else 0.23


def make_product_body(bpy, scene, mower, *, profile=None):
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
    shell_root = chassis
    if profile is not None:
        shell_root = _rolling_axis(bpy, "Tipping allowance for nonstructural outer housing", chassis, (0., 0., 0.))
        shell_root.scale.x = .966
    lower, upper = enclosure_rings(mower)
    if profile is None:
        _loft(bpy, "Elastomer-edged floating impact skirt", lower, graphite, shell_root)
        _loft(bpy, "Sculpted pearl-grey maintenance cover", upper, ivory, shell_root)
    else:
        _lower_housing(bpy, chassis, lower, profile, graphite, soft)
        cover = _loft(bpy, "Sculpted pearl-grey maintenance cover", upper, ivory, shell_root,
                      triangulated_caps=True)
        bpy.context.view_layer.update()
        for volume in profile.wheels[:2]:
            _machine_wheel_arches(bpy, (cover,), volume)
            _wheel_arch_lining(bpy, chassis, volume, soft)

    # Nose and optics stay below the body-mounted point of view.
    box(
        bpy,
        "Recessed panoramic optical surround",
        (0.219, 0.0, 0.143),
        (0.036, 0.190, 0.050),
        soft,
        0.015,
        shell_root,
    )
    box(bpy, "Smoked camera window", (0.235, 0.0, 0.146), (0.009, 0.150, 0.027), optical, 0.010, shell_root)
    for y in (-0.052, 0.0, 0.052):
        r = 0.014 if y == 0 else 0.009
        tube(bpy, "Front sensor aperture", (0.237, y, 0.146), (0.243, y, 0.146), r, r, soft, 28, shell_root)
        tube(
            bpy,
            "Recessed glass element",
            (0.243, y, 0.146),
            (0.245, y, 0.146),
            r * 0.70,
            r * 0.67,
            iris,
            28,
            shell_root,
        )
    for side in (-1, 1):
        lens = box(
            bpy,
            "Thin front running status light",
            (0.211, side * 0.098, 0.119),
            (0.037, 0.025, 0.008),
            running,
            0.004,
            shell_root,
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
        shell_root,
    )
    plate.rotation_euler.y = 0.034
    inset = box(
        bpy,
        "Inset maintenance cover",
        (-0.052, 0.0, 0.230),
        (0.175, 0.116, 0.009),
        graphite,
        0.004,
        shell_root,
    )
    inset.rotation_euler.y = 0.034
    box(
        bpy,
        "Safety stop rubber surround",
        (-0.147, 0.0, 0.226),
        (0.068, 0.049, 0.018),
        soft,
        0.009,
        shell_root,
    )
    box(
        bpy,
        "Red mechanical emergency stop",
        (-0.147, 0.0, 0.240),
        (0.053, 0.034, 0.016),
        warm,
        0.006,
        shell_root,
    )
    box(bpy, "Low navigation pod", (0.017, 0.0, 0.218), (0.083, 0.091, 0.047), graphite, 0.014, shell_root)
    box(
        bpy,
        "Navigation pod optical slit",
        (0.055, 0.0, 0.223),
        (0.012, 0.058, 0.016),
        optical,
        0.006,
        shell_root,
    )
    box(bpy, "Top status glazing", (-0.084, 0.0, 0.237), (0.018, 0.034, 0.003), running, 0.001, shell_root)

    if profile is None:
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
    else:
        finishes = (rubber, tread, alloy, soft, accent)
        wheels = tuple(_presentation_wheel(bpy, chassis, volume, finishes) for volume in profile.wheels[:2])
        wheels += (_presentation_caster(bpy, chassis, profile.wheels[2], rubber, alloy, soft),)
        for side in (-1, 1):
            pad = (profile.contact_x_m, side * profile.contact_half_spacing_m)
            box(bpy, "Sealed forward charge-pad carrier", (*pad, profile.contact_bottom_m + .009),
                (.035, .022, .015), soft, .003, chassis)
            box(bpy, "Mower forward copper charge pad", (*pad, profile.contact_bottom_m + .0015),
                (.022, .013, .003), copper, .0006, chassis)

    bx, by = mower.blade_xy_m
    deck_radius = mower.blade_radius_m
    shroud_radius = (min(deck_radius + .012, mower.width_m / 2 - .001)
                     if profile is None else profile.guard_radius_m)
    if profile is None:
        tube(bpy, "Recessed protective cutting shroud", (bx, by, .038), (bx, by, .047),
             shroud_radius - .001, shroud_radius, soft, 72, chassis)
    else:
        count = 96
        low, high = profile.guard_z_m
        rings = ((shroud_radius - .003, low), (shroud_radius, low + .002),
                 (shroud_radius, high), (shroud_radius - .003, high))
        vertices = [(bx + radius * cos(i * tau / count), by + radius * sin(i * tau / count), z)
                    for radius, z in rings for i in range(count)]
        faces = [(row * count + i, row * count + (i + 1) % count,
                  ((row + 1) % 4) * count + (i + 1) % count, ((row + 1) % 4) * count + i)
                 for row in range(4) for i in range(count)]
        shroud = mesh_object(bpy, "Recessed protective cutting shroud", vertices, faces, soft)
        shroud.parent = chassis
    disc = bpy.data.objects.new("Blade deck animated by sealed rotor envelope", None)
    scene.collection.objects.link(disc)
    disc.parent = chassis
    disc.location = (bx, by, .031 if profile is None else sum(profile.blade_z_m) / 2)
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
    if profile is None:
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
    else:
        # The trimmed annular lips reach the exact effective 140 mm radius.
        low, high = (z - disc.location.z for z in profile.blade_z_m)
        half = asin(.0065 / deck_radius)
        for i in range(3):
            theta = i * tau / 3
            vertices = [(r * cos(a), r * sin(a), z) for z in (low, high)
                        for r in (deck_radius - .033, deck_radius)
                        for a in (theta - half, theta, theta + half)]
            perimeter = (0, 1, 2, 5, 4, 3)
            faces = [perimeter[::-1], tuple(j + 6 for j in perimeter)]
            faces.extend((a, b, b + 6, a + 6) for a, b in
                         zip(perimeter, (*perimeter[1:], perimeter[0]), strict=True))
            blade = mesh_object(bpy, "Measured cutter lip R140", vertices, faces, alloy)
            blade.parent = disc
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


def make_charging_station(bpy, scene, anchor, grade, *, profile=None):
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

    if profile is None:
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
    else:
        # Render the two same load-bearing planes that wheel replay queries.
        for surface in dock_support_surfaces((0., 0., 0.), 0.):
            xy = np.asarray(surface.polygon_xy_m)
            origin = np.asarray(surface.reference_xyz_m)
            z = origin[2] + (xy - origin[:2]) @ surface.gradient
            vertices = np.concatenate((np.column_stack((xy, np.full(len(xy), -.003))),
                                       np.column_stack((xy, z))))
            edges = (0, 1, 2, 3, 0)
            faces = [(3, 2, 1, 0), (4, 5, 6, 7)]
            faces.extend((a, b, b + 4, a + 4) for a, b in zip(edges[:-1], edges[1:], strict=True))
            mesh = mesh_object(bpy, surface.id, vertices.tolist(), faces, polymer)
            mesh.parent = root
        for side in (-1., 1.):
            box(bpy, "Outboard charging guide", (.058, side * .226, .018),
                (.311, .023, .025), polymer, .007, root)
            box(bpy, "Sage guide accent", (.061, side * .224, .029),
                (.092, .011, .003), accent, .001, root)
            x_pos = profile.station_contact_x_m
            lateral = side * profile.contact_half_spacing_m
            top = DOCK_PLATFORM_Z_M + profile.contact_bottom_m
            box(bpy, "Isolated forward spring-pad guide", (x_pos, lateral, .020),
                (.042, .025, .015), soft, .003, root)
            box(bpy, "Front mating charge contact", (x_pos, lateral, top - .003),
                (.022, .013, .006), copper, .0006, root)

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


def product_support_surfaces(bundle, scene, dock_pose, grade):
    """Collect registered load layers, including the visible masonry mowing strip."""
    surfaces = [TerrainSurface("soil", bundle.terrain)]
    base = float(bundle.terrain.height_m[0, 0])
    for record in bundle.manifest["identity"].get("hero_regions", ()):
        elevation = {"paving": .0015, "grass": .0003}.get(record["kind"])
        if elevation is not None:
            points = tuple(map(tuple, record["polygon_xy_m"]))
            surfaces.append(PlanarSurface(record["id"], points, (0., 0., base + elevation)))
    for obj in scene.objects:
        if not obj.name.startswith(("Shadow at the stone joint", "Honed granite edging",
                                    "Pale limestone mowing stones", "Fossil-gray limestone mowing stones")):
            continue
        for face in obj.data.polygons:
            vertices = tuple(obj.matrix_world @ obj.data.vertices[i].co for i in face.vertices)
            poly = tuple((point.x, point.y) for point in vertices)
            surfaces.append(PlanarSurface(obj.name, poly, tuple(vertices[0])))
    return (*surfaces, *dock_support_surfaces(dock_pose, grade))


def make_product(bpy, scene, bundle, description):
    mower = bundle.resolved_config.mower
    identifier = description.get("vehicle_profile_id")
    cut_height = bundle.resolved_config.grass.cut_height_m if identifier == "u09-presentation-280" else None
    profile = resolved_profile(identifier, mower, cut_height_m=cut_height) if identifier else None
    if identifier == "u08-research-408":
        profile = None  # Retain the measured historical construction in this replay.
    chassis, wheels, disc, running = make_product_body(bpy, scene, mower, profile=profile)
    dock_pose = description["dock_pose"]
    grade = float(sample_height(bundle.terrain, np.array([dock_pose[:2]]))[0])
    dock_light = make_charging_station(bpy, scene, dock_pose, grade, profile=profile)
    trajectory = bundle.trajectory
    rotor = bundle.story.rotor_fraction
    t = trajectory.time_s
    rotor_travel = np.r_[0.0, np.cumsum((rotor[:-1] + rotor[1:]) * 0.5 * np.diff(t) * tau * 48)]
    rates = np.asarray(trajectory.wheel_speeds)
    caster_yaw, surfaces = None, ()
    radii = np.full(2, _WHEEL_RADIUS_M)
    if profile is not None:
        caster_yaw, caster_speed = caster_commands(rates, profile.track_m, profile.wheels[-1].center_m[0])
        rates = np.column_stack((rates, caster_speed))
        radii = np.array([wheel.radius_m for wheel in profile.wheels])
        bpy.context.view_layer.update()
        surfaces = product_support_surfaces(bundle, scene, dock_pose, grade)
    replay = ProductReplay(
        t, rates, radii, wheel_angles(t, rates, radii, np.zeros(len(radii))), wheels, disc,
        rotor_travel, running, dock_light, float(description["undock_s"]),
        float(description["charging_start_s"]), chassis, trajectory, profile, surfaces, caster_yaw,
    )
    return chassis, replay
