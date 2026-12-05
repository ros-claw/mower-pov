"""Original short-haired terrier, released under the project's GPL-3.0-or-later.

The rest mesh is a voxel union of anatomical profiles in metres. The +X axis
points towards the nose. Explicit weight ramps blend neighbouring bones at
each joint. The soles and facial details have rigid weights so they retain
their shape. Groom vertices inherit the skin weights at their roots.
"""

from dataclasses import dataclass

import numpy as np

from ..actors.gait import DOG_LEGS, SOLE_TO_ANKLE_M, STANCE_FRACTION, STRIDE_M, solve_knee


def _ease(start, end, values):
    u = np.clip((values - start) / (end - start), 0., 1.)
    return u * u * (3. - 2. * u)


def _sweep(sections, segments=24, side=(0., 1., 0.)):
    """Closed elliptical profiles with the first radius across the animal."""
    sections = np.asarray(sections)
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(sections[:, :3], axis=0), axis=1))]
    slopes = np.gradient(sections, distances, axis=0)
    t = np.arange(5)[:, None] / 5.
    curved = []
    for i, span in enumerate(np.diff(distances)):
        curved.append(((2 * t**3 - 3 * t**2 + 1) * sections[i]
                       + (t**3 - 2 * t**2 + t) * span * slopes[i]
                       + (-2 * t**3 + 3 * t**2) * sections[i + 1]
                       + (t**3 - t**2) * span * slopes[i + 1]))
    sections = np.vstack((*curved, sections[-1:]))
    centers, radii = sections[:, :3], sections[:, 3:]
    radii = radii.clip(.001, None)
    tangent = np.gradient(centers, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    across = np.broadcast_to(side, tangent.shape).copy()
    across -= (across * tangent).sum(axis=1, keepdims=True) * tangent
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    depth = np.cross(tangent, across)
    angles = np.arange(segments) * (2 * np.pi / segments)
    vertices = (centers[:, None, :] + (radii[:, :1] * np.cos(angles))[:, :, None] * across[:, None, :]
                + (radii[:, 1:] * np.sin(angles))[:, :, None] * depth[:, None, :])
    faces = [(i * segments + j, i * segments + (j + 1) % segments,
              (i + 1) * segments + (j + 1) % segments, (i + 1) * segments + j)
             for i in range(len(sections) - 1) for j in range(segments)]
    faces += [tuple(reversed(range(segments))), tuple(range((len(sections) - 1) * segments,
                                                           len(sections) * segments))]
    return vertices.reshape(-1, 3), faces


def _bone_specs():
    bones = {
        "pelvis": ((-.206, 0., .385), (-.092, 0., .396), None),
        "spine": ((-.092, 0., .396), (.082, 0., .400), "pelvis"),
        "chest": ((.082, 0., .400), (.206, 0., .406), "spine"),
        "neck": ((.206, 0., .406), (.284, 0., .491), "chest"),
        "head": ((.284, 0., .490), (.420, 0., .478), "neck"),
        "tail": ((-.252, 0., .410), (-.371, 0., .468), "pelvis"),
        "tail_tip": ((-.371, 0., .468), (-.509, 0., .511), "tail"),
    }
    for sign in (-1, 1):
        bones[f"ear{sign:+}"] = ((.279, sign * .055, .545), (.270, sign * .103, .473), "head")
    for spec in DOG_LEGS:
        hip = np.array([spec.x, spec.y * .79, .341])
        ankle = np.array([spec.x, spec.y, SOLE_TO_ANKLE_M])
        knee = solve_knee(hip, ankle, spec)
        bones[spec.name + ".upper"] = (hip, knee, "chest" if spec.x > 0 else "pelvis")
        bones[spec.name + ".lower"] = (knee, ankle, spec.name + ".upper")
        bones[spec.name + ".paw"] = (ankle, ankle + [.052, 0., 0.], spec.name + ".lower")
    return bones


def _anatomy(bones):
    trunk = [
        (-.301, 0., .376, .009, .015), (-.280, 0., .366, .067, .063),
        (-.248, 0., .363, .092, .088), (-.202, 0., .362, .103, .095),
        (-.143, 0., .373, .096, .087), (-.085, 0., .386, .078, .073),
        (-.023, 0., .383, .080, .076), (.035, 0., .370, .095, .094),
        (.096, 0., .367, .107, .106), (.149, 0., .367, .103, .113),
        (.196, 0., .386, .089, .098), (.234, 0., .398, .072, .075),
        (.267, 0., .402, .047, .045), (.278, 0., .407, .011, .014),
    ]
    neck = [
        (.136, 0., .346, .046, .047), (.173, 0., .382, .082, .077),
        (.211, 0., .420, .074, .075), (.242, 0., .447, .066, .066),
        (.264, 0., .471, .060, .063), (.284, 0., .497, .056, .053),
        (.303, 0., .517, .024, .026),
    ]
    head = [
        (.215, 0., .490, .009, .015), (.237, 0., .495, .045, .049),
        (.264, 0., .506, .063, .057), (.292, 0., .510, .070, .059),
        (.313, 0., .506, .072, .053), (.336, 0., .498, .066, .048),
        (.352, 0., .485, .059, .041), (.374, 0., .473, .053, .033),
        (.399, 0., .470, .046, .028), (.422, 0., .471, .039, .023),
        (.438, 0., .474, .030, .019), (.449, 0., .475, .015, .013),
    ]
    tail = [
        (-.247, 0., .410, .033, .032), (-.288, 0., .425, .031, .032),
        (-.330, -.004, .443, .025, .027), (-.372, -.007, .461, .021, .024),
        (-.414, -.005, .480, .018, .020), (-.455, .002, .499, .013, .015),
        (-.481, .010, .518, .009, .012), (-.497, .016, .531, .004, .005),
        (-.501, .019, .535, .002, .002),
    ]
    profiles = [(trunk, (0., 1., 0.)), (neck, (0., 1., 0.)),
                (head, (0., 1., 0.)), (tail, (0., 1., 0.))]
    for sign in (-1, 1):
        tilt = .004 * sign
        ear = [
            (.273, sign * .044, .545, .025, .014),
            (.270, sign * .066, .552 + tilt, .036, .013),
            (.271, sign * .086, .549 + tilt, .037, .011),
            (.276, sign * .102, .535 + tilt, .031, .009),
            (.277, sign * .110, .514 + tilt, .024, .007),
            (.274, sign * .108, .492 + tilt, .017, .006),
            (.269, sign * .100, .478 + tilt, .009, .004),
            (.266, sign * .096, .473 + tilt, .003, .0025),
        ]
        profiles.append((ear, (1., 0., 0.)))
    for spec in DOG_LEGS:
        hip, knee, _ = bones[spec.name + ".upper"]
        _, ankle, _ = bones[spec.name + ".lower"]
        # Upper volume extends into the shoulder or haunch. Forelegs are more
        # columnar than the broad haunch and swept rear hock.
        front = spec.x > 0
        upper = knee - hip
        lower = ankle - knee
        shoulder = hip - .27 * upper
        side = (0., 1., 0.)
        profiles.append(([
            (*shoulder, .035, .051), (*hip, .044 if front else .053, .067 if front else .081),
            (*(hip + .28 * upper), .036 if front else .046, .054 if front else .069),
            (*(hip + .64 * upper), .028 if front else .034, .036 if front else .044),
            (*knee, .024, .025), (*(knee + .18 * lower), .022, .024),
            (*(knee + .44 * lower), .020, .021),
            (*(knee + .73 * lower), .0165, .018), (*ankle, .018, .019),
            (*(ankle + .060 * lower), .016, .016),
        ], side))
        x, y, _ = ankle
        profiles.append(([
            (x - .031, y, .019, .009, .010), (x - .019, y, .019, .020, .020),
            (x, y, .019, .025, .022), (x + .019, y, .017, .028, .020),
            (x + .035, y, .015, .026, .016), (x + .044, y, .014, .019, .013),
            (x + .051, y, .014, .007, .007),
        ], side))
    return profiles


def _build_surface(bpy, bones, coat):
    import bmesh

    from .blender_scene import mesh_object

    vertices, faces = [], []
    for sections, side in _anatomy(bones):
        points, polygons = _sweep(sections, side=side)
        faces.extend([[len(vertices) + i for i in face] for face in polygons])
        vertices.extend(points.tolist())
    source = mesh_object(bpy, "Terrier anatomical volumes", vertices, faces, coat)
    mesh = bmesh.new()
    mesh.from_mesh(source.data)
    bmesh.ops.recalc_face_normals(mesh, faces=list(mesh.faces))
    mesh.to_mesh(source.data)
    mesh.free()
    bpy.context.view_layer.objects.active = source
    source.data.remesh_voxel_size = .0042
    bpy.ops.object.voxel_remesh()
    smooth = source.modifiers.new("Smooth the anatomical union", 'SMOOTH')
    smooth.factor, smooth.iterations = .95, 6
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    source.name = "Terrier continuous skin"
    source.data.name = "Welded terrier skin"
    points = np.empty(len(source.data.vertices) * 3, dtype=np.float32)
    source.data.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3).astype(np.float64)
    points[:, 2] = np.maximum(points[:, 2] - .002 * (1. - _ease(.003, .023, points[:, 2])), 0.)
    x, y, z = points.T
    for leg in DOG_LEGS:
        front = _ease(leg.x + .014, leg.x + .039, x) * _ease(.009, .025, z)
        front *= 1. - _ease(leg.x + .051, leg.x + .061, x)
        width = (y - leg.y) / .029
        grooves = (.5 + .5 * np.cos(4. * np.pi * width)) ** 3
        z -= .0036 * front * (1. - _ease(.029, .046, z)) * grooves * (np.abs(width) < 1.)
    source.data.vertices.foreach_set("co", points.astype(np.float32).ravel())
    source.data.update()
    source.data.polygons.foreach_set("use_smooth", np.ones(len(source.data.polygons), dtype=bool))
    return source, points


def _skin_weights(points, bones):
    x, y, z = points.T
    weights = {name: np.zeros(len(points)) for name in bones}
    pelvis = 1. - _ease(-.190, -.049, x)
    chest = _ease(-.040, .166, x)
    weights["pelvis"] = pelvis
    weights["spine"] = (1. - pelvis) * (1. - chest)
    weights["chest"] = (1. - pelvis) * chest
    neck = _ease(.152, .280, x) * _ease(.335, .458, z)
    head = np.maximum(_ease(.255, .347, x), _ease(.473, .536, z) * _ease(.202, .269, x))
    tail = (1. - _ease(-.345, -.272, x)) * _ease(.350, .428, z)
    tip = 1. - _ease(-.452, -.341, x)
    for name in ("pelvis", "spine", "chest"):
        weights[name] *= (1. - neck) * (1. - head) * (1. - tail)
    weights["neck"] = neck * (1. - head)
    weights["head"] = head
    weights["tail"] = tail * (1. - tip)
    weights["tail_tip"] = tail * tip

    for sign in (-1, 1):
        ear = (_ease(.063, .095, y * sign) * (1. - _ease(.286, .319, x))
               * _ease(.460, .491, z))
        for name in ("head", "neck", "chest"):
            weights[name] *= 1. - ear
        weights[f"ear{sign:+}"] = ear

    # Estimate ownership using distance to each limb in the rest surface.
    # Falloff keeps the opposite knee from pulling on the stifle.
    def segment_distance(start, end):
        axis = end - start
        t = np.clip(((points - start) @ axis) / (axis @ axis), 0., 1.)
        return ((points - start - t[:, None] * axis) ** 2).sum(axis=1)

    distances = []
    for spec in DOG_LEGS:
        hip, knee, _ = bones[spec.name + ".upper"]
        _, ankle, _ = bones[spec.name + ".lower"]
        distances.append(np.minimum(segment_distance(hip, knee), segment_distance(knee, ankle)))
    distances = np.column_stack(distances)
    limb_mix = np.exp(-(distances - distances.min(axis=1, keepdims=True)) / .00065)
    limb_mix[limb_mix < .001] = 0.
    limb_mix /= limb_mix.sum(axis=1, keepdims=True)
    region = _ease(.023, .083, np.abs(y)) * np.maximum(1 - _ease(-.135, -.052, x), _ease(-.044, .069, x))
    leg_share = np.maximum(region * (1 - _ease(.218, .408, z)), 1 - _ease(.212, .263, z))
    for i, spec in enumerate(DOG_LEGS):
        name = spec.name
        knee = bones[name + ".upper"][1]
        share = leg_share * limb_mix[:, i]
        upper = _ease(knee[2] - .032, knee[2] + .046, z)
        # Keep the sole and digits rigid all swing long.
        paw = 1. - _ease(.050, .104, z)
        weights[name + ".upper"] = share * upper
        weights[name + ".lower"] = share * (1. - upper) * (1. - paw)
        weights[name + ".paw"] = share * (1. - upper) * paw
    for name in ("pelvis", "spine", "chest", "neck", "head", "tail", "tail_tip", "ear-1", "ear+1"):
        weights[name] *= 1. - leg_share
    values = np.column_stack(list(weights.values()))
    values /= values.sum(axis=1, keepdims=True)
    return values


def _bind(mesh, rig, weights):
    """Assign normalized weights with 1/1024 precision and bounded Blender calls."""
    names = tuple(weights)
    values = np.column_stack(tuple(weights.values()))
    quantized = np.rint(values * 1024).astype(np.int16)
    quantized[np.arange(len(values)), values.argmax(axis=1)] += 1024 - quantized.sum(axis=1)
    for name, column in zip(names, quantized.T):
        group = mesh.vertex_groups.new(name=name)
        indices = np.flatnonzero(column)
        indices = indices[np.argsort(column[indices], kind="stable")]
        breaks = np.flatnonzero(np.diff(column[indices])) + 1
        for equal in np.split(indices, breaks):
            if len(equal):
                group.add(equal.tolist(), float(column[equal[0]]) / 1024., "REPLACE")
    mesh.parent = rig
    deform = mesh.modifiers.new("Terrier armature skinning", 'ARMATURE')
    deform.object = rig
    deform.use_deform_preserve_volume = True


def _coat_colors(vertices):
    x, y, z = vertices.T
    marbling = (.53 * np.sin(41 * x - 39 * y + 32 * z) + .27 * np.sin(81 * z + 75 * y)
                + .20 * np.sin(118 * x + 81 * y - 45 * z))
    saddle = 1. - _ease(.78, 1.09, ((x + .185) / .272) ** 2 + ((z - .452) / .121) ** 2
                       + .17 * marbling + .27 * y)
    tail = (1. - _ease(-.315, -.230, x)) * _ease(.391, .436, z)
    tail_tip = 1. - _ease(-.455, -.422, x + .005 * marbling)
    bib = _ease(.132, .232, x + .012 * marbling) * (1. - _ease(.394, .458, z))
    bib *= 1. - _ease(.033, .091, np.abs(y))
    blaze = (1. - _ease(.013, .023, np.abs(y + .006 * np.sin(25 * x + 18 * z))))
    blaze *= _ease(.291, .357, x) * _ease(.487, .511, z)
    ear = _ease(.065, .104, np.abs(y)) * _ease(.457, .485, z) * (1. - _ease(.290, .332, x))
    muzzle = _ease(.353, .419, x) * (1. - _ease(.467, .495, z + .007 * marbling))
    paws = 1. - _ease(.055, .089, z + .013 * marbling + .12 * y)
    base = np.asarray([.321, .141, .053])
    cream = np.asarray([.58, .465, .335])
    dark = np.asarray([.076, .041, .022])
    mixed = base + np.maximum(saddle, tail * .86)[:, None] * (dark - base)
    mixed += np.maximum.reduce([bib, paws, muzzle, blaze, tail_tip])[:, None] * (cream - mixed)
    mixed += ear[:, None] * (np.asarray([.127, .050, .026]) - mixed)
    lip_height = .445 + .019 * _ease(.365, .444, x)
    lip = ((1. - _ease(.0012, .0047, np.abs(z - lip_height)))
           * _ease(.351, .381, x) * (1. - _ease(.436, .456, x))
           * _ease(.018, .031, np.abs(y)))
    mixed += .76 * lip[:, None] * (np.asarray([.029, .015, .010]) - mixed)
    mixed *= (.92 + .13 * marbling + .053 * np.sin(113 * x + 134 * z - 67 * y))[:, None]
    return mixed


def _color_attribute(obj, colors):
    attribute = obj.data.color_attributes.new(name="Coat", type="FLOAT_COLOR", domain="POINT")
    attribute.data.foreach_set("color", np.column_stack((colors, np.ones(len(colors)))).astype("f").ravel())


def _groom(bpy, surface, rig, coat, points, weights, bone_names, colors, seed):
    """Short tapered fibres swept with the coat and deformed with their roots."""
    from .blender_scene import mesh_object

    rng = np.random.default_rng([seed, 613])
    surface.data.calc_loop_triangles()
    indices = np.asarray([tuple(t.vertices) for t in surface.data.loop_triangles])
    triangles = points[indices]
    centers = triangles.mean(axis=1)
    # Leave the sole, muzzle margins and eyelids free from silhouette hairs.
    mask = (centers[:, 2] > .023) & (centers[:, 0] < .440)
    eyes = ((np.abs(centers[:, 0] - .326) < .018) & (np.abs(centers[:, 2] - .502) < .013)
            & (np.abs(centers[:, 1]) > .052))
    indices, triangles = indices[mask & ~eyes], triangles[mask & ~eyes]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    choice = rng.choice(len(indices), 32000, p=areas / areas.sum())
    normals = cross[choice] / areas[choice, None]
    uv = rng.random((len(choice), 2))
    uv = np.where(uv.sum(axis=1, keepdims=True) > 1, 1 - uv, uv)
    factors = np.column_stack((1. - uv.sum(axis=1), uv))
    triangle_ids = indices[choice]
    roots = np.einsum("ij,ijk->ik", factors, points[triangle_ids])
    fur_weights = np.einsum("ij,ijk->ik", factors, weights[triangle_ids])
    fur_colors = np.einsum("ij,ijk->ik", factors, colors[triangle_ids])
    flow = np.broadcast_to([-.88, 0., -.37], normals.shape).copy()
    flow[roots[:, 0] > .337] = (.87, 0., -.19)
    flow[roots[:, 2] < .215] = (-.07, 0., -.98)
    ears = (np.abs(roots[:, 1]) > .085) & (roots[:, 2] > .470)
    flow[ears] = (-.19, 0., -.93)
    flow -= (flow * normals).sum(axis=1, keepdims=True) * normals
    direction = flow + .33 * normals + rng.normal(0., .12, flow.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    x, y, z = roots.T
    ruff = _ease(.151, .233, x) * (1. - _ease(.316, .351, x)) * (1. - _ease(.451, .487, z))
    brushed = .5 + .5 * np.sin(79 * x - 163 * y + 55 * z)
    length = rng.uniform(.0026, .0088, len(roots)) * (.82 + .32 * brushed + .85 * ruff)
    length *= np.where(x > .333, .57, np.where(x < -.301, 1.37, 1.))
    length = length[:, None]
    width = np.cross(direction, normals)
    width *= rng.uniform(.000087, .000214, (len(roots), 1))
    tip = roots + length * direction
    mid = roots + .47 * length * direction + .07 * length * normals
    vertices = np.stack((roots - width, roots + width, mid + .62 * width, mid - .62 * width, tip), axis=1)
    starts = np.arange(len(roots))[:, None] * 5
    faces = (starts + [0, 1, 2, 3]).tolist() + (starts + [3, 2, 4]).tolist()
    fibers = mesh_object(bpy, "Terrier short coat fibres", vertices.reshape(-1, 3).tolist(),
                         faces, coat)
    fur_colors *= rng.uniform(.54, 1.27, (len(roots), 1))
    _color_attribute(fibers, np.repeat(fur_colors, 5, axis=0))
    _bind(fibers, rig, dict(zip(bone_names, np.repeat(fur_weights, 5, axis=0).T)))


def _rig(bpy, bones):
    from mathutils import Vector

    data = bpy.data.armatures.new("Terrier skeleton")
    rig = bpy.data.objects.new("Terrier · analytic IK armature", data)
    bpy.context.scene.collection.objects.link(rig)
    rig.show_in_front = True
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for name, (start, end, parent) in bones.items():
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = start, end
        if parent:
            bone.parent = data.edit_bones[parent]
        bone.align_roll(Vector((0., 1., 0.)))
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def _details(bpy, rig):
    from mathutils import Matrix

    from .blender_life import _sphere
    from .blender_scene import material

    nose = material(bpy, "Terrier wet nose", (.025, .017, .014), .36,
                    surface_noise=(322., .34, .0011))
    nostril = material(bpy, "Terrier nostrils", (.010, .006, .005), .68)
    socket = material(bpy, "Terrier thin dark eyelids", (.059, .025, .016), .66)
    iris = material(bpy, "Terrier brown iris", (.067, .029, .012), .26)
    pupil = material(bpy, "Terrier dark cornea", (.011, .006, .004), .19)
    spheres = [
        ("Leathery nose", (.447, 0., .477), (.017, .031, .015), nose),
    ]
    for sign in (-1, 1):
        spheres.extend([
            ("Nostril", (.460, .015 * sign, .480), (.0033, .0063, .0024), nostril),
            ("Eye rim", (.324, .065 * sign, .507), (.0152, .0068, .0087), socket),
            ("Brown iris", (.328, .067 * sign, .507), (.0104, .0063, .0072), iris),
            ("Reflective pupil", (.330, .071 * sign, .5072), (.0069, .0036, .0062), pupil),
        ])
    for name, location, scale, mat in spheres:
        detail = _sphere(bpy, name, None, location, scale, mat)
        detail.data.transform(Matrix.Translation(location) @ Matrix.Diagonal((*scale, 1.)))
        detail.matrix_basis = Matrix.Identity(4)
        _bind(detail, rig, {"head": np.ones(len(detail.data.vertices))})


@dataclass
class SkinnedDog:
    rig: object
    surface: object
    bones: dict

    def apply(self, gait):
        from mathutils import Matrix, Vector

        def turn(origin, axis, angle):
            return (Matrix.Translation(origin) @ Matrix.Rotation(angle, 4, axis)
                    @ Matrix.Translation(-Vector(origin)))

        root = gait.root
        self.rig.location = (*root.xy, gait.body_z)
        self.rig.rotation_euler[2] = root.heading
        phase = root.distance * (2 * np.pi / STRIDE_M)
        moving = root.moving
        rest = self.rig.data.bones
        transforms = {
            "pelvis": turn(self.bones["pelvis"][0], 'X', .030 * moving * np.sin(phase)),
            "spine": turn(self.bones["spine"][0], 'Z', .023 * moving * np.sin(phase - .42)),
            "chest": turn(self.bones["chest"][0], 'Y', -.020 * moving * np.cos(2 * phase)),
            "neck": turn(self.bones["neck"][0], 'Y', .025 * moving * np.sin(2 * phase - .35)),
            "head": (turn(self.bones["head"][0], 'Z', .110 + .025 * moving * np.sin(phase))
                     @ turn(self.bones["head"][0], 'Y', .022 + .038 * moving * np.sin(2 * phase))),
            "tail": turn(self.bones["tail"][0], 'Z', (.09 + .16 * moving) * np.sin(phase - .50)),
            "tail_tip": turn(self.bones["tail_tip"][0], 'Z', .12 * moving * np.sin(phase - 1.1)),
            "ear-1": turn(self.bones["ear-1"][0], 'Y', .11 * moving * np.sin(2 * phase)),
            "ear+1": turn(self.bones["ear+1"][0], 'Y', .11 * moving * np.sin(2 * phase + .40)),
        }
        targets, motion = {}, {}
        for name, transform in transforms.items():
            _, _, parent = self.bones[name]
            motion[name] = motion.get(parent, Matrix.Identity(4)) @ transform
            targets[name] = motion[name] @ rest[name].matrix_local
        for spec in DOG_LEGS:
            name, leg = spec.name, gait.legs[spec.name]
            joints = (leg.hip, leg.knee, leg.ankle)
            for suffix, start, end in zip((".upper", ".lower"), joints, joints[1:]):
                full_name = name + suffix
                direction = (Vector(end) - Vector(start)).normalized()
                z_axis = Vector((0., 1., 0.))
                z_axis = (z_axis - z_axis.dot(direction) * direction).normalized()
                x_axis = direction.cross(z_axis)
                matrix = Matrix((x_axis, direction, z_axis)).transposed().to_4x4()
                matrix.translation = start
                targets[full_name] = matrix
            paw = name + ".paw"
            targets[paw] = rest[paw].matrix_local.copy()
            if not leg.planted:
                step = (root.distance / STRIDE_M + spec.phase) % 1.
                flight = (step - STANCE_FRACTION) / (1. - STANCE_FRACTION)
                pitch = (.82 - 1.65 * flight) * np.sin(np.pi * flight) ** 2
                targets[paw] = Matrix.Rotation(pitch, 4, 'Y') @ targets[paw]
            targets[paw].translation = leg.ankle

        # Convert the solved global pose into bone-local channels. This avoids
        # a pose update between each parent and child and keeps bones unscaled.
        for name, target in targets.items():
            _, _, parent = self.bones[name]
            bone = self.rig.pose.bones[name]
            if parent:
                bone.matrix_basis = rest[name].convert_local_to_pose(
                    target, rest[name].matrix_local, parent_matrix=targets[parent],
                    parent_matrix_local=rest[parent].matrix_local, invert=True)
            else:
                bone.matrix_basis = rest[name].matrix_local.inverted() @ target


def make_dog(bpy, seed):
    from .blender_scene import material

    bones = _bone_specs()
    rig = _rig(bpy, bones)
    coat = material(bpy, "Terrier coarse tricolor coat", (.321, .141, .053), .73)
    nodes, links = coat.node_tree.nodes, coat.node_tree.links
    attribute = nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = "Coat"
    principled = nodes.get("Principled BSDF")
    coords = nodes.new("ShaderNodeTexCoord")
    stretch = nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (2.70, 5.5, 4.4)
    links.new(coords.outputs["Generated"], stretch.inputs[0])
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 56.
    grain.inputs["Detail"].default_value = 2.
    links.new(stretch.outputs["Vector"], grain.inputs["Vector"])
    tones = nodes.new("ShaderNodeValToRGB")
    tones.color_ramp.elements[0].position = .18
    tones.color_ramp.elements[0].color = (.57, .53, .48, 1.)
    tones.color_ramp.elements[1].position = .81
    tones.color_ramp.elements[1].color = (1.20, 1.15, 1.09, 1.)
    links.new(grain.outputs["Fac"], tones.inputs["Fac"])
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.
    links.new(attribute.outputs["Color"], mix.inputs[1])
    links.new(tones.outputs["Color"], mix.inputs[2])
    links.new(mix.outputs[0], principled.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .27
    bump.inputs["Distance"].default_value = .00125
    links.new(grain.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], principled.inputs["Normal"])
    principled.inputs["Sheen Weight"].default_value = .25
    principled.inputs["Sheen Tint"].default_value = (.61, .43, .26, 1.)
    principled.inputs["Sheen Roughness"].default_value = .51
    surface, points = _build_surface(bpy, bones, coat)
    weights = _skin_weights(points, bones)
    colors = _coat_colors(points)
    _color_attribute(surface, colors)
    _bind(surface, rig, dict(zip(bones, weights.T)))
    _groom(bpy, surface, rig, coat, points, weights, tuple(bones), colors, seed)
    _details(bpy, rig)
    return SkinnedDog(rig, surface, bones)
