"""Original short-haired family dog, released under the project's GPL-3.0-or-later.

The rest mesh is a voxel union of anatomical profiles in metres. The +X axis
points towards the nose. Explicit weight ramps blend neighbouring bones at
each joint. The soles and facial details have rigid weights so they retain
their shape. Curve roots attach to the evaluated skin through a rest UV atlas.
"""

from dataclasses import dataclass

import numpy as np

from ..actors import gait as dog_gait
from ..actors.gait import DOG_LEGS, STANCE_FRACTION, STRIDE_M
from .blender_dog_legacy import _bind, _color_attribute, _ease, _rig, _sweep


def _bone_specs():
    bones = {
        "pelvis": ((-.206, 0., .385), (-.092, 0., .396), None),
        "spine": ((-.092, 0., .396), (.082, 0., .400), "pelvis"),
        "chest": ((.082, 0., .400), (.206, 0., .406), "spine"),
        "neck": ((.206, 0., .406), (.284, 0., .491), "chest"),
        "head": ((.284, 0., .490), (.414, 0., .478), "neck"),
        "tail": ((-.252, 0., .410), (-.350, 0., .468), "pelvis"),
        "tail_tip": ((-.350, 0., .468), (-.449, 0., .511), "tail"),
    }
    for sign in (-1, 1):
        bones[f"ear{sign:+}"] = ((.279, sign * .055, .545), (.270, sign * .103, .473), "head")
    for spec in dog_gait.DOG_WALK_LEGS:
        leg = dog_gait.neutral_dog_leg(spec)
        hip, knee, ankle = map(np.asarray, (leg.hip, leg.knee, leg.ankle))
        hock = None if leg.hock is None else np.asarray(leg.hock)
        bones[spec.name + ".upper"] = (hip, knee, "chest" if spec.x > 0 else "pelvis")
        lower = spec.name + ".lower"
        bones[lower] = (knee, ankle if hock is None else hock, spec.name + ".upper")
        if hock is not None:
            bones[spec.name + ".hock"] = (hock, ankle, lower)
        bones[spec.name + ".paw"] = (ankle, ankle + [.052, 0., 0.],
                                     lower if hock is None else spec.name + ".hock")
    return bones


def _fit_distal_profile(x):
    """Fit the muzzle and tail inside the sealed 0.46 m actor envelope."""
    return x + .056 * _ease(-.290, -.500, x) - .020 * _ease(.390, .464, x)


def _anatomy(bones):
    trunk = [
        (-.292, 0., .384, .015, .021), (-.276, 0., .378, .048, .051),
        (-.247, 0., .370, .077, .077), (-.205, 0., .368, .092, .092),
        (-.149, 0., .375, .092, .083), (-.098, 0., .388, .084, .073),
        (-.046, 0., .381, .091, .081), (.012, 0., .365, .104, .105),
        (.071, 0., .360, .105, .108), (.124, 0., .364, .106, .118),
        (.187, 0., .369, .085, .108), (.231, 0., .386, .064, .087),
        (.267, 0., .402, .047, .045), (.278, 0., .407, .011, .014),
    ]
    neck = [
        (.139, 0., .331, .040, .045), (.183, 0., .374, .074, .080),
        (.211, 0., .414, .072, .078), (.238, 0., .442, .063, .069),
        (.264, 0., .468, .052, .063), (.283, 0., .491, .051, .049),
        (.302, 0., .512, .023, .027),
    ]
    head = [
        (.218, 0., .491, .009, .012), (.240, 0., .498, .048, .044),
        (.269, 0., .506, .063, .061), (.296, 0., .506, .065, .063),
        (.315, 0., .503, .065, .057), (.332, 0., .494, .061, .051),
        (.351, 0., .483, .051, .042), (.367, 0., .469, .047, .033),
        (.388, 0., .466, .042, .032), (.415, 0., .469, .037, .027),
        (.438, 0., .473, .032, .021), (.449, 0., .474, .017, .014),
    ]
    tail = [
        (-.233, 0., .409, .034, .027), (-.284, 0., .417, .029, .030),
        (-.330, -.004, .431, .022, .027), (-.372, -.007, .450, .019, .023),
        (-.414, -.005, .480, .018, .020), (-.455, .002, .499, .013, .015),
        (-.481, .010, .518, .009, .012), (-.497, .016, .531, .004, .005),
        (-.501, .019, .535, .002, .002),
    ]
    profiles = [(trunk, (0., 1., 0.)), (neck, (0., 1., 0.)),
                (head, (0., 1., 0.)), (tail, (0., 1., 0.))]
    for sign in (-1, 1):
        tilt = .004 * sign
        ear = [
            (.271, sign * .041, .542, .022, .012),
            (.261, sign * .062, .542 + tilt, .033, .010),
            (.248, sign * .078, .530 + tilt, .040, .008),
            (.247, sign * .085, .508 + tilt, .038, .007),
            (.248, sign * .091, .482 + tilt, .032, .007),
            (.254, sign * .091, .460 + tilt, .027, .006),
            (.264, sign * .086, .445 + tilt, .015, .005),
            (.274, sign * .082, .439 + tilt, .004, .0025),
        ]
        profiles.append((ear, (1., 0., 0.)))
    for spec in dog_gait.DOG_WALK_LEGS:
        hip, knee, _ = bones[spec.name + ".upper"]
        _, lower_end, _ = bones[spec.name + ".lower"]
        ankle, _, _ = bones[spec.name + ".paw"]
        # The front arm grows out of the chest and narrows to a long, almost
        # straight forearm. The rear has a broad thigh, low hock and short metatarsus.
        front = spec.x > 0
        upper = knee - hip
        lower = lower_end - knee
        inward = np.array([0., -.022 * np.sign(hip[1]), 0.])
        shoulder = hip - .61 * upper + inward + [-.018, 0., 0.]
        side = (0., 1., 0.)
        sections = [
            (*shoulder, .020, .027),
            (*(hip + .53 * inward), .034 if front else .041, .053 if front else .060),
            (*(hip + .29 * upper + .24 * inward), .029 if front else .039, .045 if front else .051),
            (*(hip + .65 * upper), .024 if front else .033, .033 if front else .043),
            (*knee, .021, .022 if front else .029),
            (*(knee + .25 * lower), .019 if front else .022, .020 if front else .026),
            (*(knee + .66 * lower), .0165, .0175 if front else .019),
        ]
        if not front:
            metatarsus = ankle - lower_end
            sections += [(*lower_end, .017, .017),
                         (*(lower_end + .40 * metatarsus), .015, .014)]
        sections += [(*ankle, .017, .019),
                     (*(ankle + .010 * (ankle - knee) / np.linalg.norm(ankle - knee)), .013, .014)]
        profiles.append((sections, side))
        x, y, _ = ankle
        profiles.append(([
            (x - .027, y, .020, .008, .010), (x - .017, y, .020, .018, .019),
            (x, y, .019, .023, .022), (x + .017, y, .017, .025, .020),
            (x + .029, y, .015, .023, .017), (x + .036, y, .014, .016, .012),
            (x + .041, y, .014, .007, .007),
        ], side))
    return profiles


def _build_surface(bpy, bones, coat):
    import bmesh

    from .blender_scene import mesh_object

    vertices, faces = [], []
    for sections, side in _anatomy(bones):
        points, polygons = _sweep(sections, side=side)
        points[:, 0] = _fit_distal_profile(points[:, 0])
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
    smooth.factor, smooth.iterations = .95, 12
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    source.name = "Terrier continuous skin"
    source.data.name = "Welded terrier skin"
    points = np.empty(len(source.data.vertices) * 3, dtype=np.float32)
    source.data.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3).astype(np.float64)
    points[:, 2] = np.maximum(points[:, 2] - .002 * (1. - _ease(.003, .023, points[:, 2])), 0.)
    x, y, z = points.T
    side_mask = _ease(.024, .063, np.abs(y))
    orbit_shift = np.sign(y) * .0007
    orbital = np.exp(-(((x - .329 - orbit_shift) / .016) ** 2 + ((z - .509) / .010) ** 2))
    cheek = np.exp(-(((x - .316) / .027) ** 2 + ((z - .472) / .022) ** 2))
    brow = np.exp(-(((x - .327) / .020) ** 2 + ((z - .521) / .006) ** 2))
    lip_height = .441 + .024 * _ease(.352, .445, x)
    lip = np.exp(-((z - lip_height) / .0033) ** 2)
    lip *= _ease(.337, .363, x) * (1. - _ease(.433, .456, x))
    shoulder = np.exp(-(((x - .151) / .049) ** 2 + ((z - .307) / .057) ** 2))
    rump = np.exp(-(((x + .196) / .063) ** 2 + ((z - .311) / .052) ** 2))
    y += np.sign(y) * side_mask * (.005 * cheek + .0031 * brow - .0066 * orbital
                                  + .0029 * shoulder + .0044 * rump)
    y -= np.sign(y) * _ease(.010, .031, np.abs(y)) * .004 * lip

    pinna = np.exp(-(((x - .251) / .026) ** 2 + ((z - .483) / .031) ** 2))
    pinna_rim = np.exp(-(((x - .270 + .16 * (z - .487)) / .009) ** 2
                         + ((z - .487) / .033) ** 2))
    y += np.sign(y) * _ease(.068, .085, np.abs(y)) * (.0031 * pinna_rim - .0049 * pinna)
    for leg in dog_gait.DOG_WALK_LEGS:
        ankle = bones[leg.name + ".paw"][0]
        front = _ease(ankle[0] + .012, ankle[0] + .033, x) * _ease(.009, .025, z)
        front *= 1. - _ease(ankle[0] + .041, ankle[0] + .050, x)
        width = (y - ankle[1]) / .029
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
    head = np.maximum(_ease(.254, .345, x), _ease(.473, .536, z) * _ease(.202, .269, x))
    eye = (1. - _ease(.019, .036, np.abs(x - .330))) * _ease(.470, .494, z)
    head = np.maximum(head, eye)
    tail = (1. - _ease(-.338, -.272, x)) * _ease(.350, .428, z)
    tip = 1. - _ease(-.413, -.329, x)
    for name in ("pelvis", "spine", "chest"):
        weights[name] *= (1. - neck) * (1. - head) * (1. - tail)
    weights["neck"] = neck * (1. - head)
    weights["head"] = head
    weights["tail"] = tail * (1. - tip)
    weights["tail_tip"] = tail * tip

    for sign in (-1, 1):
        ear = (_ease(.063, .095, y * sign) * _ease(.204, .239, x)
               * (1. - _ease(.286, .319, x))
               * _ease(.424, .459, z))
        for name in ("head", "neck", "chest"):
            weights[name] *= 1. - ear
        weights[f"ear{sign:+}"] = ear

    leg_share = np.zeros(len(points))
    for spec in dog_gait.DOG_WALK_LEGS:
        arm = spec.name + ".upper"
        shin = spec.name + ".lower"
        hock = spec.name + ".hock"
        paw = spec.name + ".paw"
        hip, knee, _ = bones[arm]
        _, lower_end, _ = bones[shin]
        ankle, _, _ = bones[paw]
        chain = (hip, knee, lower_end) if hock not in bones else (hip, knee, lower_end, ankle)
        offsets = [points - start for start in chain[:-1]]
        axes = [end - start for start, end in zip(chain, chain[1:])]
        distances = []
        for offset, axis in zip(offsets, axes):
            t = np.clip((offset @ axis) / (axis @ axis), 0., 1.)
            distances.append(np.linalg.norm(offset - t[:, None] * axis, axis=1))
        # Own only the nearby shoulder/haunch and its own side. The sternum
        # and abdomen between the legs remain driven by the axial skeleton.
        collar = _ease(.120, .327, z)
        reach = .061 + .053 * collar
        distance = np.minimum.reduce(distances)
        near = 1. - _ease(.044 + .012 * collar, reach, distance)
        side = _ease(.026, .042 + .043 * collar, y * np.sign(spec.y))
        share = near * side * (1. - _ease(.236, .405, z))
        leg_share += share

        # Blend through each joint in its local flexion plane. A global Z
        # ramp makes an oblique stifle pull along an entire side of the leg.
        unit_axes = [axis / np.linalg.norm(axis) for axis in axes]
        knee_axis = unit_axes[0] + unit_axes[1]
        knee_s = (points - knee) @ (knee_axis / np.linalg.norm(knee_axis))
        below_knee = _ease(-.032, .033, knee_s)
        onto_paw = 1. - _ease(.039, .079, z)
        weights[arm] = share * (1. - below_knee)
        distal = share * below_knee
        weights[paw] = distal * onto_paw
        if hock in bones:
            hock_axis = unit_axes[1] + unit_axes[2]
            hock_s = (points - lower_end) @ (hock_axis / np.linalg.norm(hock_axis))
            below_hock = _ease(-.022, .020, hock_s)
            weights[hock] = distal * (1. - onto_paw) * below_hock
            weights[shin] = distal * (1. - onto_paw) * (1. - below_hock)
        else:
            weights[shin] = distal * (1. - onto_paw)
    for name in ("pelvis", "spine", "chest", "neck", "head", "tail", "tail_tip", "ear-1", "ear+1"):
        weights[name] *= np.maximum(0., 1. - leg_share)
    values = np.column_stack(list(weights.values()))
    values /= values.sum(axis=1, keepdims=True)
    return values


def _coat_colors(vertices):
    x, y, z = vertices.T
    marbling = (.53 * np.sin(41 * x - 39 * y + 32 * z) + .27 * np.sin(81 * z + 75 * y)
                + .20 * np.sin(118 * x + 81 * y - 45 * z))
    saddle = 1. - _ease(.77, 1.16, ((x + .171) / .264) ** 2 + ((z - .469) / .124) ** 2
                       + .28 * marbling + .33 * y)
    tail = (1. - _ease(-.315, -.230, x)) * _ease(.391, .436, z)
    tail_tip = 1. - _ease(-.431, -.395, x + .005 * marbling)
    bib = _ease(.132, .232, x + .012 * marbling) * (1. - _ease(.394, .458, z))
    bib *= 1. - _ease(.033, .091, np.abs(y))
    blaze = (1. - _ease(.004, .016, np.abs(y + .006 * np.sin(25 * x + 18 * z))))
    blaze *= _ease(.309, .390, x) * _ease(.478, .513, z)
    ear = (_ease(.060, .098, np.abs(y)) * _ease(.432, .487, z)
           * (1. - _ease(.284, .319, x)))
    muzzle = .75 * _ease(.354, .420, x) * (1. - _ease(.455, .477, z + .009 * marbling))
    paws = 1. - _ease(.055, .089, z + .013 * marbling + .12 * y)
    base = np.asarray([.327, .126, .046])
    cream = np.asarray([.505, .362, .218])
    dark = np.asarray([.062, .031, .016])
    mixed = base + np.maximum(saddle, tail * .86)[:, None] * (dark - base)
    mixed += np.maximum.reduce([bib, paws, muzzle, blaze, tail_tip])[:, None] * (cream - mixed)
    mixed += ear[:, None] * (np.asarray([.164, .064, .040]) - mixed)
    lip_height = .441 + .024 * _ease(.352, .445, x)
    lip = ((1. - _ease(.0009, .0040, np.abs(z - lip_height)))
           * _ease(.337, .369, x) * (1. - _ease(.436, .456, x))
           * _ease(.018, .031, np.abs(y)))
    mixed += .76 * lip[:, None] * (np.asarray([.029, .015, .010]) - mixed)
    mixed *= (.92 + .13 * marbling + .053 * np.sin(113 * x + 134 * z - 67 * y))[:, None]
    return mixed


def _smooth_joints(surface, bones, weights):
    # A modest post-deform pass preserves the rest surface detail and affects
    # only tissue shared by bones. Paw edges, facial features and the ventral
    # midline are excluded.
    limb = weights[:, [i for i, name in enumerate(bones) if "." in name]].sum(axis=1)
    influence = _ease(.03, .48, limb) * (1. - _ease(.82, 1., weights.max(axis=1)))
    region = surface.vertex_groups.new(name="Shared muscle and joint skin")
    strength = np.rint(influence * 32).astype("i")
    for value in range(1, 33):
        indices = np.flatnonzero(strength == value)
        if len(indices):
            region.add(indices.tolist(), value / 32., "REPLACE")
    soft = surface.modifiers.new("Preserve rest detail on flexed tissue", "CORRECTIVE_SMOOTH")
    soft.vertex_group = region.name
    soft.factor, soft.iterations = .55, 7


@dataclass
class SkinnedDog:
    rig: object
    surface: object
    bones: dict
    groom: object | None = None

    @property
    def groom_binding_digest(self):
        return self.groom["binding_sha256"] if self.groom is not None else None

    def paw_anchors(self):
        """Return the four world-space sole anchors after the pose is evaluated."""
        from mathutils import Vector

        anchors = {}
        for spec in DOG_LEGS:
            name = spec.name + ".paw"
            rest = self.rig.data.bones[name].matrix_local
            pose = self.rig.pose.bones[name].matrix
            ankle = self.bones[name][0]
            sole = rest.inverted() @ Vector((ankle[0], ankle[1], 0.))
            anchors[spec.name] = self.rig.matrix_world @ pose @ sole
        return anchors

    def apply(self, gait):
        from mathutils import Matrix, Vector

        def turn(origin, axis, angle):
            return (Matrix.Translation(origin) @ Matrix.Rotation(angle, 4, axis)
                    @ Matrix.Translation(-Vector(origin)))

        root = gait.root
        self.rig.location = (*root.xy, gait.body_z)
        self.rig.rotation_euler[2] = root.heading
        contact_phase = getattr(gait, "gait_phase_rad", None)
        phase = root.distance * (2 * np.pi / STRIDE_M) if contact_phase is None else contact_phase
        moving = root.moving
        # The modern leg solver supplies fixed root-local upper attachment
        # points. Keep their supporting axial bones aligned through the step.
        axial_sway = moving if contact_phase is None else 0.
        rest = self.rig.data.bones
        head_yaw = getattr(gait, "head_yaw_rad", None)
        head_pitch = getattr(gait, "head_pitch_rad", None)
        neck_pitch = getattr(gait, "neck_pitch_rad", None)
        tail_yaw = getattr(gait, "tail_yaw_rad", None)
        ear_pitch = getattr(gait, "ear_pitch_rad", None)
        transforms = {
            "pelvis": turn(self.bones["pelvis"][0], 'X', .030 * axial_sway * np.sin(phase)),
            "spine": turn(self.bones["spine"][0], 'Z', .023 * axial_sway * np.sin(phase - .42)),
            "chest": turn(self.bones["chest"][0], 'Y', -.020 * axial_sway * np.cos(2 * phase)),
            "neck": turn(self.bones["neck"][0], 'Y', neck_pitch if neck_pitch is not None
                         else .025 * moving * np.sin(2 * phase - .35)),
            "head": (turn(self.bones["head"][0], 'Z', head_yaw if head_yaw is not None
                          else .110 + .025 * moving * np.sin(phase))
                     @ turn(self.bones["head"][0], 'Y', head_pitch if head_pitch is not None
                            else .022 + .038 * moving * np.sin(2 * phase))),
            "tail": turn(self.bones["tail"][0], 'Z', tail_yaw if tail_yaw is not None
                         else (.09 + .16 * moving) * np.sin(phase - .50)),
            "tail_tip": turn(self.bones["tail_tip"][0], 'Z', .34 * tail_yaw
                             if tail_yaw is not None else .12 * moving * np.sin(phase - 1.1)),
            "ear-1": turn(self.bones["ear-1"][0], 'Y', ear_pitch if ear_pitch is not None
                          else .11 * moving * np.sin(2 * phase)),
            "ear+1": turn(self.bones["ear+1"][0], 'Y', .81 * ear_pitch if ear_pitch is not None
                          else .11 * moving * np.sin(2 * phase + .40)),
        }
        targets, motion = {}, {}
        for name, transform in transforms.items():
            _, _, parent = self.bones[name]
            motion[name] = motion.get(parent, Matrix.Identity(4)) @ transform
            targets[name] = motion[name] @ rest[name].matrix_local
        for spec in DOG_LEGS:
            name, leg = spec.name, gait.legs[spec.name]
            joints = (leg.hip, leg.knee, leg.ankle)
            suffixes = (".upper", ".lower")
            if name + ".hock" in self.bones:
                joints = (leg.hip, leg.knee, leg.hock, leg.ankle)
                suffixes = (*suffixes, ".hock")
            for suffix, start, end in zip(suffixes, joints, joints[1:]):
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
            pitch = getattr(leg, "paw_pitch_rad", None)
            if pitch is None and not leg.planted:
                step = (root.distance / STRIDE_M + spec.phase) % 1.
                flight = (step - STANCE_FRACTION) / (1. - STANCE_FRACTION)
                pitch = (.82 - 1.65 * flight) * np.sin(np.pi * flight) ** 2
            if pitch:
                targets[paw] = Matrix.Rotation(pitch, 4, 'Y') @ targets[paw]
            yaw = getattr(leg, "paw_yaw_rad", None)
            if yaw:
                targets[paw] = Matrix.Rotation(yaw, 4, 'Z') @ targets[paw]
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


def make_legacy_dog(bpy, seed):
    from .blender_dog_legacy import make_dog as build_legacy

    old = build_legacy(bpy, seed)
    return SkinnedDog(old.rig, old.surface, old.bones)


def make_dog(bpy, seed, *, groom=True, clay=False, legacy=False):
    if legacy:
        return make_legacy_dog(bpy, seed)
    from .blender_dog_details import make_details
    from .blender_dog_groom import make_groom
    from .blender_scene import material

    bones = _bone_specs()
    rig = _rig(bpy, bones)
    coat = material(bpy, "Matte warm hound undercoat", (.327, .126, .046), .84)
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
    grain.inputs["Scale"].default_value = 84.
    grain.inputs["Detail"].default_value = 2.7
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
    principled.inputs["Specular IOR Level"].default_value = .20
    principled.inputs["Sheen Weight"].default_value = .30
    principled.inputs["Sheen Tint"].default_value = (.61, .43, .26, 1.)
    principled.inputs["Sheen Roughness"].default_value = .51
    surface, points = _build_surface(bpy, bones, coat)
    weights = _skin_weights(points, bones)
    colors = _coat_colors(points)
    _color_attribute(surface, colors)
    _bind(surface, rig, dict(zip(bones, weights.T)))
    _smooth_joints(surface, bones, weights)
    make_details(bpy, rig, surface, points)
    if clay:
        grey = material(bpy, "Neutral dog clay", (.31, .31, .31), .81)
        for obj in rig.children:
            if obj.type == "MESH":
                obj.data.materials.clear()
                obj.data.materials.append(grey)
    short_coat = make_groom(bpy, surface, rig, points, colors, seed) if groom and not clay else None
    return SkinnedDog(rig, surface, bones, short_coat)
