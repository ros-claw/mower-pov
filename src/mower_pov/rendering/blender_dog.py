"""Original short-haired family dog, released under the project's GPL-3.0-or-later.

The rest mesh is a voxel union of anatomical profiles in metres. The +X axis
points towards the nose. Explicit weight ramps blend neighbouring bones at
each joint. The soles and facial details have rigid weights so they retain
their shape. Curve roots attach to the evaluated skin through a rest UV atlas.
"""

from dataclasses import dataclass

import numpy as np

from ..actors.gait import DOG_LEGS, SOLE_TO_ANKLE_M, STANCE_FRACTION, STRIDE_M, solve_knee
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
    for spec in DOG_LEGS:
        hip = np.array([spec.x, spec.y * .79, .341])
        ankle = np.array([spec.x, spec.y, SOLE_TO_ANKLE_M])
        knee = solve_knee(hip, ankle, spec)
        bones[spec.name + ".upper"] = (hip, knee, "chest" if spec.x > 0 else "pelvis")
        bones[spec.name + ".lower"] = (knee, ankle, spec.name + ".upper")
        bones[spec.name + ".paw"] = (ankle, ankle + [.052, 0., 0.], spec.name + ".lower")
    return bones


def _fit_distal_profile(x):
    """Fit the muzzle and tail inside the sealed 0.46 m actor envelope."""
    return x + .056 * _ease(-.290, -.500, x) - .020 * _ease(.390, .464, x)


def _anatomy(bones):
    trunk = [
        (-.292, 0., .384, .015, .021), (-.276, 0., .378, .048, .051),
        (-.247, 0., .370, .077, .077), (-.205, 0., .364, .095, .097),
        (-.149, 0., .374, .094, .085), (-.098, 0., .388, .084, .073),
        (-.046, 0., .381, .091, .081), (.012, 0., .365, .104, .105),
        (.071, 0., .357, .114, .114), (.124, 0., .358, .107, .123),
        (.187, 0., .367, .086, .112), (.231, 0., .386, .064, .090),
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
    for spec in DOG_LEGS:
        hip, knee, _ = bones[spec.name + ".upper"]
        _, ankle, _ = bones[spec.name + ".lower"]
        # Upper volume extends into the shoulder or haunch. Forelegs are more
        # columnar than the broad haunch and swept rear hock.
        front = spec.x > 0
        upper = knee - hip
        lower = ankle - knee
        shoulder = hip - .34 * upper
        side = (0., 1., 0.)
        profiles.append(([
            (*shoulder, .032, .042), (*hip, .042 if front else .052, .068 if front else .075),
            (*(hip + .28 * upper), .036 if front else .046, .050 if front else .062),
            (*(hip + .64 * upper), .028 if front else .031, .034 if front else .041),
            (*knee, .022, .023), (*(knee + .18 * lower), .022, .021),
            (*(knee + .44 * lower), .020, .021),
            (*(knee + .73 * lower), .0165, .018), (*ankle, .018, .019),
            (*(ankle + .060 * lower), .016, .016),
        ], side))
        x, y, _ = ankle
        profiles.append(([
            (x - .031, y, .019, .009, .010), (x - .019, y, .019, .020, .020),
            (x, y, .019, .025, .022), (x + .019, y, .017, .028, .020),
            (x + .032, y, .015, .025, .016), (x + .044, y, .013, .018, .012),
            (x + .050, y, .013, .008, .006),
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
    smooth.factor, smooth.iterations = .95, 8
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
        ear = (_ease(.063, .095, y * sign) * (1. - _ease(.286, .319, x))
               * _ease(.424, .459, z))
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


def _pose_correctives(surface, points, bones):
    """Restore soft tissue volume around the outside of a loaded joint."""
    surface.shape_key_add(name="Rest")
    x, y, z = points.T
    correctives = {}
    smoothing = np.zeros(len(points))
    for leg in DOG_LEGS:
        hip, knee, _ = bones[leg.name + ".upper"]
        _, ankle, _ = bones[leg.name + ".lower"]
        side = np.sign(leg.y)
        outer = _ease(.042, .089, y * side)
        shoulder = np.exp(-(((x - hip[0]) / .061)**2 + ((z - hip[2]) / .053)**2))
        joint = np.exp(-(((x - knee[0]) / .033)**2 + ((z - knee[2]) / .033)**2))
        smoothing = np.maximum(smoothing, _ease(.018, .053, y * side) * np.maximum(shoulder, joint))
        spread = outer * (.0046 * shoulder + .0031 * joint)
        corrected = points.copy()
        corrected[:, 1] += side * spread
        corrected[:, 0] += (.0018 if leg.x < 0 else -.0015) * outer * joint
        key = surface.shape_key_add(name=f"Loaded {leg.name}")
        key.data.foreach_set("co", corrected.astype("f").ravel())
        correctives[leg.name] = (key, np.linalg.norm(ankle - hip))
    return correctives, smoothing


def _smooth_joints(surface, influence):
    region = surface.vertex_groups.new(name="Shoulder, elbow and stifle skin")
    strength = np.rint(influence * 32).astype("i")
    for value in range(1, 33):
        indices = np.flatnonzero(strength == value)
        if len(indices):
            region.add(indices.tolist(), value / 32., "REPLACE")
    soft = surface.modifiers.new("Smooth local soft tissue flexion", "SMOOTH")
    soft.vertex_group = region.name
    soft.factor, soft.iterations = .82, 15


@dataclass
class SkinnedDog:
    rig: object
    surface: object
    bones: dict
    groom: object | None = None
    correctives: dict | None = None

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
            sole = rest.inverted() @ Vector((spec.x, spec.y, 0.))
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
        phase = root.distance * (2 * np.pi / STRIDE_M)
        moving = root.moving
        rest = self.rig.data.bones
        head_yaw = getattr(gait, "head_yaw_rad", None)
        head_pitch = getattr(gait, "head_pitch_rad", None)
        neck_pitch = getattr(gait, "neck_pitch_rad", None)
        tail_yaw = getattr(gait, "tail_yaw_rad", None)
        ear_pitch = getattr(gait, "ear_pitch_rad", None)
        transforms = {
            "pelvis": turn(self.bones["pelvis"][0], 'X', .030 * moving * np.sin(phase)),
            "spine": turn(self.bones["spine"][0], 'Z', .023 * moving * np.sin(phase - .42)),
            "chest": turn(self.bones["chest"][0], 'Y', -.020 * moving * np.cos(2 * phase)),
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
            if self.correctives:
                key, resting_length = self.correctives[name]
                length = np.linalg.norm(np.subtract(leg.ankle, leg.hip))
                key.value = float(_ease(.012, .090, resting_length - length))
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
            pitch = getattr(leg, "paw_pitch_rad", None)
            if pitch is None and not leg.planted:
                step = (root.distance / STRIDE_M + spec.phase) % 1.
                flight = (step - STANCE_FRACTION) / (1. - STANCE_FRACTION)
                pitch = (.82 - 1.65 * flight) * np.sin(np.pi * flight) ** 2
            if pitch:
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
    correctives, smoothing = _pose_correctives(surface, points, bones)
    _bind(surface, rig, dict(zip(bones, weights.T)))
    _smooth_joints(surface, smoothing)
    make_details(bpy, rig, surface, points)
    if clay:
        grey = material(bpy, "Neutral dog clay", (.31, .31, .31), .81)
        for obj in rig.children:
            if obj.type == "MESH":
                obj.data.materials.clear()
                obj.data.materials.append(grey)
    short_coat = make_groom(bpy, surface, rig, points, colors, seed) if groom and not clay else None
    return SkinnedDog(rig, surface, bones, short_coat, correctives)
