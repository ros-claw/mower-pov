"""Reusable leaf meshes instanced on persistent grass roots."""

from dataclasses import dataclass

import numpy as np

from ..actors.behavior import story_track
from ..actors.gait import evaluate_dog
from ..final_closeout.actor_contact import ActorMotionCache
from ..obstacles import (TRAMPOLINE_XY, distance_to_segment, toy_center,
                         trampoline_uprights)
from .blender_wind import breeze, leaf_tilt
from .grass_geometry import clip_blades

CUT_BIN_M = .001


def grass_time_s(blender_frame, fps):
    return blender_frame / fps


def blade_length(h0, first_cut, absolute_s, target):
    return np.where(absolute_s >= first_cut, np.minimum(h0, target), h0)


def wind_angle(absolute_s, phase, position):
    return .018 * np.sin(5.8 * absolute_s + position) + .015 * np.sin(9.3 * absolute_s + phase)


def mown_lay(time_s, positions, first_cut):
    """Estimate the brush direction at each root from actual motion, including reversals."""
    delta = np.column_stack([
        np.interp(first_cut, time_s, axis) - np.interp(first_cut - .08, time_s, axis)
        for axis in positions[:, :2].T
    ])
    # Retain a small directional lean in the stubble after the deck passes.
    return .33 * delta / np.maximum(.017, np.linalg.norm(delta, axis=1))[:, None]


def lay_at(absolute_s, first_cut, lay):
    return lay * np.clip((absolute_s - first_cut) / .15, 0., 1.)[:, None]


def lamina_tint(tip, fraction, z, twist):
    """Cool shaded lower leaves transition to brighter gold-green sun leaves."""
    open_sky = np.clip((z - .039) / .027, 0., 1.)
    basal = tip * np.array([.34, .57, .95])
    color = basal * (1 - open_sky) + 1.13 * tip * open_sky
    color *= (.35 + .91 * fraction) * (.95 + .16 * twist)
    return color + np.array([.10, .083, .016]) * fraction ** 2 * open_sky


def _press_at(xy, pressure, center, radius, weight):
    delta = xy - center
    near = np.flatnonzero((np.abs(delta) < radius).all(axis=1))
    if near.size:
        influence = 1 - np.linalg.norm(delta[near], axis=1) / radius
        pressure[near] = np.maximum(pressure[near], weight * influence)


def _prop_pressure(xy, scenario):
    press = np.zeros(len(xy), dtype=np.float32)
    for start, end in trampoline_uprights().reshape(3, 2, 2) * 1.05 + TRAMPOLINE_XY:
        clearance = distance_to_segment(xy, start, end)
        np.maximum(press, .85 * np.clip(1 - clearance / .072, 0, 1), out=press)
    _press_at(xy, press, toy_center(scenario), .15, .64)
    if scenario == "mowing-course":
        from ..course_layout import COURSE_OBSTACLES

        for prop in COURSE_OBSTACLES:
            if len(prop.points) == 1:
                _press_at(xy, press, prop.points[0], .8 * prop.radius_m, .92)
                continue
            points = np.asarray(prop.points)
            pad = .105
            local = np.flatnonzero(((xy >= points.min(axis=0) - pad)
                                   & (xy <= points.max(axis=0) + pad)).all(axis=1))
            nearest = np.full(len(local), np.inf)
            for begin, end in zip(points[:-1], points[1:]):
                np.minimum(nearest, distance_to_segment(xy[local], begin, end), out=nearest)
            press[local] = np.maximum(press[local], np.clip((pad - nearest) / (pad - .019), 0, .99))
    return press


def _actor_pressure(xy, pressure, time, terrain, dog, hedgehog):
    for delay in (0., .12, .24, .36):
        timestamp = max(0., time - delay)
        fade = 1 - delay / .45
        if dog is not None:
            grounded = isinstance(dog, ActorMotionCache)
            pose = dog.root_at(timestamp) if grounded else dog.evaluate(timestamp)
            nearby = np.flatnonzero((np.abs(xy - pose.xy) < .58).all(axis=1))
            if len(nearby):
                pressed = pressure[nearby].copy()
                legs = dog.contacts_at(timestamp) if grounded else evaluate_dog(timestamp, terrain, dog).legs
                for leg in legs.values():
                    if leg.planted:
                        _press_at(xy[nearby], pressed, leg.foot_world[:2], .089, .87 * fade)
                pressure[nearby] = pressed
        if hedgehog is not None:
            pose = (hedgehog.root_at(timestamp) if isinstance(hedgehog, ActorMotionCache)
                    else hedgehog.evaluate(timestamp))
            _press_at(xy, pressure, pose.xy, .16, .72 * fade)


@dataclass
class GrassReplay:
    mesh: object
    xy: np.ndarray
    h0: np.ndarray
    first_cut: np.ndarray
    target: float
    widths: np.ndarray
    yaw: np.ndarray
    phase: np.ndarray
    wheel_times: np.ndarray
    wheel_points: np.ndarray
    wheel_width: float
    original_variants: np.ndarray
    cut_variants: np.ndarray
    prototypes: tuple
    terrain: object
    actors: tuple | None
    prop_press: np.ndarray
    reduce_prop_height: bool
    lay: np.ndarray | None = None

    def apply(self, absolute_s):
        h = blade_length(self.h0, self.first_cut, absolute_s, self.target)
        x, y = self.xy.T
        spatial_phase = 1.8 * x + 1.3 * y
        press = np.zeros(len(x), dtype=np.float32)
        if self.wheel_times[0] <= absolute_s:
            # Wheel compression follows recent cached contact paths and relaxes over 0.75 s.
            earliest = max(self.wheel_times[0], absolute_s - .75)
            query = np.linspace(earliest, absolute_s, 19)
            path = np.stack([
                np.interp(query, self.wheel_times, axis)
                for axis in self.wheel_points.reshape(len(self.wheel_times), 4).T
            ], axis=-1).reshape(-1, 2, 2)
            points = path.reshape(-1, 2)
            pad = .05
            near = np.flatnonzero(((self.xy >= points.min(axis=0) - pad)
                                  & (self.xy <= points.max(axis=0) + pad)).all(axis=1))
            if near.size:
                distance = np.linalg.norm(self.xy[near, None] - points, axis=2)
                footprint = np.maximum(0, 1 - distance / (self.wheel_width * .73))
                decay = np.repeat(np.maximum(0, 1 - (absolute_s - query) / .75), 2)
                press[near] = (footprint * decay).max(axis=1)

        if self.actors is not None:
            np.maximum(press, self.prop_press, out=press)
            _actor_pressure(self.xy, press, absolute_s, self.terrain, *self.actors)

        clipped = (self.cut_variants >= 0) & (absolute_s >= self.first_cut)
        visible_height = np.where(clipped, self.h0, h)
        spread = self.widths * (.67 + .33 * visible_height / self.h0)
        scale = np.column_stack((spread, spread, visible_height * 10)).astype("f")
        if self.reduce_prop_height:
            scale[:, 2] *= 1 - .80 * self.prop_press
        displayed = np.where(clipped, self.cut_variants, self.original_variants)
        self.mesh.attributes["leaf_variant"].data.foreach_set("value", displayed)
        airflow = breeze(absolute_s, x, y)
        if self.lay is not None:
            airflow += lay_at(absolute_s, self.first_cut, self.lay)
        wind = leaf_tilt(airflow, self.yaw)
        angles = np.column_stack((
            wind[:, 0] + wind_angle(absolute_s, self.phase, spatial_phase) + .65 * press,
            wind[:, 1] + wind_angle(absolute_s, self.phase + 1.3, .7 * spatial_phase),
            self.yaw,
        )).astype("f")
        self.mesh.attributes["leaf_scale"].data.foreach_set("vector", scale.ravel())
        self.mesh.attributes["leaf_angles"].data.foreach_set("vector", angles.ravel())
        self.mesh.update()


def fresh_cut(vertices, faces, colors, height):
    """Add a narrow band of exposed fibres only where the cutting plane met a leaf."""
    points, polygons, tint = clip_blades(vertices, faces, colors, height)
    edge = height - .0009
    sections, inserted = [], {}

    def crossing(a, b):
        key = tuple(sorted((a, b)))
        if key not in inserted:
            p, q = np.asarray(points[a]), np.asarray(points[b])
            f = (edge - p[2]) / (q[2] - p[2])
            inserted[key] = len(points)
            points.append(tuple(p + f * (q - p)))
            tint.append(tuple(np.asarray(tint[a]) * (1 - f) + np.asarray(tint[b]) * f))
        return inserted[key]

    for poly in polygons:
        if max(points[i][2] for i in poly) < height or min(points[i][2] for i in poly) >= edge:
            sections.append(poly)
            continue
        lower, upper = [], []
        a = poly[-1]
        for b in poly:
            if (points[a][2] < edge) != (points[b][2] < edge):
                index = crossing(a, b)
                lower.append(index)
                upper.append(index)
            (lower if points[b][2] < edge else upper).append(b)
            a = b
        sections.extend((tuple(lower), tuple(upper)))
    for i, p in enumerate(points):
        if p[2] == height:
            tint[i] = (.40, .48, .137, 1.)
    return points, sections, tint


def _leaf_material(bpy, name, tip_tint, morning=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*tip_tint, 1.)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = .53
    bsdf.inputs["Specular IOR Level"].default_value = .28
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = "LeafTint"
    links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    transmission = nodes.new("ShaderNodeBsdfTranslucent")
    links.new(color.outputs["Color"], transmission.inputs["Color"])
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = .29
    if morning:
        bsdf.inputs["Roughness"].default_value = .34
        bsdf.inputs["Specular IOR Level"].default_value = .32
        mix.inputs[0].default_value = .39
        # More yellow-green survives transmission through the thin lamina.
        pigment = nodes.new("ShaderNodeVectorMath")
        pigment.operation = "MULTIPLY"
        pigment.inputs[1].default_value = (1.55, 1.36, .9)
        links.new(color.outputs["Color"], pigment.inputs[0])
        links.new(pigment.outputs[0], transmission.inputs["Color"])
    links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    links.new(transmission.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return mat


def _prototype(bpy, scene, variant, seed, cutoff=None, *, morning=False):
    rng = np.random.default_rng([seed, 41, variant])
    vertices, faces, colors = [], [], []
    palette = [
        (.144, .224, .043), (.103, .190, .039), (.184, .269, .049),
        (.080, .153, .031), (.205, .286, .065), (.117, .197, .036),
    ]
    if morning:
        palette = [
            (.101, .263, .038), (.054, .187, .037), (.158, .313, .039),
            (.033, .131, .031), (.216, .336, .062), (.078, .214, .029),
        ]
    tip = np.array(palette[variant % len(palette)])
    num_leaves = 8 if variant < 6 else 4
    for i in range(num_leaves):
        azimuth = i * 2.39996 + rng.uniform(-.35, .35)
        along = np.array([np.cos(azimuth), np.sin(azimuth)])
        across = along[::-1] * [-1, 1]
        height = rng.uniform(.39, .91) * .10 if i else .10
        curl = rng.uniform(.017, .056) * (.72 if i == 0 else 1.)
        if i >= 6:
            # Short basal blades close gaps below the canopy.
            height = rng.uniform(.024, .043)
            curl = rng.uniform(.023, .040)
        width = rng.uniform(.00135, .00345) * (1.26 if variant in (1, 4, 8) else 1.)
        root = along * rng.uniform(.001, .006)
        start = len(vertices)
        profile = [0., .18, .35, .54, .71, .87, 1.] if variant < 6 else [0., .27, .54, .79, 1.]
        skew = rng.uniform(-.28, .28)
        twist = 1.02 * np.sin(3.68 * i + 1.77 * variant)
        for j, f in enumerate(profile):
            center = root + along * curl * f ** 1.9 + across * curl * skew * f ** 2
            half = width * max(.02, (1 - f ** 1.7) * (.68 + .32 * np.sin(np.pi * f)))
            leaf_tint = tip * (.46 + .68 * f)
            width_axis = across
            if morning:
                # A slow roll around the midrib breaks up planar highlights.
                turn = twist * (f - .21)
                width_axis = across * np.cos(turn) + along * np.sin(turn)
                leaf_tint = lamina_tint(tip, f, f * height, twist)
            if variant in (2, 4) and i == 2 and f >= .87:
                leaf_tint = np.array([.29, .225, .06])
            for side in (-1, 0, 1):
                xy = center + side * half * width_axis
                vertices.append((*xy, f * height - abs(side) * half * .32))
                colors.append((*np.clip(leaf_tint * (1.12 if side == 0 else 1.), 0, 1), 1))
            if j:
                for side in (0, 1):
                    k = start + j * 3 + side
                    faces.append((k - 3, k - 2, k + 1, k))
    name = f"Leaf tuft {variant}"
    if cutoff is not None:
        clip = fresh_cut if morning else clip_blades
        vertices, faces, colors = clip(vertices, faces, colors, cutoff)
        name += f" clipped at {cutoff:.3f} m"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    rgba = mesh.color_attributes.new(name="LeafTint", type="FLOAT_COLOR", domain="POINT")
    rgba.data.foreach_set("color", np.asarray(colors, dtype="f").ravel())
    mesh.materials.append(_leaf_material(bpy, f"Grass leaf {variant}", tip, morning))
    obj = bpy.data.objects.new(mesh.name, mesh)
    scene.collection.objects.link(obj)
    obj.hide_render = True
    obj.hide_set(True)
    return obj


def _instance_nodes(bpy, obj, prototypes):
    tree = bpy.data.node_groups.new("Persistent grass instances", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = tree.nodes, tree.links
    inputs = nodes.new("NodeGroupInput")
    outputs = nodes.new("NodeGroupOutput")
    instances = nodes.new("GeometryNodeGeometryToInstance")
    # Blender prepends new links on a multi-input socket.
    for prototype in reversed(prototypes):
        info = nodes.new("GeometryNodeObjectInfo")
        info.inputs["Object"].default_value = prototype
        info.inputs["As Instance"].default_value = False
        links.new(info.outputs["Geometry"], instances.inputs["Geometry"])
    placement = nodes.new("GeometryNodeInstanceOnPoints")
    placement.inputs["Pick Instance"].default_value = True
    links.new(inputs.outputs["Geometry"], placement.inputs["Points"])
    links.new(instances.outputs["Instances"], placement.inputs["Instance"])
    for name, kind, socket in (
        ("leaf_variant", "INT", "Instance Index"),
        ("leaf_scale", "FLOAT_VECTOR", "Scale"),
        ("leaf_angles", "FLOAT_VECTOR", "Rotation"),
    ):
        attribute = nodes.new("GeometryNodeInputNamedAttribute")
        attribute.data_type = kind
        attribute.inputs["Name"].default_value = name
        if socket == "Rotation":
            rotation = nodes.new("FunctionNodeEulerToRotation")
            links.new(attribute.outputs["Attribute"], rotation.inputs[0])
            links.new(rotation.outputs[0], placement.inputs[socket])
        else:
            links.new(attribute.outputs["Attribute"], placement.inputs[socket])
    links.new(placement.outputs["Instances"], outputs.inputs["Geometry"])
    modifier = obj.modifiers.new("Grass root instances", "NODES")
    modifier.node_group = tree


def make_grass(scene, bundle, *, actor_motions=None, morning=False):
    import bpy

    roots, state = bundle.roots, bundle.cut_state
    xyz = np.ascontiguousarray(roots.root_xyz_m, dtype="f")
    # Distance to the union of all poses is fixed for an entire run.
    route = bundle.trajectory.position_m[::120, :2]
    near = np.zeros(len(xyz), dtype=bool)
    for xy in route:
        near |= ((xyz[:, :2] - xy) ** 2).sum(axis=1) < 2.8 ** 2
    x, y = xyz[:, :2].T
    patch = .5 + .25 * np.sin(2.3 * x + 1.7 * y) + .25 * np.cos(1.6 * x - 2.4 * y)
    mixed = ((roots.tint + .7 * patch) * 6).astype("i") % 6
    variant = np.where(near, mixed, 6 + mixed % 4).astype("i")
    mesh = bpy.data.meshes.new("Cached grass roots")
    mesh.vertices.add(len(xyz))
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.attributes.new("root_id", "INT", "POINT").data.foreach_set("value", roots.root_id.astype("i"))
    mesh.attributes.new("leaf_variant", "INT", "POINT").data.foreach_set("value", variant)
    mesh.attributes.new("leaf_scale", "FLOAT_VECTOR", "POINT")
    mesh.attributes.new("leaf_angles", "FLOAT_VECTOR", "POINT")
    mesh.update()
    obj = bpy.data.objects.new("Grass from the work-state cache", mesh)
    scene.collection.objects.link(obj)
    seed = bundle.resolved_config.seed
    prototypes = [_prototype(bpy, scene, i, seed, morning=morning) for i in range(10)]
    cut_variants = np.full(len(xyz), -1, dtype="i")
    ids = np.flatnonzero(near & np.isfinite(state.root_first_cut_s) & (roots.h0_m > state.cut_height_m))
    # Quantize the clip plane in prototype space, keeping root scale unchanged.
    bins = np.floor(state.cut_height_m / (10 * roots.h0_m[ids] * CUT_BIN_M)).astype("i")
    groups, group_indices = np.unique(np.c_[variant[ids], bins], axis=0, return_inverse=True)
    for shape, bin_index in groups:
        prototypes.append(_prototype(bpy, scene, int(shape), seed, bin_index * CUT_BIN_M, morning=morning))
    cut_variants[ids] = group_indices + 10
    _instance_nodes(bpy, obj, prototypes)
    wheel_times = np.r_[state.wheel_contact_time_s[:, 0], state.wheel_contact_time_s[-1, 1]]
    wheel_points = np.concatenate((state.wheel_contact_xy_m[:, :, 0],
                                   state.wheel_contact_xy_m[-1:, :, 1]))
    identity = bundle.manifest["identity"]
    if "hero_regions" in identity:
        present = {actor["kind"]: actor["id"] for actor in identity.get("hero_actors", ())}
        motions = actor_motions or {}
        actors = tuple(motions.get(kind) or (story_track(bundle, present[kind]) if kind in present else None)
                       for kind in ("dog", "hedgehog")) if present or motions else None
        props = np.zeros(len(xyz), dtype="f")
    else:
        actors = None if bundle.story is None or not len(bundle.story.tracks) else tuple(
            story_track(bundle, name) for name in ("dog", "hedgehog"))
        props = np.zeros(0) if actors is None else _prop_pressure(xyz[:, :2], bundle.resolved_config.scenario)
    lay = None
    if morning:
        path = bundle.trajectory
        lay = mown_lay(path.time_s, path.position_m, state.root_first_cut_s)
        lay[cut_variants < 0] = 0.
    return GrassReplay(mesh, xyz[:, :2], roots.h0_m, state.root_first_cut_s, state.cut_height_m,
                       .68 + roots.width_m * 105 + .15 * roots.bend,
                       roots.azimuth_rad, roots.phase, wheel_times, wheel_points, state.wheel_width_m,
                       variant, cut_variants, tuple(prototypes), bundle.terrain, actors, props,
                       bundle.resolved_config.scenario == "mowing-course", lay)
