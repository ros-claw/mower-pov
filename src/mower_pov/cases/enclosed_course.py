"""One contained mission: interior coverage, causal rework, then perimeter trimming."""

from dataclasses import asdict, replace
from math import ceil

import numpy as np

from ..policies.edge_coverage import NoHeroPlan, TaskPlan
from .boundary_geometry import minimum_clearance
from .continuous_episode import _append_recovery, _park_primary, _prefix_identical
from .contracts_v2 import WORLD_HZ
from .coverage_v2 import swept_target_mask
from .dynamic import replay_dynamic
from .enclosed_routes import RESERVED_BAND_M, edge_legs, interior_legs, recovery_legs
from .hero_motion import primitive_trace
from .resolve import canonical_digest


def boundary_distances(grid, regions):
    """Signed inward distances to the faces of a convex lawn boundary."""
    drive, = (shape for shape in regions.regions if shape.kind == "drivable")
    corners = np.asarray(drive.polygon_xy_m)
    west, south = corners.min(axis=0)
    east, north = corners.max(axis=0)
    if set(drive.polygon_xy_m) == {(west, south), (west, north), (east, south), (east, north)}:
        x, y = np.meshgrid(grid.x_m, grid.y_m)
        return np.stack((x - west, east - x, y - south, north - y))
    from .irregular_routes import boundary_edge_distances

    return boundary_edge_distances(regions,grid)


def pending_dynamic_cut(replay, grid, radius, primary_cut, reserved, interval=None):
    """Recover only the blade-off work sweep missed after an observed yield."""
    deferred = ((replay.task_mode == "DEFERRED")
                & np.isin(replay.mode, ("DEFERRED", "RESUME"))
                & (replay.motion.v_mps > 1e-9) & ~replay.motion.cut_enabled)
    if interval is not None:
        times = replay.motion.time_s
        deferred &= (times >= interval.start_s) & (times < interval.end_s)
    potential = replace(replay.motion, rotor_fraction=deferred.astype(float))
    return swept_target_mask(potential, grid, radius) & ~primary_cut & ~reserved


def _pose(motion, index=-1):
    return (*motion.xy[index], float(motion.yaw[index]))


def _stop_time(replay):
    park = next(item for item in replay.motion.segments if item.label == "primary-parked")
    return park.end_s - 1 / WORLD_HZ


def _area(mask, grid):
    return round(np.count_nonzero(mask) * grid.resolution_m ** 2, 8)


def _cut_until(trajectory, instant, grid, radius):
    count = np.searchsorted(trajectory.time_s, instant + 1e-9, side="right")
    prefix = replace(trajectory, xy=trajectory.xy[:count], rotor_fraction=trajectory.rotor_fraction[:count])
    return swept_target_mask(prefix, grid, radius)


def _actor_intervals(replay):
    incidents = {}
    rows = [segment for segment in replay.motion.segments
            if segment.kind == "line" and segment.label.startswith("interior-")]
    for action in replay.actions:
        if not (action.task_mode == "DEFERRED" and action.blocked_by):
            continue
        interval = next((row for row in rows if row.start_s <= action.time_s < row.end_s), None)
        if interval is not None:
            incidents.setdefault(action.blocked_by,(action,interval))
    return incidents


def run_enclosed(spec, regions, grid):
    grass, = (shape for shape in regions.regions if shape.kind == "grass")
    drive, = (shape for shape in regions.regions if shape.kind == "drivable")
    angled = len(drive.polygon_xy_m) > 4
    if angled:
        from . import irregular_routes

        parts = irregular_routes.interior_legs(spec)
        band_width = irregular_routes.RESERVED_BAND_M
    else:
        parts = interior_legs(spec)
        band_width = RESERVED_BAND_M
    radius = spec.robot.blade_radius_m
    quiet_ticks = ceil(spec.rotor_stop_hold_s * WORLD_HZ)
    nominal = _park_primary(primitive_trace(regions.initial_pose, parts, spec.robot), quiet_ticks)
    probe = replay_dynamic(spec, nominal, stop_when_complete=True)
    if probe.outcome != "COMPLETED":
        raise NoHeroPlan(f"interior course ended with {probe.outcome}")
    primary_stop = _stop_time(probe)
    primary_cut = swept_target_mask(probe.motion, grid, radius)
    distances = boundary_distances(grid, regions)
    reserved = grid.target_mask & (distances.min(axis=0) < band_width)
    incidents = _actor_intervals(probe)
    pending = pending_dynamic_cut(probe, grid, radius, primary_cut, reserved)
    if not np.any(pending):
        raise NoHeroPlan("no blade-off swath was caused by a dynamic yield")
    pending_by_actor = {actor:pending_dynamic_cut(probe,grid,radius,primary_cut,reserved,span)
                        for actor,(_,span) in incidents.items()}
    if angled:
        patch = irregular_routes.recovery_legs(spec,_pose(probe.motion),grid,pending_by_actor)
    else:
        patch = recovery_legs(spec, _pose(probe.motion), grid, pending)
    if not patch:
        raise NoHeroPlan("pending interruption has no compatible recovery lane")
    patch_motion = primitive_trace(_pose(probe.motion), patch, spec.robot)
    edges = (irregular_routes.edge_legs if angled else edge_legs)(spec, _pose(patch_motion))
    suffix = primitive_trace(_pose(probe.motion), (*patch, *edges), spec.robot)
    full_nominal = _append_recovery(nominal, suffix)
    replay = replay_dynamic(spec, full_nominal, stop_when_complete=True)
    identity = canonical_digest({"task":spec.task, "segments":[asdict(part) for part in (*parts, *patch, *edges)]})
    plan = TaskPlan((*parts, *patch, *edges), identity, 1, 1, full_nominal)
    recovery_only = [item for item in replay.motion.segments if item.label.startswith("recovery-")]
    edge_labels = {part.label for part in edges if part.blade_command}
    loop = [item for item in replay.motion.segments if item.label in edge_labels]
    if not recovery_only or not loop:
        raise NoHeroPlan("mission did not execute its patch and perimeter loop")
    recovery_done = max(item.end_s for item in recovery_only)
    trim_start, trim_done = loop[0].start_s, loop[-1].end_s
    after_patch = _cut_until(replay.motion, recovery_done, grid, radius)
    final_cut = swept_target_mask(replay.motion, grid, radius)
    recovered = pending & after_patch
    added_trim = final_cut & ~after_patch & reserved
    side = np.argmin(distances, axis=0)
    names = (tuple(f"edge-{index+1:02}" for index in range(len(distances))) if angled
             else ("west","east","south","north"))
    trim_areas = {name:_area(added_trim & (side == index), grid) for index,name in enumerate(names)}
    start_index, stop_index = (round(time * WORLD_HZ) for time in (trim_start, trim_done))
    trim_xy = replay.motion.xy[start_index:stop_index + 1]
    start_yaw, end_yaw = replay.motion.yaw[[start_index, stop_index]]
    boundary = replace(regions, regions=(drive,))
    contained = minimum_clearance(replay.motion.xy, replay.motion.yaw, replay.motion.time_s, boundary,
                                  spec.robot, spec.clearance_m, replay.motion.cut_enabled)
    incident = min((row for row,_ in incidents.values()),key=lambda row:row.time_s)
    result = {
        "primary_stop_s":primary_stop, "recovery_done_s":recovery_done,
        "trim_start_s":trim_start, "trim_done_s":trim_done,
        "detected_yield_s":incident.time_s, "blocked_by":incident.blocked_by,
        "pending_dynamic_area_m2":_area(pending,grid), "dynamic_recovered_area_m2":_area(recovered,grid),
        "recovery_by_actor":{actor:{"brake_s":incidents[actor][0].time_s,
                                    "skipped_area_m2":_area(mask,grid),
                                    "recovered_area_m2":_area(mask & after_patch,grid)}
                             for actor,mask in pending_by_actor.items()},
        "reserved_band_m":band_width, "reserved_band_area_m2":_area(reserved,grid),
        "reserved_band_cut_before_trim_m2":_area(reserved & after_patch,grid),
        "trim_added_area_m2":_area(added_trim,grid), "new_trim_area_by_side_m2":trim_areas,
        "primary_cut_area_m2":_area(primary_cut,grid), "post_recovery_area_m2":_area(after_patch,grid),
        "final_cut_area_m2":_area(final_cut,grid),
        "prefix_identical":_prefix_identical(probe,replay,primary_stop),
        "trim_loop_closed":bool(np.linalg.norm(trim_xy[0] - trim_xy[-1]) < .002
                                and abs(abs(end_yaw - start_yaw) - 2 * np.pi) < .02),
        "trim_loop_length_m":float(np.linalg.norm(np.diff(trim_xy,axis=0),axis=1).sum()),
        "cut_perimeter_segments":[item.label for item in loop],
        "travelling_footprint_stayed_in_lawn":bool(grass.polygon_xy_m == drive.polygon_xy_m
                                                    and contained.safe),
        "minimum_boundary_clearance_m":contained.lower_bound_m,
    }
    return plan, replay, result
