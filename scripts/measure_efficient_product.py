"""Compare two sealed product runs on the same simulated turf and robot."""

import argparse
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np

from compare_coverage import travel_bins
from measure_enclosed import _stopping_times
from mower_pov.cases.coverage_v2 import swept_target_mask
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.hero import _actor_margin
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import grass_mask, resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.terrain import xy_to_grid

BASELINE_CASE_ID = "U04-product-mission"
CASE_ID = "U05-efficient-mission"
WINDOW_M = .10
LOW_YIELD_SWATH_FRACTION = .10


def cut_yield_windows(times, distance, active_grass, first_cuts, cell_area, window_m, low_yield):
    """Count first-cut cells in separate cutter-active grass travel windows."""
    step_lengths = np.diff(distance)
    cut_intervals = np.minimum(np.searchsorted(times, first_cuts, side="right") - 1, len(times) - 2)
    moving = step_lengths > 1e-10
    cut_is_moving = moving[cut_intervals]
    relevant = cut_is_moving & active_grass[cut_intervals]
    moving_cut_intervals = cut_intervals[relevant]
    moving_cut_distances = np.interp(first_cuts[relevant], times, distance)
    eligible = active_grass & moving
    boundaries = np.flatnonzero(np.diff(np.r_[False, eligible, False]))
    zero_length = low_length = 0.
    for start, stop in boundaries.reshape(-1, 2):
        inside = (moving_cut_intervals >= start) & (moving_cut_intervals < stop)
        local = moving_cut_distances[inside] - distance[start]
        length = distance[stop] - distance[start]
        window_lengths, new_cells = travel_bins(length, local, window_m)
        zero_length += window_lengths[new_cells == 0].sum()
        low_length += window_lengths[new_cells * cell_area < low_yield * window_lengths].sum()
    return {
        "window_m": window_m,
        "low_yield_below_m2_per_m": low_yield,
        "moving_first_cut_m2": np.count_nonzero(relevant) * cell_area,
        "stationary_first_cut_m2": np.count_nonzero(~cut_is_moving) * cell_area,
        "other_moving_first_cut_m2": np.count_nonzero(cut_is_moving & ~relevant) * cell_area,
        "active_grass_m": float(step_lengths[eligible].sum()),
        "zero_new_cut_active_grass_m": float(zero_length),
        "low_yield_active_grass_m": float(low_length),
    }


def repeated_centerline_mask(times, xy, grid, first_cut, eligible_steps, radius):
    """Identify intervals centered over cells that the cutter left after a prior cut."""
    mid = (xy[:-1] + xy[1:]) * .5
    origin = np.array([grid.x_m[0], grid.y_m[0]]) - grid.resolution_m / 2
    cols, rows = np.floor((mid - origin) / grid.resolution_m).astype(int).T
    eligible = np.flatnonzero(eligible_steps & (rows >= 0) & (rows < len(grid.y_m))
                              & (cols >= 0) & (cols < len(grid.x_m)))
    eligible = eligible[grid.target_mask[rows[eligible], cols[eligible]]]
    result = np.zeros(len(mid), dtype=bool)
    if not len(eligible):
        return result
    same_run = ((np.diff(eligible) == 1) & (np.diff(rows[eligible]) == 0)
                & (np.diff(cols[eligible]) == 0))
    run_breaks = np.r_[0, np.flatnonzero(~same_run) + 1, len(eligible)]
    for group_start, group_stop in zip(run_breaks[:-1], run_breaks[1:], strict=True):
        first = eligible[group_start]
        row, col = rows[first], cols[first]
        first_inside = np.searchsorted(times, first_cut[row, col] - 1e-10)
        if first_inside >= first:
            continue
        delta = xy[first_inside:first + 1] - [grid.x_m[col], grid.y_m[row]]
        # An outside sample proves the two visits were physically disjoint.
        if np.any(np.einsum("ij,ij->i", delta, delta) > (radius + 1e-9)**2):
            result[eligible[group_start:group_stop]] = True
    return result


def coverage_level(spec, trace, regions, resolution):
    reference = build_reference(spec, regions, [], resolution)
    grid = reference.grid
    cut = swept_target_mask(trace.trajectory, grid, spec.robot.blade_radius_m)
    excluded = reference.proven_unreachable_mask
    if np.any(cut & excluded):
        raise ValueError("executed cutting contradicts the registered static exclusion proof")
    cut_count = int(cut.sum())
    total_count = int(grid.target_mask.sum())
    excluded_count = int(excluded.sum())
    admissible_count = total_count - excluded_count
    area = resolution**2
    return {
        "resolution_m": resolution,
        "fixed_target_m2": total_count * area,
        "first_cut_m2": cut_count * area,
        "fixed_target_coverage": cut_count / total_count,
        "proved_excluded_m2": excluded_count * area,
        "mathematical_upper_bound_m2": admissible_count * area,
        "mathematical_upper_bound_fraction_of_target": admissible_count / total_count,
        "unclassified_uncut_m2": (admissible_count - cut_count) * area,
        "cut_fraction_of_upper_bound": cut_count / admissible_count,
    }, grid, cut, excluded


def measure_actor_response(spec, trace, course, ledger, control):
    margins = {}
    responses = {}
    actions = control["actions"]
    observations = control["observations"]
    delivered = np.array([row["delivered_time_s"] for row in observations])
    for index, actor in enumerate(spec.actors):
        margin, time = _actor_margin(replace(spec, actors=(actor,)), trace.trajectory,
                                     replace(trace.story, tracks=trace.story.tracks[:, index:index + 1]))
        margins[actor.id] = {"lower_bound_m": margin, "interval_start_s": time}
        brake = next((row for row in actions if row["mode"] == "BRAKE"
                      and row["blocked_by"] == actor.id), None)
        if brake is None:
            responses[actor.id] = None
            continue
        brake_s = brake["time_s"]
        stops = _stopping_times(trace, brake_s, spec)
        observed = observations[np.searchsorted(delivered, brake_s + 1e-9, side="right") - 1]
        estimate = next((row for row in observed["actor_estimates"] if row["id"] == actor.id), None)
        wait = next((row for row in actions if row["time_s"] >= brake_s and row["mode"] == "WAIT"), None)
        resume = next((row for row in actions if row["time_s"] > brake_s and row["mode"] == "RESUME"), None)
        deferral = course.get("deferral") or {}
        deferred_s = deferral.get("time_s") if deferral.get("actor_id") == actor.id else None
        wait_end_s = deferred_s if deferred_s is not None else (resume["time_s"] if resume else None)
        responses[actor.id] = {
            **stops,
            "brake_to_drive_settled_s": stops["drive_settled_s"] - brake_s,
            "brake_to_rotor_settled_s": stops["rotor_settled_s"] - brake_s,
            "wait_start_s": wait["time_s"] if wait else None,
            "wait_end_s": wait_end_s,
            "wait_duration_s": wait_end_s - wait["time_s"] if wait and wait_end_s is not None else None,
            "first_resume_after_brake_s": resume["time_s"] if resume else None,
            "deferred_s": deferred_s,
            "latest_delivered_observation_at_brake": {
                "freshness": observed["freshness"],
                "delivered_time_s": observed["delivered_time_s"],
                "sample_time_s": observed["sample_time_s"],
                "actor_estimate": estimate,
            },
        }
    events = []
    angle = spec.transform[2]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    offset = np.array(spec.transform[:2])
    actor_indexes = {actor.id: index for index, actor in enumerate(spec.actors)}
    for event in spec.events:
        actual = [row for row in ledger if row["event_id"] == event.id]
        starts = [row for row in actual if row["kind"] == "triggered"]
        registered_s = getattr(event, "start_s", None)
        frequency = trace.config.world.step_hz
        registered_tick = ceil(registered_s * frequency) if registered_s is not None else None
        if registered_tick is not None and (
            len(starts) != 1 or abs(starts[0]["time_s"] * frequency - registered_tick) > 1e-8
        ):
            raise ValueError(f"{event.id} starts outside its registered world-clock tick")
        error = 0.
        track = trace.story.tracks[:, actor_indexes[event.actor_id], :2]
        for start in starts:
            tick = round(start["time_s"] * frequency)
            position = np.asarray(start["xy_m"])
            for point in event.waypoints:
                end_position = rotation @ point.xy_m + offset
                duration = ceil(point.travel_s * frequency)
                available = min(duration, len(track) - 1 - tick)
                fraction = np.arange(available + 1)[:, None] / duration
                expected = position + fraction * (end_position - position)
                error = max(error, float(np.linalg.norm(track[tick:tick + available + 1] - expected, axis=1).max()))
                if available < duration:
                    break
                tick += duration
                position = end_position
        if error > 1e-8:
            raise ValueError(f"executed actor track deviates from registered waypoints for {event.id}")
        events.append({"event_id": event.id, "actor_id": event.actor_id,
                       "registered_start_s": registered_s, "registered_tick": registered_tick,
                       "registered_gate": event.trigger_region_id,
                       "registered_waypoints": [{"xy_m": point.xy_m, "travel_s": point.travel_s}
                                                for point in event.waypoints],
                       "max_waypoint_path_error_m": error,
                       "actual": actual})
    return {"all_starts_registered_on_world_clock": bool(events) and
            all(row["registered_start_s"] is not None for row in events),
            "events": events, "response": responses, "continuous_signed_clearance": margins}


def measure_perimeters(course, tr, first_cuts, cell_area, distance):
    result = {}
    previous = course["obstacle_trim_done_s"]
    for name in ("inner_perimeter", "outer_perimeter"):
        row = course[name]
        start, end = row["start_s"], row["end_s"]
        begin_index, end_index = (int(np.argmin(abs(tr.time_s - t))) for t in (start, end))
        closure = np.linalg.norm(tr.position_m[end_index, :2] - tr.position_m[begin_index, :2])
        yaw_change = tr.unwrapped_yaw[end_index] - tr.unwrapped_yaw[begin_index]
        lap = (first_cuts >= start - 1e-8) & (first_cuts <= end + 1e-8)
        entry = (first_cuts > previous + 1e-8) & (first_cuts < start - 1e-8)
        total = int(np.count_nonzero(lap | entry)) * cell_area
        if abs(total - row["added_area_m2"]) > 1e-8:
            raise ValueError(f"first-cut history disagrees with reported perimeter gain for {name}")
        result[name] = {
            "start_s": start,
            "end_s": end,
            "closed": bool(closure < .002 and abs(abs(yaw_change) - 2 * np.pi) < .02),
            "endpoint_gap_m": float(closure),
            "signed_yaw_change_deg": float(np.degrees(yaw_change)),
            "length_m": float(distance[end_index] - distance[begin_index]),
            "closed_loop_first_cut_m2": int(np.count_nonzero(lap)) * cell_area,
            "entry_first_cut_m2": int(np.count_nonzero(entry)) * cell_area,
            "first_cut_m2": total,
            "by_side_m2_including_entry": row["by_side_m2"],
        }
        previous = end
    return result


def measure_dock(course, trace, pose, distance):
    docking = course["docking"]
    if not docking["contact"]:
        raise ValueError("the sealed product trace does not record dock contact")
    tr, story = trace.trajectory, trace.story
    t = docking["charging_start_s"]
    start = docking["corridor_start_s"]
    corridor = (tr.time_s >= start - 1e-9) & (tr.time_s <= t + 1e-9)
    charging = tr.time_s >= t - 1e-9
    x, y, heading = pose
    delta = tr.position_m[:, :2] - [x, y]
    longitudinal = delta @ [np.cos(heading), np.sin(heading)]
    lateral = delta @ [-np.sin(heading), np.cos(heading)]
    angle = tr.unwrapped_yaw - heading
    yaw_error = np.degrees(np.arctan2(np.sin(angle), np.cos(angle)))
    contact_rotor_max = float(story.rotor_fraction[corridor | charging].max())
    contact_command_off = not np.any(story.blade_command[corridor | charging])
    contact_pose_error = float(np.linalg.norm(delta[charging], axis=1).max())
    signed_error = float(longitudinal[charging][0])
    settled = bool(np.all(abs(tr.v_mps[charging]) < 1e-9)
                   and np.all(abs(tr.omega_radps[charging]) < 1e-9))
    verified = bool(contact_rotor_max <= 1e-9 and contact_command_off and settled and contact_pose_error <= .015
                    and abs(lateral[corridor]).max() <= .025 and abs(yaw_error[corridor]).max() <= 3.
                    and longitudinal[corridor].min() >= -.432 and longitudinal[corridor].max() <= .012
                    and np.all((tr.v_mps[corridor] >= -1e-9) & (tr.v_mps[corridor] <= .10)))
    if not verified:
        raise ValueError("trace does not substantiate the reported cutter-off charging contact")
    return {
        **docking,
        "verified_contact": verified,
        "trace_signed_longitudinal_contact_error_m": signed_error,
        "trace_corridor_longitudinal_range_m": [float(longitudinal[corridor].min()),
                                                float(longitudinal[corridor].max())],
        "trace_max_contact_pose_error_m": contact_pose_error,
        "trace_max_corridor_lateral_error_m": float(abs(lateral[corridor]).max()),
        "trace_max_corridor_heading_error_deg": float(abs(yaw_error[corridor]).max()),
        "trace_max_corridor_speed_mps": float(tr.v_mps[corridor].max()),
        "trace_max_rotor_fraction_through_contact": contact_rotor_max,
        "trace_blade_command_off_through_contact": contact_command_off,
        "return_distance_to_contact_m": float(np.diff(np.interp(
            [course["return_start_s"], t], tr.time_s, distance))[0]),
        "return_time_to_contact_s": t - course["return_start_s"],
    }


def phase_distances(course, times, step, on_grass, active, repeated):
    boundaries = {
        "start": 0.,
        "primary_sweep": course["primary_stop_s"],
        "deferred_and_obstacle_repair": course["obstacle_trim_done_s"],
        "inner_loop_entry": course["inner_start_s"],
        "inner_loop": course["inner_done_s"],
        "outer_loop_entry": course["trim_start_s"],
        "outer_loop": course["trim_done_s"],
        "return_dock_and_hold": times[-1],
    }
    result = {}
    start = boundaries.pop("start")
    for name, end in boundaries.items():
        weight = np.clip((np.minimum(times[1:], end) - np.maximum(times[:-1], start)) / np.diff(times), 0., 1.)
        distance = step * weight
        result[name] = {
            "distance_m": float(distance.sum()),
            "grass_blade_off_distance_m": float(distance[on_grass & ~active].sum()),
            "repeated_active_centerline_m": float(distance[repeated].sum()),
        }
        start = end
    return result


def measure(run, case_id):
    spec, trace, verdict = load_episode(run, case_id)
    if not verdict["passed"]:
        raise ValueError(f"{case_id} needs a passing sealed episode")
    episode = run / "episodes" / case_id
    course = read_json(episode / "continuous-course.json")
    regions = resolve_regions(spec)
    coverage, grid, cut, excluded = coverage_level(spec, trace, regions, .01)
    if (grid.target_id != verdict["metrics"]["target_id"]
            or abs(coverage["first_cut_m2"] - verdict["metrics"]["target_cut_area_m2"]) > 1e-8):
        raise ValueError("trace, stated coverage and target grid disagree")
    fine = [coverage_level(spec, trace, regions, resolution)[0] for resolution in (.005, .002)]
    gx, gy = np.meshgrid(grid.x_m, grid.y_m)
    rc = xy_to_grid(trace.terrain, np.column_stack((gx.ravel(), gy.ravel())))
    first_cut = trace.cut_state.t_first_cut_s[rc[:, 0], rc[:, 1]].reshape(gx.shape)
    if not np.array_equal(grid.target_mask & np.isfinite(first_cut), cut):
        raise ValueError("persistent grass cut state disagrees with independent blade sweep")
    first_cuts = first_cut[cut]
    first_s = float(first_cuts.min())
    tr = trace.trajectory
    times, xy = tr.time_s, tr.position_m[:, :2]
    intervals = np.diff(times)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    distance = np.r_[0., np.cumsum(step)]
    on_grass = grass_mask(regions, (xy[:-1] + xy[1:]) * .5)
    active = tr.blade_enabled[:-1]
    if not bool(tr.blade_enabled[np.searchsorted(times, first_s, side="right") - 1]):
        raise ValueError("first-cut timestamp is not within an effective cutter interval")
    before_first = np.clip((first_s - times[:-1]) / intervals, 0., 1.)
    revisited = repeated_centerline_mask(times, xy, grid, first_cut, on_grass, spec.robot.blade_radius_m)
    repeated = revisited & active
    cell_area = grid.resolution_m**2
    yield_results = [cut_yield_windows(times, distance, active & on_grass, first_cuts, cell_area,
                                       window_m, LOW_YIELD_SWATH_FRACTION * 2 * spec.robot.blade_radius_m)
                     for window_m in (WINDOW_M, .05, .20)]
    turf_cut = verdict["metrics"]["target_cut_area_m2"]
    deadhead = float(step[on_grass & ~active].sum())
    main_yield = yield_results[0]
    dock = measure_dock(course, trace, regions.initial_pose, distance)
    audit = {
        "case_id": case_id,
        "state_id": trace.state_id,
        "episode_manifest_sha256": hash_file(episode / "manifest.json"),
        "target_id": grid.target_id,
        "first_cut_time_s": first_s,
        "first_cut_xy_m": [float(np.interp(first_s, times, coord)) for coord in xy.T],
        "first_cut_approach_m": float(step @ before_first),
        "first_cut_approach_on_grass_m": float(step @ (before_first * on_grass)),
        "distance_m": float(distance[-1]),
        "elapsed_s": float(times[-1]),
        "cut_to_charging_s": dock["charging_start_s"] - first_s,
        "dock_contact_time_s": dock["charging_start_s"],
        "grass_distance_m": float(step[on_grass].sum()),
        "grass_blade_off_distance_m": deadhead,
        "non_grass_distance_m": float(step[~on_grass].sum()),
        "blade_active_distance_m": float(step[active].sum()),
        "blade_active_grass_distance_m": float(step[active & on_grass].sum()),
        "revisited_cut_grass_distance_m": float(step[revisited].sum()),
        "repeated_active_centerline_m": float(step[repeated].sum()),
        "repeated_effective_contact_area_m2": verdict["metrics"]["repeat_area_m2"],
        "grass_zero_new_cut_distance_m": deadhead + main_yield["zero_new_cut_active_grass_m"],
        "grass_low_or_no_yield_distance_m": deadhead + main_yield["low_yield_active_grass_m"],
        "total_first_cut_m2_per_m": turf_cut / distance[-1],
        "phase_distances": phase_distances(course, times, step, on_grass, active, repeated),
        "yield_window_sensitivity": yield_results,
        "coverage": coverage,
        "coverage_finer_grids": fine,
        "body_and_cutter_clearance": verdict["clearance"],
        "cutting_lawn_clearance_m": course["cutting_lawn_clearance_m"],
        "cutting_footprint_stayed_in_lawn": course["travelling_footprint_stayed_in_lawn_while_cutting"],
        "perimeters": measure_perimeters(course, tr, first_cuts, cell_area, distance),
        "dock": dock,
        "actors": measure_actor_response(spec, trace, course, read_json(episode / "actor-events.json"),
                                         read_json(episode / "observation-action-log.json")),
        "dynamic_recovery": {key: course[key] for key in (
            "primary_cut_area_m2", "pending_dynamic_area_m2", "dynamic_recovered_area_m2",
            "post_recovery_area_m2", "obstacle_trim_added_m2", "prefix_identical",
            "still_occupied_when_departed", "other_cut_while_actor_still_present",
            "revisit_observation_clear") if key in course},
        "assertions": verdict["assertions"],
    }
    return audit, (spec, trace, regions, grid, cut, excluded, on_grass, repeated)


def draw_comparison(path, audits, geometry):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    background, text = "#f6f6f0", "#22372b"
    turf_colors = ["#e8bf74", "#87a961", "#777e7b"]
    route_colors = ["#718585", "#c05826", "#175147", "#58427e"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 4.65), facecolor=background, layout="constrained")
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = font_manager.FontProperties(fname=font_path) if font_path.is_file() else None
    fig.suptitle("同一块草坪 · 两次实际作业" if font else "Same lawn, two recorded mowing missions",
                 fontsize=19, fontproperties=font, fontweight="bold", color=text)
    common_xy = np.concatenate([entry[1].trajectory.position_m[:, :2] for entry in geometry])
    for ax, audit, (_, trace, regions, grid, cut, excluded, on_grass, repeated) in zip(
        (left, right), audits, geometry, strict=True
    ):
        image = np.zeros_like(cut, dtype=int)
        image[cut] = 1
        image[excluded] = 2
        half = grid.resolution_m / 2
        extent = (grid.x_m[0] - half, grid.x_m[-1] + half,
                  grid.y_m[0] - half, grid.y_m[-1] + half)
        ax.set_facecolor("#e4e8e0")
        ax.imshow(np.ma.masked_array(image, mask=~grid.target_mask), extent=extent,
                  origin="lower", interpolation="nearest", cmap=ListedColormap(turf_colors), vmin=0, vmax=2)
        for region in regions.regions:
            if region.kind == "solid":
                ax.add_patch(Polygon(region.polygon_xy_m, facecolor="#b69e82", edgecolor="#735b45", lw=.6))
        tr = trace.trajectory
        xy = tr.position_m[:, :2]
        segments = np.stack((xy[:-1], xy[1:]), axis=1)
        moved = np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10
        active = tr.blade_enabled[:-1]
        categories = (~on_grass, on_grass & ~active, on_grass & active & ~repeated, repeated)
        for mask, color, width, opacity in zip(categories, route_colors, (1.2, 1.25, .9, .95),
                                                (1., .88, .6, .75), strict=True):
            ax.add_collection(LineCollection(segments[mask & moved], colors=color,
                                             linewidths=width, alpha=opacity))
        ax.scatter(*regions.initial_pose[:2], marker="s", s=43, color="#182b27", zorder=5)
        ax.scatter(*audit["first_cut_xy_m"], marker="o", s=58, facecolors="#f5fff2",
                   edgecolors="#182b27", linewidths=1.35, zorder=5)
        area = audit["coverage"]["first_cut_m2"]
        fraction = audit["coverage"]["fixed_target_coverage"]
        title = (f"{audit['case_id']}\n实割 {area:.3f} m² · 固定目标覆盖 {fraction:.2%}\n"
                 f"首割 {audit['first_cut_time_s']:.2f} 秒 · 行程 {audit['distance_m']:.2f} 米" if font else
                 f"{audit['case_id']}\n{area:.3f} m² cut · {fraction:.2%} of fixed target\n"
                 f"First cut {audit['first_cut_time_s']:.2f} s · Route {audit['distance_m']:.2f} m")
        ax.set_title(title, color=text, fontproperties=font, fontsize=12)
        ax.set(xlim=(min(common_xy[:, 0].min(), extent[0]) - .20, max(common_xy[:, 0].max(), extent[1]) + .20),
               ylim=(min(common_xy[:, 1].min(), extent[2]) - .15, max(common_xy[:, 1].max(), extent[3]) + .15),
               aspect="equal", xlabel="m", ylabel="m")
    labels = ("未割", "已割", "已证不可达") if font else ("Uncut target", "Cut target", "Proved excluded")
    handles = [Patch(facecolor=color, label=label) for color, label in zip(turf_colors, labels, strict=True)]
    labels = (("铺装行程", "草坪空驶", "有效刀盘行程", "带刀重访轨迹") if font else
              ("Off grass", "Blade off on grass", "Cutter-active travel", "Repeated centerline"))
    handles.extend(Line2D([], [], color=color, label=label)
                   for color, label in zip(route_colors, labels, strict=True))
    handles.extend([Line2D([], [], marker="s", linestyle="", color="#182b27",
                           label="充电桩" if font else "Dock"),
                    Line2D([], [], marker="o", linestyle="", markerfacecolor="#f5fff2",
                           color="#182b27", label="首次实割" if font else "First actual cut")])
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=9, prop=font)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def compare(baseline, run, case_id, output):
    old, old_geometry = measure(baseline, BASELINE_CASE_ID)
    new, new_geometry = measure(run, case_id)
    old_spec, _, old_regions, *_ = old_geometry
    new_spec, _, new_regions, *_ = new_geometry
    old_surfaces = tuple(item for item in old_regions.regions if item.kind != "trigger")
    new_surfaces = tuple(item for item in new_regions.regions if item.kind != "trigger")
    if (old["target_id"] != new["target_id"] or old_surfaces != new_surfaces
            or old_spec.robot != new_spec.robot or old_spec.clearance_m != new_spec.clearance_m
            or old_regions.initial_pose != new_regions.initial_pose):
        raise ValueError("a valid comparison requires the same fixed lawn, clearances, dock and robot")

    distance_fields = (
        "first_cut_time_s", "first_cut_approach_m", "first_cut_approach_on_grass_m", "elapsed_s", "distance_m",
        "blade_active_distance_m", "grass_blade_off_distance_m", "revisited_cut_grass_distance_m",
        "repeated_active_centerline_m",
        "repeated_effective_contact_area_m2", "grass_zero_new_cut_distance_m", "grass_low_or_no_yield_distance_m",
        "total_first_cut_m2_per_m", "dock_contact_time_s",
    )
    change = {key: new[key] - old[key] for key in distance_fields}
    change["first_cut_m2"] = new["coverage"]["first_cut_m2"] - old["coverage"]["first_cut_m2"]
    change["fixed_target_coverage_pp"] = 100 * (new["coverage"]["fixed_target_coverage"]
                                               - old["coverage"]["fixed_target_coverage"])
    change["return_distance_to_contact_m"] = (new["dock"]["return_distance_to_contact_m"]
                                              - old["dock"]["return_distance_to_contact_m"])
    radius = new_spec.robot.blade_radius_m
    gap = min(new_spec.robot.length_m, new_spec.robot.width_m) / 2 + new_spec.clearance_m - radius
    summary = {
        "baseline": old,
        "candidate": new,
        "candidate_minus_baseline": change,
        "method": {
            "comparison_scope": ("Sealed simulated missions with the same physical target, robot and dock. "
                                 "Actor schedules and route/controller behavior can differ between cases."),
            "distance": ("Planar chassis-center chord length at recorded world ticks. "
                         "Each interval uses midpoint grass and the left-tick effective cutter state. "
                         "Pivots in place contribute no travel distance."),
            "first_cut": ("Earliest finite first-cut timestamp on the fixed 10 mm grass target. "
                          "The persistent cut mask is checked against an independent continuous disc sweep."),
            "repeated_active_centerline": ("Distance with the effective cutter center over a target raster cell "
                                           "whose first-cut timestamp precedes a certified intervening exit "
                                           "of the cutter disc from the cell center. Partial swath overlap is "
                                           "reported separately as repeated effective contact area."),
            "revisited_cut_grass_distance_m": ("Same centerline revisit geometry for all grass travel. "
                                              "This includes both effective and ineffective cutter states."),
            "low_or_no_yield_distance": ("Grass distance with an ineffective cutter plus active grass distance "
                                         "in 10 cm windows with first-cut yield below 10% of the nominal full "
                                         "cutter swath. Windows restart at grass, translation or effective "
                                         "cutter breaks. Stationary cut area is credited separately. "
                                         "5 cm and 20 cm windows give sensitivity."),
            "coverage": ("The lower bound is executed first-cut area divided by every fixed target cell. The "
                         "upper bound excludes target centers within the proven clearance distance of grass "
                         "boundaries and solids, using the chassis inscribed disc and triangle inequality. "
                         "The actual global optimum lies between executed area and this static upper bound. "
                         "The unresolved area can include additional geometric or maneuvering limits."),
            "clearance_exclusion_distance_m": gap,
            "actor_clearance": ("Continuous lower bound from signed oriented chassis-to-actor distance minus "
                                "actor radius and registered keep-out; subtracts the within-tick bound on "
                                "relative translation and angular movement."),
            "dock_contact": ("Registered simulated latch pose and a forward corridor at no more than 0.10 m/s. "
                             "The trace must show a fully stopped rotor, blade command off, and settled "
                             "chassis at the charging pose."),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    plot = output / "efficiency-comparison.png"
    draw_comparison(plot, (old, new), (old_geometry, new_geometry))
    summary["comparison_plot_sha256"] = hash_file(plot)
    write_json(output / "efficiency-comparison.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.baseline, args.run, args.case_id, args.output)


if __name__ == "__main__":
    main()
