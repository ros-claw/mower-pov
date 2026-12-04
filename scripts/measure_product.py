"""Reconstruct U04 phase coverage and animal response from sealed evidence."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Polygon
import numpy as np

from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.hero import _truncate
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.terrain import xy_to_grid
from measure_enclosed import _stopping_times
from render_product import CASE_ID

COLORS = ("#e8bd73", "#548052", "#217f90", "#9bad59", "#bfdb75", "#565e59")


def _area(cells, grid):
    return round(np.count_nonzero(cells) * grid.resolution_m**2, 8)


def _phase_windows(stage, final_time):
    windows = [
        ("主扫", 0., "primary_stop_s"),
        ("回访补割", stage["recovery_start_s"], "recovery_done_s"),
    ]
    if "inner_perimeter" in stage:
        windows.append(("障碍补割", stage["obstacle_trim_start_s"], "obstacle_trim_done_s"))
        windows.append(("第一圈 · 靠内修边", stage["inner_start_s"], "inner_done_s"))
        windows.append(("第二圈 · 靠外修边", stage["trim_start_s"], "trim_done_s"))
        windows.append(("停刀返回充电桩", stage["return_start_s"], None))
    else:
        windows.append(("内边修边", stage["inner_start_s"], "inner_done_s"))
        windows.append(("八边闭环与回桩", stage["trim_start_s"], None))
    return [(label, start, stage[key] if key is not None else final_time)
            for label, start, key in windows]


def _plot(destination, grid, regions, trace, stage, masks, proven, spans):
    font = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    image = np.full(grid.target_mask.shape, 0, np.uint8)
    revised = len(spans) == 6
    colors = (("#e8bd73", "#466d4d", "#268b99", "#829650", "#83b356", "#c4dd77", "#565e59")
              if revised else COLORS)
    phase_colors = tuple(index+1 for index in range(len(spans)-1)) + (len(colors)-2,)
    image[proven] = len(colors)-1
    extent = (*grid.x_m[[0, -1]], *grid.y_m[[0, -1]])
    half = grid.resolution_m / 2
    extent = tuple(value + sign*half for value, sign in zip(extent, (-1, 1, -1, 1), strict=True))
    times = trace.trajectory.time_s
    points = trace.trajectory.position_m[:, :2]
    dock = stage["dock_pose"][:2]
    fig, axes = plt.subplots(2, 3 if revised else 2, figsize=(15.4, 7.4) if revised else (12.6, 9.6),
                             layout="constrained", facecolor="#f4f4ec")
    fig.suptitle("U04 · 同一块草坪的累计作业状态", fontsize=20, fontproperties=font, color="#21392b")
    for index, (ax, cut, (title, start, end)) in enumerate(zip(axes.flat, masks, spans, strict=True), 1):
        image[cut & (image == 0)] = phase_colors[index-1]
        ax.set_facecolor("#e4e7df")
        ax.imshow(np.ma.masked_array(image, mask=~grid.target_mask), origin="lower", extent=extent,
                  interpolation="nearest", cmap=ListedColormap(colors), vmin=0, vmax=len(colors)-1)
        for region in regions.regions:
            if region.kind == "drivable":
                ax.add_patch(Polygon(region.polygon_xy_m, facecolor="none", edgecolor="#456557", lw=1.1))
            elif region.kind == "solid":
                ax.add_patch(Polygon(region.polygon_xy_m, facecolor="#a88a70", edgecolor="#5d493d", lw=.8))
        active = (times >= start-1e-8) & (times <= end+1e-8)
        ax.plot(*points[active].T, color="#263a42", lw=.85, alpha=.83)
        if index == len(spans):
            returning = times >= stage["return_start_s"]
            ax.plot(*points[returning].T, color="#46426d", linestyle="--", lw=1.1)
        ax.scatter(*dock, marker="s", c="#31304d", s=25, zorder=5)
        ax.set(xlim=(-4.08, extent[1]+.18), ylim=(extent[2]-.18, extent[3]+.18), aspect="equal",
               xlabel="m", ylabel="m")
        ax.set_title(f"{title} · 累计 {_area(cut, grid):.2f} m²", fontproperties=font, fontsize=14)
    labels = ("剩余未割", "主扫", "动态缺口回补") + (("障碍补割",) if revised else ()) + (
        "内圈新增" if revised else "内边新增", "外圈新增" if revised else "外边新增", "几何已证不可达")
    fig.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(colors, labels, strict=True)],
               loc="outside lower center", ncol=len(labels), frameon=False, prop=font)
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def _event_times(episode, trace, spec, stage):
    actions = read_json(episode/"observation-action-log.json")["actions"]
    events = read_json(episode/"actor-events.json")
    details = {}
    segments = read_json(episode/"hero-stage.json")["segments"]
    for actor in ("dog", "hedgehog"):
        command = next(row["time_s"] for row in actions if row["mode"] == "BRAKE" and row["blocked_by"] == actor)
        wait = next(row["time_s"] for row in actions if row["time_s"] >= command and row["mode"] == "WAIT")
        completed_wait = (stage["deferral"]["time_s"] if actor == "hedgehog" else
                          next(row["time_s"] for row in actions if row["time_s"] > wait and row["mode"] == "RESUME"))
        timing = _stopping_times(trace, command, spec)
        details[actor] = {**timing, "brake_to_drive_settled_s":timing["drive_settled_s"]-command,
                          "brake_to_rotor_settled_s":timing["rotor_settled_s"]-command,
                          "wait_start_s":wait, "wait_ended_s":completed_wait,
                          "wait_duration_s":completed_wait-wait, "reroute_triggered":actor == "hedgehog",
                          "same_row_resume_s":completed_wait if actor == "dog" else None}
    west = next(row for row in segments if row["label"] == "interior-west-row" and row["kind"] == "line")
    trajectory = trace.trajectory
    cut = (trajectory.time_s >= west["start_s"]) & (trajectory.time_s < west["end_s"]) & trajectory.blade_enabled
    details["hedgehog"]["another_row_cut_s"] = float(trajectory.time_s[cut][0])
    return details, events


def _lap_attribution(trace, grid, stage):
    """Distinguish first cuts during the closed loop from those during its entry."""
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    cells = xy_to_grid(trace.terrain, np.column_stack((x.ravel(), y.ravel())))
    times = trace.cut_state.t_first_cut_s[cells[:, 0], cells[:, 1]].reshape(x.shape)[grid.target_mask]
    attribution = {}
    before = stage["obstacle_trim_done_s"]
    for name in ("inner_perimeter", "outer_perimeter"):
        lap = stage[name]
        start, end = lap["start_s"], lap["end_s"]
        entry = np.count_nonzero((times > before+1e-8) & (times < start-1e-8))
        orbit = np.count_nonzero((times >= start-1e-8) & (times <= end+1e-8))
        area = grid.resolution_m ** 2
        if abs((entry+orbit)*area-lap["added_area_m2"]) > 1e-8:
            raise ValueError(f"first-cut area differs from the reported {name} phase")
        attribution[name] = {"entry_first_cut_m2":round(entry*area, 8),
                             "closed_loop_first_cut_m2":round(orbit*area, 8)}
        before = end
    return attribution


def measure(run, destination):
    spec, trace, verdict = load_episode(run, CASE_ID)
    if not verdict["passed"]:
        raise ValueError("U04 measurements require a passing sealed run")
    destination.mkdir(parents=True, exist_ok=True)
    episode = run/"episodes"/CASE_ID
    stage = read_json(episode/"continuous-course.json")
    actors, events = _event_times(episode, trace, spec, stage)
    regions = resolve_regions(spec)
    revised = "inner_perimeter" in stage
    windows = _phase_windows(stage, trace.trajectory.time_s[-1])
    geometry = destination/"U04-coverage-stages.png"
    attribution = None
    results = []
    for resolution in (.01, .005, .002):
        grid = build_target_grid(regions, resolution)
        proven = build_reference(spec, regions, [], resolution).proven_unreachable_mask
        masks = [swept_target_mask(_truncate(trace.trajectory, end+1e-9), grid,
                                   spec.robot.blade_radius_m) for _, _, end in windows[:-1]]
        final = swept_target_mask(trace.trajectory, grid, spec.robot.blade_radius_m)
        masks.append(final)
        if np.any(proven & final):
            raise ValueError("executed cutting contradicts proof of geometric exclusion")
        if resolution == .01:
            if grid.target_id != verdict["metrics"]["target_id"]:
                raise ValueError("measurement uses a different target")
            before_outside = stage["final_cut_area_m2"]-stage["outer_added_m2"]
            expected = [stage["primary_cut_area_m2"], stage["post_recovery_area_m2"]]
            if revised:
                expected.append(stage["post_recovery_area_m2"]+stage["obstacle_trim_added_m2"])
            expected.extend((before_outside, stage["final_cut_area_m2"]))
            if revised:
                expected.append(stage["final_cut_area_m2"])
            np.testing.assert_allclose([_area(item, grid) for item in masks], expected, rtol=0, atol=1e-8)
            _plot(geometry, grid, regions, trace, stage, masks, proven, windows)
            if revised:
                attribution = _lap_attribution(trace, grid, stage)
        draw = _area(grid.target_mask, grid)
        removed, impossible = _area(final, grid), _area(proven, grid)
        results.append({"resolution_m":resolution, "fixed_target_m2":draw, "first_cut_m2":removed,
                        "fixed_target_coverage":removed/draw, "proved_unreachable_m2":impossible,
                        "remaining_unclassified_m2":_area(grid.target_mask & ~final & ~proven, grid),
                        "reachable_coverage_lower_bound":removed/(draw-impossible),
                        "trim_obstacles_m2":_area(masks[2] & ~masks[1], grid) if revised else 0.,
                        "trim_inner_m2":_area(masks[3] & ~masks[2], grid) if revised else
                        _area(masks[2] & ~masks[1], grid),
                        "trim_outer_m2":_area(final & ~masks[3 if revised else 2], grid),
                        "net_gain_recovery_m2":_area(masks[1] & ~masks[0], grid)})
    margin = float(next(row["detail"] for row in verdict["assertions"]
                        if row["name"] == "continuous_actor_protection").split()[0])
    write_json(destination/"U04-measurement.json", {
        "state_id":trace.state_id, "episode_manifest_sha256":hash_file(episode/"manifest.json"),
        "geometry_sha256":hash_file(geometry), "simulation_duration_s":float(trace.trajectory.time_s[-1]),
        "coverage":verdict["metrics"], "convergence":results, "phases":stage, "lap_attribution":attribution,
        "actor_response":actors, "actor_events":events, "min_actor_clearance_over_keepout_m":margin,
        "body_clearance":verdict["clearance"], "assertions":verdict["assertions"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    measure(args.run, args.destination)


if __name__ == "__main__":
    main()
