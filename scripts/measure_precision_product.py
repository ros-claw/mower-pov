"""Measure two precision missions against the same persistent turf cells."""

import argparse
from base64 import b64decode
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from mower_pov.cases.coverage_v2 import _sweep, build_target_grid
from mower_pov.cases.enclosed_course import boundary_distances
from mower_pov.cases.evidence import load_episode, write_json
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json


BASE_CASE = "U05-efficient-mission"
CASE = "U06-precision-mission"


def _measure(spec, trace, grid, edges):
    tr = trace.trajectory
    cut, repeat = _sweep(tr, grid, spec.robot.blade_radius_m, measure_repeat=True)
    step = np.linalg.norm(np.diff(tr.position_m[:, :2], axis=0), axis=1)
    travel = float(step.sum())
    area = grid.resolution_m**2
    work = int(cut.sum()) * area
    band = grid.target_mask & (edges.min(axis=0) < .25)
    return {
        "state_id": trace.state_id,
        "travel_m": travel,
        "blade_off_travel_m": float(step[~tr.blade_enabled[:-1]].sum()),
        "first_cut_m2": work, "repeat_cut_m2": int(repeat.sum())*area,
        "first_cut_m2_per_travel_m": work/travel,
        "coverage": int(cut.sum())/int(grid.target_mask.sum()),
        "edge_band_first_cut_m2": int((band & cut).sum())*area,
        "edge_band_target_m2": int(band.sum())*area,
    }, cut, repeat


def _blade_distance(trace, start, stop):
    tr = trace.trajectory
    time = tr.time_s[:-1]
    interval = (time >= start) & (time < stop) & tr.blade_enabled[:-1]
    return float(np.linalg.norm(np.diff(tr.position_m[:, :2], axis=0)[interval], axis=1).sum())


def _picture(output, grid, records):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    fig.subplots_adjust(left=.07, right=.98, bottom=.14, top=.85, hspace=.47, wspace=.20)
    extent = [grid.x_m[0]-.005, grid.x_m[-1]+.005, grid.y_m[0]-.005, grid.y_m[-1]+.005]
    palette = np.array([[.95, .95, .92], [.93, .71, .34], [.33, .67, .41], [.18, .39, .32]])
    phase_handles = {}
    for i, (label, trace, stats, cut, repeat, phases) in enumerate(records):
        ax = axes[0, i]
        stage = grid.target_mask.astype(int)
        stage[cut] = 2
        stage[repeat] = 3
        ax.imshow(palette[stage], origin="lower", extent=extent)
        ax.set_title(f"{label}   {stats['coverage']:.2%}   |   {stats['travel_m']:.1f} m")
        ax.set_ylabel("Y (m)")
        ax.set_xlabel("X (m)")
        ax = axes[1, i]
        tr = trace.trajectory
        for key, start, stop, color in phases:
            interval = (tr.time_s >= start) & (tr.time_s < stop)
            coordinates = tr.position_m[interval, :2]
            if len(coordinates):
                ax.plot(*coordinates.T, color=color, lw=1.25)
                phase_handles.setdefault(key, Line2D([0], [0], color=color, label=key))
        ax.set_aspect("equal")
        ax.set(xlim=(extent[0]-.95, extent[1]+.1), ylim=extent[2:])
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
    cells = ("Outside shared target", "Uncut", "Cut once", "Revisited with blade on")
    fig.legend([Patch(facecolor=color) for color in palette], cells, ncol=4,
               loc="upper center", bbox_to_anchor=(.5, .935), frameon=False, fontsize=9)
    order = ("Primary", "Infield repair", "Obstacle trim", "Inner repair", "Outer lap", "Dock")
    fig.legend(handles=[phase_handles[key] for key in order if key in phase_handles], ncol=3,
               loc="lower center", bbox_to_anchor=(.5, .025), frameon=False, fontsize=9)
    fig.suptitle("Coverage and route on the same 1 cm target", fontweight="bold", y=.97)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _save_sensor_examples(examples, folder):
    for index, row in enumerate(examples, 1):
        rgb = b64decode(row["rgb8_base64"])
        depth = b64decode(row["depth_f32le_base64"])
        if sha256(rgb+depth).hexdigest() != row["pixels_sha256"]:
            raise ValueError("sensor capture integrity check failed")
        size = row["width"], row["height"]
        image = Image.frombytes("RGB", size, rgb)
        image.resize((size[0]*4, size[1]*4), Image.Resampling.NEAREST).save(folder/f"toy-rgb-{index}.png")
        z = np.frombuffer(depth, dtype="<f4").reshape(size[::-1])
        distance = np.where(np.isfinite(z), z, 4.)
        visual = (np.clip(distance/4., 0., 1.)*255).astype(np.uint8)
        Image.fromarray(visual).resize((size[0]*4, size[1]*4), Image.Resampling.NEAREST).save(
            folder/f"toy-depth-{index}.png")


def compare(baseline, numeric, output, *, baseline_case=BASE_CASE, case_id=CASE, allow_cutter_change=False):
    old_spec, old, old_verdict = load_episode(baseline, baseline_case)
    spec, new, verdict = load_episode(numeric, case_id)
    same_robot = old_spec.robot == spec.robot
    same_chassis = replace(old_spec.robot, blade_radius_m=spec.robot.blade_radius_m) == spec.robot
    if (not all(row["passed"] for row in (old_verdict, verdict))
            or not (same_robot or allow_cutter_change and same_chassis)):
        raise ValueError("comparison needs passing runs and an identical chassis; cutter changes require opt-in")
    old_regions = resolve_regions(old_spec)
    grid = build_target_grid(old_regions, .01)
    new_grid = build_target_grid(resolve_regions(spec), .01)
    if spec.task == "ordered-yard" and grid.target_id != new_grid.target_id:
        raise ValueError("ordered yard comparison requires the original fixed grass target")
    if (not np.array_equal(grid.x_m, new_grid.x_m) or not np.array_equal(grid.y_m, new_grid.y_m)
            or np.any(grid.target_mask & ~new_grid.target_mask)):
        raise ValueError("comparison target is not a subset of the new task")
    edges = boundary_distances(grid, resolve_regions(lawn_spec(old_spec)))
    old_stats, old_cut, old_repeat = _measure(old_spec, old, grid, edges)
    new_stats, new_cut, new_repeat = _measure(spec, new, grid, edges)
    prior = read_json(baseline/"episodes"/baseline_case/"continuous-course.json")
    course = read_json(numeric/"episodes"/case_id/"continuous-course.json")
    old_label, new_label = baseline_case.split("-",1)[0], case_id.split("-",1)[0]
    perimeters = {}
    for label, trace, stage in ((old_label, old, prior), (new_label, new, course)):
        perimeters[label] = {}
        for key, start, stop, area in (
            ("planter", "obstacle_trim_start_s", "obstacle_trim_done_s", "planter_trim_added_m2"),
            ("inner", "inner_start_s", "inner_done_s", "inner_added_m2"),
            ("outer", "trim_start_s", "trim_done_s", "outer_added_m2"),
        ):
            perimeters[label][key] = {"new_cut_m2": stage.get(area),
                                     "cutter_active_travel_m": _blade_distance(trace, stage[start], stage[stop])}
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "common_target_id": grid.target_id,
        "common_target_m2": int(grid.target_mask.sum())*.0001,
        "new_mission_target_m2": int(new_grid.target_mask.sum())*.0001,
        "cutter_diameter_m":{old_label:2*old_spec.robot.blade_radius_m,
                             new_label:2*spec.robot.blade_radius_m},
        "new_mission_native_metrics": verdict["metrics"],
        "baseline": old_stats,
        "candidate": new_stats,
        "delta": {k: new_stats[k]-old_stats[k] for k in new_stats if k != "state_id"},
        "phases": perimeters,
    }
    prefix = new_label.lower()
    write_json(output/f"{prefix}-comparison.json", report)
    perception = course["perception"]
    _save_sensor_examples([*perception["sensor_examples"], *perception.get("later_sensor_examples",())], output)
    records = []
    for label, trace, stats, cut, repeat, phase in (
        (old_label, old, old_stats, old_cut, old_repeat, prior),
        (new_label, new, new_stats, new_cut, new_repeat, course),
    ):
        obstacle = phase["obstacle_trim_start_s"]
        recovery = phase.get("recovery_start_s") if label != "U05" else None
        primary_stop = obstacle if recovery is None else recovery
        phases = [("Primary", 0., primary_stop, "#3b629b")]
        if recovery is not None:
            phases.append(("Infield repair", recovery, obstacle, "#a53161"))
        phases.extend((
            ("Obstacle trim", obstacle, phase["inner_start_s"], "#9f5e33"),
            ("Inner repair", phase["inner_start_s"], phase["trim_start_s"], "#ab8d32"),
            ("Outer lap", phase["trim_start_s"], phase["return_start_s"], "#08775d"),
            ("Dock", phase["return_start_s"], trace.trajectory.time_s[-1]+1., "#717072"),
        ))
        records.append((label, trace, stats, cut, repeat, phases))
    _picture(output/f"{prefix}-coverage-route.png", grid, records)
    print(output/f"{prefix}-comparison.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--numeric", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-case", default=BASE_CASE)
    parser.add_argument("--case-id", default=CASE)
    parser.add_argument("--allow-cutter-change", action="store_true")
    args = parser.parse_args()
    compare(args.baseline, args.numeric, args.output, baseline_case=args.baseline_case, case_id=args.case_id,
            allow_cutter_change=args.allow_cutter_change)


if __name__ == "__main__":
    main()
