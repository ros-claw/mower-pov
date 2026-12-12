"""Compare executed mower paths and independent 1 cm cutter sweeps on a shared yard."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_mowing_path import audit_interval
from morning_yard_map import font
from mower_pov.cases.coverage_v2 import TargetGrid, _sweep, build_target_grid
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.regions import RegionSet, resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.cases.resolve import canonical_digest
from mower_pov.contracts import Trajectory
from product_minimap import MapProjection

INK = "#162F28"
MUTED = "#506861"
GROUND = "#FAF9F3"
RULE = "#CAD7CC"
MOW = "#13745D"
OFF = "#B4562F"
UNCUT = "#E1E6D9"
ONCE = "#85C794"
REPEAT = "#226558"
PLANTER = "#9E785D"
TOY = "#477796"
PLOT = (988, 406)
AA = 2


@dataclass(frozen=True)
class Mission:
    regions: RegionSet
    grid: TargetGrid
    path: Trajectory
    cut: np.ndarray
    repeat: np.ndarray
    metrics: dict
    toy_xy_m: tuple


def motion_metrics(path):
    """Share blade-state timing and numerical motion tolerances with the route audit."""
    audit = audit_interval(path, float(path.time_s[0]), float(path.time_s[-1]))
    return {name: audit[name] for name in ("elapsed_s", "travel_m", "blade_off_travel_m", "in_place_turn_s")}


def conditions_id(case):
    """Only the selected plan and its acceptance threshold may differ."""
    fixed = {key:value for key,value in case.items() if key not in ("id", "planner", "expected")}
    fixed["expected"] = {key:value for key,value in case["expected"].items() if key != "min_coverage"}
    return canonical_digest(fixed)


def measure(run, case_id):
    spec, trace, verdict = load_episode(run, case_id)
    if not verdict["passed"]:
        raise ValueError(f"{case_id} is not a passing episode")
    regions = resolve_regions(spec)
    grid = build_target_grid(regions, .01)
    cut, repeat = _sweep(trace.trajectory, grid, spec.robot.blade_radius_m, measure_repeat=True)
    cell_area = grid.resolution_m**2
    metrics = {
        "conditions_id": conditions_id(read_json(run/"episodes"/case_id/"case.json")),
        "case_id": case_id, "state_id": trace.state_id, "target_id": grid.target_id,
        "resolution_m": grid.resolution_m, "blade_radius_m": spec.robot.blade_radius_m,
        "target_area_m2": int(grid.target_mask.sum())*cell_area,
        "target_cut_area_m2": int(cut.sum())*cell_area,
        "repeat_area_m2": int(repeat.sum())*cell_area,
        "target_fraction_cut": int(cut.sum())/int(grid.target_mask.sum()),
        **motion_metrics(trace.trajectory),
    }
    for key in ("target_id", "resolution_m", "target_area_m2", "target_cut_area_m2",
                "repeat_area_m2", "target_fraction_cut"):
        if metrics[key] != verdict["metrics"][key]:
            raise ValueError(f"{case_id} differs from sealed {key}")
    stage = read_json(run/"episodes"/case_id/"continuous-course.json")
    toy = stage["perception"]["map_updates"][-1]
    return Mission(regions, grid, trace.trajectory, cut, repeat, metrics, (toy["x_m"], toy["y_m"]))


def compare_metrics(old, new):
    for key in ("target_id", "blade_radius_m", "conditions_id"):
        if old[key] != new[key]:
            raise ValueError(f"cannot compare missions with different {key}")
    delta = {key: new[key]-old[key] for key in ("elapsed_s", "travel_m", "blade_off_travel_m",
             "in_place_turn_s", "target_cut_area_m2", "repeat_area_m2")}
    delta["coverage_percentage_points"] = 100*(new["target_fraction_cut"]-old["target_fraction_cut"])
    return delta


def _route(d, path, projection):
    points = projection.project(path.position_m[:, :2])
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    for active, color in ((True, MOW), (False, OFF)):
        show = path.blade_enabled[:-1] == active
        if not active:
            show &= distance[:-1] % (16*AA) < 10*AA
        runs = np.flatnonzero(np.diff(np.r_[False, show, False])).reshape(-1, 2)
        for start, end in runs:
            # Include the endpoint at blade transitions and each end of a dash.
            portion = points[np.r_[start:end:8, end]]
            d.line([tuple(p) for p in portion], color, 4*AA, joint="curve")


def _coverage(image, mission, projection):
    grid = mission.grid
    rgba = np.zeros((*grid.target_mask.shape, 4), "uint8")
    for mask, fill in ((grid.target_mask, UNCUT), (mission.cut, ONCE), (mission.repeat, REPEAT)):
        rgba[mask] = (*bytes.fromhex(fill[1:]), 255)
    # Invert y once for the north-up sheet. Align the outer edges of the cells.
    h = grid.resolution_m/2
    corners = [(grid.x_m[0]-h, grid.y_m[-1]+h), (grid.x_m[-1]+h, grid.y_m[0]-h)]
    lo, hi = np.rint(projection.project(corners)).astype(int)
    overlay = Image.fromarray(rgba[::-1]).resize(tuple(hi-lo), Image.Resampling.NEAREST)
    image.paste(overlay, tuple(lo), overlay)


def plot(mission, projection, coverage):
    image = Image.new("RGB", tuple(n*AA for n in PLOT), GROUND)
    d = ImageDraw.Draw(image)
    for kind, fill in (("drivable", "#E1E3DC"), ("grass", "#ECF1E9"), ("solid", PLANTER)):
        for region in mission.regions.regions:
            if region.kind == kind:
                pts = [tuple(xy) for xy in projection.project(region.polygon_xy_m)]
                d.polygon(pts, fill)
                d.line(pts + pts[:1], "#819885", 2*AA, joint="curve")
    if coverage:
        _coverage(image, mission, projection)
    else:
        _route(d, mission.path, projection)

    x, y = projection.project(mission.toy_xy_m)
    a, b = projection.pixels_per_m * np.array([.14, .09])
    d.rounded_rectangle((x-a, y-b, x+a, y+b), 3*AA, TOY)
    d.rectangle((x-a, y-b, x-.25*a, y+b), "#F3AD46")
    dx, dy = projection.project(mission.regions.initial_pose[:2])
    d.rounded_rectangle((dx-20*AA, dy-19*AA, dx+20*AA, dy+19*AA), 6*AA, INK)
    d.text((dx, dy-AA), "桩", font=font(23*AA, "Bold"), fill=GROUND, anchor="mm")
    # A half-metre bar fits in the paving above the dock.
    x, y = 28*AA, 94*AA
    end = x + projection.pixels_per_m*.5
    d.line([(x, y-5*AA), (x, y), (end, y), (end, y-5*AA)], MUTED, 2*AA)
    d.text(((x+end)/2, y-20*AA), "0.5 m", font=font(17*AA), fill=MUTED, anchor="mm")
    return image.resize(PLOT, Image.Resampling.LANCZOS)


def render(output, old, new, delta):
    """Use identical projection, units and legends for both sealed episodes."""
    footprint = [xy for m in (old, new) for r in m.regions.regions if r.kind in {"grass", "drivable"}
                 for xy in r.polygon_xy_m]
    view = MapProjection.fit(footprint, PLOT)
    projection = MapProjection(view.pixels_per_m*AA, tuple(AA*np.array(view.origin_px)))
    sheet = Image.new("RGB", (2160, 1512), GROUND)
    d = ImageDraw.Draw(sheet)

    def text(x, y, label, size, color=INK, weight="Medium", anchor="lm"):
        d.text((x, y), label, font=font(size, weight), fill=color, anchor=anchor)

    def rule(y):
        d.line((64, y, 2096, y), RULE, 2)

    d.rectangle((0, 0, 2160, 132), fill=INK)
    text(64, 60, "晨光里的后院", 52, GROUND, "Bold")
    text(430, 64, "全程轨迹与覆盖对照", 32, "#B8DBBD")
    m = old.metrics
    text(2096, 64, f'固定目标  {m["target_area_m2"]:.3f} m²     /     刀盘直径  {m["blade_radius_m"]*200:g} cm'
         '     /     网格  1 cm', 26, GROUND, "Medium", "rm")
    for x, run, label in ((64, old, "原路线"), (1108, new, "新路线")):
        m = run.metrics
        text(x, 188, m["case_id"].split("-")[0], 44, MOW, "Bold")
        text(x+122, 192, label, 31, INK, "Bold")
        text(x+PLOT[0], 191, f'仿真时长  {m["elapsed_s"]:.1f} s', 25, MUTED, anchor="rm")
        for offset, title, value in (
            (0, "总里程", f'{m["travel_m"]:.2f} m'),
            (310, "关刀里程", f'{m["blade_off_travel_m"]:.2f} m'),
            (650, "原地转向", f'{m["in_place_turn_s"]:.1f} s'),
        ):
            text(x+offset, 266, title, 24, MUTED)
            text(x+offset+120, 263, value, 34, INK, "Bold")
        sheet.paste(plot(run, projection, False), (x, 304))
        for offset, title, value in (
            (0, "覆盖率", f'{m["target_fraction_cut"]:.2%}'),
            (310, "已割面积", f'{m["target_cut_area_m2"]:.3f} m²'),
            (650, "重割面积", f'{m["repeat_area_m2"]:.3f} m²'),
        ):
            text(x+offset, 819, title, 24, MUTED)
            text(x+offset+120, 816, value, 34, INK, "Bold")
        sheet.paste(plot(run, projection, True), (x, 859))
    rule(230)
    rule(772)
    d.line((1080, 161, 1080, 1320), RULE, 2)
    for x, col, label in ((303, MOW, "开刀行驶"), (548, OFF, "关刀行驶"),
                          (1350, MOW, "开刀行驶"), (1595, OFF, "关刀行驶")):
        if col == OFF:
            for pos in range(x, x+58, 20):
                d.line((pos, 733, pos+13, 733), col, 5)
        else:
            d.line((x, 733, x+55, 733), col, 5)
        text(x+72, 732, label, 22, MUTED)
    for start in (235, 1279):
        for offset, fill, label in ((0, UNCUT, "未割"), (169, ONCE, "割过一次"),
                                    (375, REPEAT, "重割"), (545, PLANTER, "花坛")):
            x = start+offset
            d.rounded_rectangle((x, 1279, x+34, 1303), 5, fill)
            text(x+48, 1289, label, 22, MUTED)
    d.rectangle((0, 1341, 2160, 1512), "#E8EFE5")
    text(64, 1395, "新路线变化", 31, INK, "Bold")
    for x, label, value in (
        (334, "里程", f'{delta["travel_m"]:+.2f} m'),
        (640, "关刀里程", f'{delta["blade_off_travel_m"]:+.2f} m'),
        (1000, "原地转向", f'{delta["in_place_turn_s"]:+.1f} s'),
        (1350, "覆盖率", f'{delta["coverage_percentage_points"]:+.2f} 个百分点'),
        (1774, "重割面积", f'{delta["repeat_area_m2"]:+.3f} m²'),
    ):
        text(x, 1398, label, 24, MUTED)
        text(x+118, 1395, value, 28, INK, "Bold")
    text(64, 1457, "轨迹按机身中心绘制，虚线包含出桩和返航。重割面积指经历至少两次独立切割的草地，已计入已割面积。"
         "蓝黄色标记为相机最后观测到的玩具车。", 22, MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-run", type=Path, required=True)
    parser.add_argument("--old-case-id", default="U09-280-u08-planner")
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument("--new-case-id", default="U10-morning-yard")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must use the .png extension")
    old = measure(args.old_run, args.old_case_id)
    new = measure(args.new_run, args.new_case_id)
    delta = compare_metrics(old.metrics, new.metrics)
    render(args.output, old, new, delta)
    write_json(args.output.with_suffix(".json"), {
        "previous": old.metrics, "current": new.metrics, "new_minus_old": delta,
        "sha256": hash_file(args.output),
    })


if __name__ == "__main__":
    main()
