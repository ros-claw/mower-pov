"""Build the exterior-band and deferred-cut evidence from the sealed U02 trace."""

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
from mower_pov.cases.enclosed_course import boundary_distances
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.hero import _truncate
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from render_enclosed import CASE_ID


_COLORS = ("#e5b971", "#528252", "#218b97", "#87b549")


def _sweeps(spec, trajectory, grid, boundary, stage):
    radius = spec.robot.blade_radius_m
    reserved = grid.target_mask & (boundary_distances(grid, boundary).min(axis=0) < stage["reserved_band_m"])

    def until(time):
        return swept_target_mask(_truncate(trajectory, time + 1e-9), grid, radius)

    primary = until(stage["primary_stop_s"])
    recovery = until(stage["recovery_done_s"])
    final = swept_target_mask(trajectory, grid, radius)
    return primary, recovery, final, reserved


def _area(mask, grid):
    return round(np.count_nonzero(mask) * grid.resolution_m ** 2, 8)


def _plot(path, regions, grid, trace, stage, masks, font):
    primary, recovery, final, reserved = masks
    patch = recovery & ~primary
    trimmed = final & ~recovery
    xx, yy = np.meshgrid(grid.x_m, grid.y_m)
    dt = grid.resolution_m / 2
    extent = (grid.x_m[0] - dt, grid.x_m[-1] + dt, grid.y_m[0] - dt, grid.y_m[-1] + dt)
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.65), facecolor="#f5f6ef", layout="constrained")
    fig.suptitle("同一块草坪｜先割内部、补回避障遗漏、最后修边",
                 fontsize=19, fontproperties=font, color="#193322")
    per_actor = stage.get("recovery_by_actor",{})
    recovered = "蓝绿色为动态避障后新增覆盖"
    if "hedgehog" in per_actor:
        recovered = "蓝绿色补割 · 小狗 %.2f m² · 刺猬 %.2f m²" % (
            per_actor["dog"]["recovered_area_m2"], per_actor["hedgehog"]["recovered_area_m2"])
    panels = (
        (primary.astype(int), "首轮内部作业", "黄色包括预留边带和避障缺口",
         0, stage["primary_stop_s"]),
        (primary.astype(int) + patch.astype(int) * 2, "定点补割", recovered,
         stage["primary_stop_s"], stage["recovery_done_s"]),
        (primary.astype(int) + patch.astype(int) * 2 + trimmed.astype(int) * 3,
         "沿边一周", "浅绿色为最后一圈的新增覆盖",
         stage["trim_start_s"], stage["trim_done_s"]),
    )
    trajectory = trace.trajectory
    times = trajectory.time_s
    for ax, (image, title, subtitle, t0, t1) in zip(axes, panels, strict=True):
        ax.set_facecolor("#dce0d7")
        ax.imshow(np.ma.masked_array(image, mask=~grid.target_mask), extent=extent, origin="lower",
                  cmap=ListedColormap(_COLORS), vmin=0, vmax=3, interpolation="nearest")
        ax.contour(xx, yy, reserved, levels=[.5], colors=["#fbfcf1"], linewidths=.9,
                   linestyles="--", alpha=.9)
        for region in regions.regions:
            if region.kind == "solid":
                color = "#a47454" if "planter" in region.id else "#28587d"
                ax.add_patch(Polygon(region.polygon_xy_m, facecolor=color, edgecolor="#382e22"))
            elif region.kind == "drivable":
                ax.add_patch(Polygon(region.polygon_xy_m, fill=False, linewidth=1.25, edgecolor="#294135"))
        x, y = trajectory.position_m[(times >= t0 - 1e-9) & (times <= t1 + 1e-9), :2].T
        ax.plot(x, y, color="#1d3540", alpha=.82, linewidth=.8)
        ax.scatter(x[0], y[0], color="#faffec", edgecolors="#1d3540", s=25, zorder=4)
        ax.scatter(x[-1], y[-1], color="#1d3540", edgecolors="#faffec", s=19, zorder=4)
        ax.set(xlim=(extent[0]-.22,extent[1]+.22), ylim=(extent[2]-.20,extent[3]+.20),
               aspect="equal", xlabel="m")
        ax.set_title(f"{title}  {t1:.1f} s", fontproperties=font, fontsize=13, pad=9)
        ax.text(.5, -.35, subtitle, va="bottom", ha="center", transform=ax.transAxes,
                fontproperties=font, fontsize=10, color="#294135")
    names = ("未切区域","首轮已切","补回避障遗漏","最后一圈新增")
    handles = [Patch(facecolor=color, label=name) for color, name in zip(_COLORS, names, strict=True)]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, prop=font)
    fig.savefig(path, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)


def _stamp(seconds):
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def _captions(path, trace, motions, actions, stage):
    def leg(label):
        return next(item for item in motions if item["label"] == label)

    resumes = next(row["time_s"] for row in actions if row["mode"] == "RESUME")
    intervals = (
        (0., stage["detected_yield_s"], "开始割内部，外圈预留到最后"),
        (stage["detected_yield_s"], resumes, "小狗横穿，牵引制动并关刀，等待保护区清空"),
        (resumes, resumes + 5., "确认清空后通过，受阻这一段留待补割"),
        (leg("planter-east-cut")["end_s"] - 3., leg("planter-bypass-east")["start_s"] + 3.,
         "草坪内的花坛：在安全余量内收刀、退出并绕行"),
        (leg("toy-west-cut")["end_s"] - 2., leg("toy-bypass-west")["start_s"] + 3.,
         "前方是玩具卡车，停刀绕行"),
        (stage["primary_stop_s"], stage["primary_stop_s"] + 5., "首轮结束，按实际未割草迹回到受阻行"),
        (leg("recovery-avoidance-cut")["start_s"], leg("recovery-avoidance-cut")["start_s"] + 5.,
         f"补割避障遗漏 {stage['dynamic_recovered_area_m2']:.2f} 平方米"),
        (stage["trim_start_s"], stage["trim_start_s"] + 6., "开始最后一圈，沿石板内侧修边"),
        (stage["trim_done_s"] - 4., trace.trajectory.time_s[-1],
         "沿四侧闭环，停车并停刀"),
    )
    _write_captions(path,intervals)


def _write_captions(path,intervals):
    subtitles = [f"{n}\n{_stamp(start)} --> {_stamp(end)}\n{caption}"
                 for n,(start,end,caption) in enumerate(intervals,1)]
    path.write_text("\n\n".join(subtitles)+"\n", encoding="utf-8")


def _stopping_times(trace, brake, spec):
    trajectory, story = trace.trajectory, trace.story
    after = trajectory.time_s >= brake
    first_drive_stop = after & (abs(trajectory.v_mps) < 1e-6) & (abs(trajectory.omega_radps) < 1e-6)
    first_rotor_stop = after & (story.rotor_fraction <= spec.rotor_stop_fraction) & ~story.blade_command
    return {"brake_command_s":brake,
            "drive_settled_s":float(trajectory.time_s[np.flatnonzero(first_drive_stop)[0]]),
            "rotor_settled_s":float(trajectory.time_s[np.flatnonzero(first_rotor_stop)[0]])}


def _irregular_captions(path,trace,stage,actions,motions):
    captions = [(0., stage["detected_yield_s"], "先割内部，斜边外圈留到最后")]
    recovery = [leg for leg in motions if leg["label"].startswith("recovery-") and leg["kind"] == "line"]
    for actor,label in (("dog","小狗"),("hedgehog","小刺猬")):
        observed = stage["recovery_by_actor"][actor]
        brake = observed["brake_s"]
        resume = next(row["time_s"] for row in actions if row["mode"]=="RESUME" and row["time_s"] > brake)
        captions.extend(((brake,resume,f"{label}进入，制动关刀，等待保护区清空"),
                         (resume,resume+4.,"确认净空后停刀通过，这一段留待补割")))
        matched = next((leg for leg in recovery if actor in leg["label"] and leg["label"].endswith("-cut")),None)
        if matched is not None:
            start = matched["start_s"]
            captions.append((start,min(start+5.,matched["end_s"]),
                             f"补回{label}避让后留下的 {observed['recovered_area_m2']:.2f} 平方米"))
    captions.extend(((stage["primary_stop_s"],stage["primary_stop_s"]+4.,"首轮完成，返回两段未割草迹"),
                     (stage["trim_start_s"],stage["trim_start_s"]+6.,"开始最后一圈，沿八条边闭环修整"),
                     (stage["trim_done_s"]-3.,trace.trajectory.time_s[-1],"闭环完成，停车停刀")))
    _write_captions(path,sorted(captions))


def measure(run, output, case_id=CASE_ID):
    spec, trace, verdict = load_episode(run, case_id)
    if not verdict["passed"]:
        raise ValueError("measurement requires a passing sealed episode")
    episode_dir = run/"episodes"/case_id
    stage = read_json(episode_dir/"continuous-course.json")
    regions = resolve_regions(spec)
    output.mkdir(parents=True, exist_ok=True)
    stats = []
    for resolution in (.01, .005, .002):
        grid = build_target_grid(regions, resolution)
        masks = _sweeps(spec, trace.trajectory, grid, regions, stage)
        if resolution == .01:
            geometry = output/"coverage-stages.zh-CN.png"
            font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
            font = font_manager.FontProperties(fname=font_path) if font_path.is_file() else None
            _plot(geometry, regions, grid, trace, stage, masks, font)
        primary, patch, final, reserved = masks
        stats.append({"grid_m":resolution, "nominal_target_m2":_area(grid.target_mask,grid),
                      "interior_cut_before_rework_m2":_area(primary,grid),
                      "patch_area_m2":_area(patch & ~primary,grid),
                      "reserved_band_cut_before_trim_m2":_area(reserved & patch,grid),
                      "final_trim_added_area_m2":_area(final & ~patch,grid),
                      "final_cut_area_m2":_area(final,grid),
                      "residual_area_m2":_area(grid.target_mask & ~final,grid)})

    logged = read_json(episode_dir/"observation-action-log.json")["actions"]
    actions = [row for i,row in enumerate(logged) if i == 0 or row["mode"] != logged[i-1]["mode"]]
    motions = read_json(episode_dir/"hero-stage.json")["segments"]
    subtitle_path = output/f"{case_id}.srt"
    if "hedgehog" in stage.get("recovery_by_actor",{}):
        _irregular_captions(subtitle_path,trace,stage,actions,motions)
    else:
        _captions(subtitle_path,trace,motions,actions,stage)
    recovery = [row for row in motions if row["label"].startswith("recovery-") and row["label"].endswith("-cut")]
    report = {"state_id":trace.state_id,"episode_manifest_sha256":hash_file(episode_dir/"manifest.json"),
              "geometry_sha256":hash_file(geometry),"duration_s":float(trace.trajectory.time_s[-1]),
              "continuous_course":stage,"coverage":verdict["metrics"],"net_clearance":verdict["clearance"],
              "stability":stats,"actor_events":read_json(episode_dir/"actor-events.json"),
              "stopping_times":_stopping_times(trace,stage["detected_yield_s"],spec),
              "stop_times_by_actor":{actor:_stopping_times(trace,row["brake_s"],spec)
                                     for actor,row in stage.get("recovery_by_actor",{}).items()},
              "safety_timeline":[row for row in actions if row["mode"] in
                                 {"BRAKE","WAIT","CLEAR_CONFIRM","RESUME","DEFERRED"}],
              "recovery_cut":recovery[0],"recovery_cuts":recovery}
    write_json(output/"measurement.json",report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case-id",default=CASE_ID)
    args = parser.parse_args()
    measure(args.run, args.output,args.case_id)


if __name__ == "__main__":
    main()
