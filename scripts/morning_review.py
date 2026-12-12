"""Build an offline, frame-indexed lawn inspector and a one-minute cut of the full film."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from morning_yard_map import decisions, font
from mower_pov.cases.coverage_v2 import build_target_grid
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.terrain import xy_to_grid
from produce_morning import CASE
from package_continuous import _picture_timing
from render_product_raw import FPS, _chapter_cues, _stream_hashes, _movie_probe

NEVER, OUTSIDE = 65534, 65535


def cut_frames(seconds, mask, fps, n):
    """Use the same <= convention as the HUD. Two sentinel values are reserved."""
    if n > NEVER:
        raise ValueError("duration too long for this 16-bit review grid")
    frames = np.searchsorted(np.arange(n)/fps, seconds, side="left")
    return np.where(mask, np.where(frames < n, frames, NEVER), OUTSIDE).astype("<u2")


def check_film(folder, film, state_id, n):
    if (film["state_id"], film["source_frames"], film["fps"]) != (state_id, n, FPS):
        raise ValueError("movie and review state differ")
    path = folder / film["media"]["file"]
    if hash_file(path) != film["media"]["sha256"]:
        raise ValueError("video checksum mismatch")
    return path


def excerpts(chapters, n, closest_s):
    """Every segment is at native speed. The final wide remains uncaptioned."""
    def event(word):
        return next(row["frame"] for row in chapters if word in row["title"])

    shots = [
        ("晨光里的后院", 0, 4.5),
        ("小狗横穿，停稳让行", event("小狗") - 60, 8.5),
        ("刺猬停留，暂缓这一行", event("刺猬") - 36, 9.),
        ("绕开新发现的玩具车", round(closest_s*FPS) - 82, 5.5),
        ("回到先前空下的草带", event("回访") + 56, 5.5),
        ("接入花坛修边路线", event("花坛") - 100, 4.5),
        ("沿庭院边界收口", event("贴外缘") + 312, 6.5),
        ("回桩充电", n - 16*FPS, 16.),
    ]
    cuts = [(name, a, a + round(d*FPS)) for name,a,d in shots]
    if (any(not 0 <= a < b <= n for _,a,b in cuts)
            or any(left[2] > right[1] for left,right in zip(cuts, cuts[1:]))):
        raise ValueError("selected event windows overlap or fall outside the mission")
    return cuts


def _label(target, i, name, first):
    # Small chapter strips leave the upper-right telemetry and ground contact visible.
    canvas = Image.new("RGBA", (572, 116))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((0, 0, 570, 114), radius=18, fill="#0D2723EC")
    d.rounded_rectangle((20, 21, 25, 92), radius=2, fill="#D1F99C")
    minutes, sec = divmod(first//FPS, 60)
    d.text((46, 29), f"任务选段   {i+1:02} / 08       原片   {minutes:02}:{sec:02}", font=font(21),
           fill="#BCE9A0", anchor="lm")
    d.text((44, 76), name, font=font(34, "Bold"), fill="#FFFDF1", anchor="lm")
    canvas.save(target)


def short_film(source, cuts, state_id):
    target = source.parent / "U10-晨光里的后院-60秒选段.mp4"
    with TemporaryDirectory(dir=target.parent) as folder:
        movie = Path(folder) / "edit.mp4"
        args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror"]
        filters, streams, rows = [], [], []
        start = 0
        for i, (title, a, b) in enumerate(cuts):
            frames = b - a
            label = Path(folder) / f"{i}.png"
            _label(label, i, title, a)
            args += ["-threads", "2", "-ss", f"{a/FPS:.9f}", "-t", f"{(frames+1)/FPS:.9f}",
                     "-i", str(source), "-i", str(label)]
            filters += [
                f"[{2*i}:v]trim=end_frame={frames},settb=1/30,setpts=N[clip{i}]",
                f"[clip{i}][{2*i+1}:v]overlay=42:42:enable='lt(t,3.2)',setsar=1[v{i}]",
                f"[{2*i}:a]atrim=end_sample={frames*1600},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d=0.065,afade=t=out:st={frames/FPS-.09:.6f}:d=0.09[a{i}]",
            ]
            streams.append(f"[v{i}][a{i}]")
            rows.append(dict(title=title, source_range=[a, b], edit_frame=start))
            start += frames
        filters.append("".join(streams) + f"concat=n={len(cuts)}:v=1:a=1[assembled][sound]")
        filters.append("[assembled]settb=1/30,setpts=N[out]")
        args += ["-filter_complex_threads", "4", "-filter_complex", ";".join(filters),
                 "-map", "[out]", "-map", "[sound]", "-map_chapters", "-1", "-fps_mode", "cfr", "-r", "30",
                 "-c:v", "libx264", "-threads:v", "8", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                 "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                 "-c:a", "aac", "-b:a", "224k", "-movie_timescale", "48000", "-video_track_timescale",
                 "48000", "-movflags", "+faststart", str(movie)]
        subprocess.run(args, check=True)
        _, samples = _movie_probe(movie, start, (1920, 1080),
                                  {"first_sample": 0, "stop_sample": start*1600})
        timing = _picture_timing(movie, start)
        decoded = _stream_hashes(movie)
        movie.replace(target)
    write_json(target.with_suffix(".json"), {"state_id":state_id,"film":source.name,
               "source_sha256":hash_file(source),"shots":rows, "timing":timing,
               "fps":FPS, "audio_samples":samples, "playback_speed":1, "sha256":hash_file(target), "decode":decoded})


def review_data(run):
    spec, trace, verdict = load_episode(run, CASE)
    if not verdict["passed"]:
        raise ValueError("review needs a passing mission")
    episode = run / "episodes" / CASE
    stage = read_json(episode / "continuous-course.json")
    path = trace.trajectory
    n = trace.config.frame_count
    regions = resolve_regions(spec)
    grid = build_target_grid(regions, .01)
    xy = np.stack(np.meshgrid(grid.x_m, grid.y_m), axis=-1)
    r, c = xy_to_grid(trace.terrain, xy.reshape(-1,2)).T
    seconds = trace.cut_state.t_first_cut_s[r,c].reshape(grid.target_mask.shape)
    raster = cut_frames(seconds, grid.target_mask, FPS, n)
    if abs(np.count_nonzero(raster < NEVER)*.0001 - verdict["metrics"]["target_cut_area_m2"]) > 1e-7:
        raise ValueError("replay disagrees with independent sweep")
    t = np.arange(n)/FPS
    idx = np.searchsorted(path.time_s, t, side="right")-1
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path.position_m[:,:2], axis=0), axis=1))]
    actions = read_json(episode / "observation-action-log.json")["actions"]
    cues = decisions(stage, actions, t)
    labels = {i:cue.label for i,cue in enumerate(cues) if not i or cue.label != cues[i-1].label}
    samples = np.column_stack(((path.position_m[idx, 0] - grid.x_m[0])*100,
                               (path.position_m[idx, 1] - grid.y_m[0])*100,
                               path.unwrapped_yaw[idx], distance[idx], path.v_mps[idx],
                               trace.story.rotor_fraction[idx], path.blade_enabled[idx])).round(4)
    chapters = [dict(frame=f, title=title) for f,title in _chapter_cues(episode, stage, n)]
    vision = stage["perception"]
    objects = {}
    for key in ("map_updates", "animal_map_updates"):
        for obj in vision[key]:
            objects.setdefault(obj.get("kind", "toy"), []).append([
                int(np.ceil(obj["time_s"]*FPS)), round((obj["x_m"]-grid.x_m[0])*100,1),
                round((obj["y_m"]-grid.y_m[0])*100,1)])
    return {"id":trace.state_id,"n":n, "fps":FPS, "labels":labels, "path":samples.tolist(),
            "events":chapters, "objects":objects, "h":len(grid.y_m),"w":len(grid.x_m),
            "first":base64.b64encode(raster.tobytes()).decode("ascii"),
            "closest":vision["closest_pass_s"], "target":int(grid.target_mask.sum()),
            "planter":[[(x-grid.x_m[0])*100, (y-grid.y_m[0])*100]
                       for r in regions.regions if r.id=="brick-raised-planter-island"
                       for x,y in r.polygon_xy_m]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("inspector", "trailer", "both"), default="both")
    a = parser.parse_args()
    data = review_data(a.output / "numeric")
    film = read_json(a.output / "film-manifest.json")
    source = check_film(a.output / "film", film, data["id"], data["n"])
    if a.stage != "trailer":
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
                        "-frames:v", "1", "-q:v", "2", str(a.output / "cover.jpg")], check=True)
        data["film"] = "film/" + source.name
        write_inspector(a.output, data)
    if a.stage != "inspector":
        short_film(source, excerpts(data["events"], data["n"], data["closest"]), data["id"])


def write_inspector(output, data):
    template = Path(__file__).with_name("morning_inspector.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False).replace("<", r"\u003c")
    (output / "U10-庭院回放.html").write_text(template.replace("__MISSION__",payload),encoding="utf8")


if __name__ == "__main__":
    main()
