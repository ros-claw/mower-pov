"""Plan and assemble the challenge film from checked absolute-time episodes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mower_pov.cases.edit_manifest import FPS, ClipSpec, EpisodeMedia, edit_jump_label, validate_edit
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from render_challenge import _build_media, verified_frames


_TITLES = {
    "intro": ("MOWER POV · CORNER CASE CHALLENGE", "割草机器人困难场景挑战"),
    "H01": ("01  Flush paving edge", "01  沿齐平铺装边割草"),
    "H02": ("02  Second pass at a 90° corner", "02  第二方向补割直角"),
    "H03": ("03  Clear the raised bed", "03  花坛外角与整车净距"),
    "H04": ("04  Thin hose · bypass and rejoin", "04  绕开软管并回到作业线"),
    "H05": ("05  Narrow gap · pass or stop", "05  窄通道通行与拒绝"),
    "H06": ("06  Dog crossing · brake, wait, resume", "06  小狗横穿 · 制动、等待、恢复"),
    "H07": ("07  Hedgehog ahead · hold", "07  刺猬停留 · 保持等待"),
    "H08": ("08  Multi-obstacle coverage run", "08  多障碍覆盖挑战"),
    "verification": ("Verification view · same H08 state", "俯视复核 · 同一 H08 结束状态"),
}


def source_run(root, case_id, combined_run):
    return combined_run if combined_run is not None and case_id == "H08-coverage-recovery" else root


def _episodes(root, combined_run=None):
    request = json.loads((root / "request.json").read_text())
    records = {}
    for item in request["cases"]:
        case_id = item["id"]
        spec, trace, verdict = load_episode(source_run(root, case_id, combined_run), case_id)
        if trace.trajectory is None:
            raise ValueError(f"{case_id} lacks a recorded trajectory")
        media = EpisodeMedia(case_id, trace.state_id, trace.config.frame_count, verdict["outcome"])
        records[case_id] = (media, spec, trace, verdict)
    return records


def _recorded_time(root, case, name):
    stage = json.loads((root/"episodes"/case/"hero-stage.json").read_text())
    item = next(item for item in stage["segments"] if item["label"] == name)
    return int(round(item["start_s"] * FPS))


def make_edit(root, output, combined_run=None):
    records = _episodes(root, combined_run)
    primary = {case_id[:3]: case_id for case_id in records if case_id != "H05-gap-rejection"}
    timeline = []
    cursor = 0

    def add(section, case_id, first, length, *, view="onboard", label=""):
        nonlocal cursor
        record = records[case_id][0]
        first = max(0, min(int(first), record.frame_count - (length if view == "onboard" else 1)))
        if not label and timeline and view == timeline[-1].view == "onboard" and (
                    timeline[-1].case_id == case_id and timeline[-1].source_stop != first):
            label = edit_jump_label(timeline[-1].source_stop, first)
        stop = first + (length if view == "onboard" else 1)
        timeline.append(ClipSpec(section, case_id, record.state_id, first, stop, cursor, cursor+length, view, label))
        cursor += length

    h01 = primary["H01"]
    add("intro", h01, 0, 120)
    add("H01", h01, 120, 300)
    add("H01", h01, records[h01][0].frame_count - 120, 120)
    h02 = primary["H02"]
    add("H02", h02, 25, 90)
    add("H02", h02, records[h02][0].frame_count - 390, 390)
    h03 = primary["H03"]
    add("H03", h03, _recorded_time(root, h03, "outside-arc") - 150, 360)
    h04 = primary["H04"]
    add("H04", h04, 24, 180)
    add("H04", h04, _recorded_time(root, h04, "hose-resume") - 132, 180)
    h05 = primary["H05"]
    add("H05", h05, _recorded_time(root, h05, "gap-traverse") + 102, 240)
    h05_reject = "H05-gap-rejection"
    reject_stage = json.loads((root/"episodes"/h05_reject/"hero-stage.json").read_text())
    gap = reject_stage["gap_certificate"]["opening_m"]
    add("H05", h05_reject, records[h05_reject][0].frame_count - 120, 120,
        label=f"Separate variant · gap {gap:.2f} m")
    h06, h07, h08 = primary["H06"], primary["H07"], primary["H08"]
    add("H06", h06, 13, 480)
    add("H07", h07, 37, 360)
    h08_record, _, h08_trace, _ = records[h08]
    mode = h08_trace.story.mode
    changes = np.flatnonzero(mode != np.concatenate(([""], mode[:-1])))
    entries = np.flatnonzero(mode == "MOW")
    brakes = changes[mode[changes] == "BRAKE"]
    ready = changes[mode[changes] == "RESUME"]
    first = int(entries[0] / 8) if len(entries) else 0
    last = h08_record.frame_count - 180
    second = int(ready[0]/8) + 35 if len(ready) else first + 360
    third = int(brakes[1]/8) - 32 if len(brakes) > 1 else max(second+180, last//2)
    for start in (first, max(first+180, second), max(second+180, third), last):
        add("H08", h08, start, 180)
    add("verification", h08, h08_record.frame_count - 1, 180, view="verification")
    check = validate_edit(timeline, {key: values[0] for key, values in records.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "version": 1, "fps": check.fps, "frame_count": check.frame_count,
        "request_sha256": hash_file(root/"request.json"),
        "combined_request_sha256": (None if combined_run is None else hash_file(combined_run/"request.json")),
        "episodes": {key: {**asdict(row[0]), "manifest_sha256": hash_file(
            source_run(root, key, combined_run)/"episodes"/key/"manifest.json")}
                     for key, row in records.items()},
        "clips": [asdict(clip) for clip in check.clips],
    })


def _timestamp(frame):
    ms = round(frame * 1_000 / FPS)
    h, left = divmod(ms, 3_600_000)
    m, left = divmod(left, 60_000)
    s, ms = divmod(left, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _captions(clips, records, output, *, debug=False, language=0):
    rows = []
    for clip in clips:
        _, spec, _, verdict = records[clip.case_id]
        title = _TITLES[clip.section][language]
        extra = clip.label
        if clip.section == "intro":
            extra = "Simulation · code + Cycles" if language == 0 else "仿真 · 代码与 Cycles 渲染"
        if clip.section in {"H06", "H07"}:
            extra = ("Current geometry input" if language == 0 else "控制输入为当前几何观测")
        if clip.section == "H05" and verdict["outcome"] == "SAFE_REJECTION" and language:
            extra = f"独立变体 · 通道净宽 {clip.label.split()[-2]} 米"
        if debug and verdict["metrics"] is not None:
            metrics = verdict["metrics"]
            extra += f" / {spec.id} · ROI {metrics['target_fraction_cut']:.1%} · {verdict['outcome']}"
        rows.append((clip.timeline_first, clip.timeline_stop, "\n".join(line for line in (title, extra) if line)))
    output.write_text("\n\n".join(
        f"{index}\n{_timestamp(first)} --> {_timestamp(stop)}\n{text}"
        for index, (first, stop, text) in enumerate(rows, 1)
    ) + "\n", encoding="utf-8")


def _verification(geometry, metrics, dimensions, output):
    w, h = dimensions
    image = Image.new("RGB", dimensions, "#101912")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", round(w*.031))
    body_font = ImageFont.truetype("DejaVuSans.ttf", round(w*.016))
    draw.text((w*.055, h*.06), "Same episode · final turf state", fill="#f2f6e9", font=title_font)
    with Image.open(geometry) as figure:
        diagram = figure.convert("RGB")
    diagram.thumbnail((round(w*.89), round(h*.69)), Image.Resampling.LANCZOS)
    image.paste(diagram, ((w-diagram.width)//2, round(h*.19)))
    draw.text((w*.055, h*.90),
              f"Locked target {metrics['target_fraction_cut']:.1%}   •   "
              f"Revisited {metrics['repeat_area_m2']:.3f} m²   •   ros-claw/mower-pov",
              fill="#dfe8d7", font=body_font)
    image.save(output)


def _ready_window(directory, clip):
    info = json.loads((directory/"window.json").read_text())
    if (info["case_id"] != clip.case_id or info["state_id"] != clip.state_id or
            (info["absolute_first_frame"], info["absolute_stop_frame_exclusive"]) !=
            (clip.source_first, clip.source_stop)):
        raise ValueError(f"rendered window does not match the edit in {directory}")
    for item in (info["render_request"], info["frame_ledger"], info["timeline_wav"]):
        if hash_file(directory/item["file"]) != item["sha256"]:
            raise ValueError(f"rendered evidence changed in {directory}")
    return info


def assemble(root, edit, rend, measurement, output, combined_run=None):
    data = json.loads(edit.read_text())
    if data["request_sha256"] != hash_file(root/"request.json"):
        raise ValueError("edit request no longer matches sealed episode run")
    expected_combined = None if combined_run is None else hash_file(combined_run/"request.json")
    if data.get("combined_request_sha256") != expected_combined:
        raise ValueError("edit does not match the selected H08 source run")
    records = _episodes(root, combined_run)
    for key, values in records.items():
        expected = data["episodes"][key]
        if (asdict(values[0]) != {k: expected[k] for k in asdict(values[0])} or
                expected["manifest_sha256"] != hash_file(
                    source_run(root, key, combined_run)/"episodes"/key/"manifest.json")):
            raise ValueError(f"episode identity changed for {key}")
    plan = validate_edit([ClipSpec(**row) for row in data["clips"]], {key: row[0] for key,row in records.items()})
    output.mkdir(parents=True, exist_ok=True)
    picked = []
    dimensions = None
    with TemporaryDirectory(prefix=".challenge-assembly-", dir=output) as folder:
        storage = Path(folder)
        wav = storage / "single-timeline.wav"
        with wave.open(str(wav), "wb") as audio:
            audio.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
            for index, clip in enumerate(plan.clips):
                frame_count = clip.timeline_stop-clip.timeline_first
                if clip.view == "verification":
                    geometry = measurement/clip.case_id/"geometry.png"
                    phases_path = geometry.parent/"phases.json"
                    figure_state = json.loads(phases_path.read_text())
                    metrics = records[clip.case_id][3]["metrics"]
                    if (figure_state["state_id"] != clip.state_id or
                            figure_state["geometry_sha256"] != hash_file(geometry) or
                            any(figure_state[field] != metrics[field] for field in ("target_id", "reference_id"))):
                        raise ValueError("coverage figure does not match the final H08 state")
                    source = output/"verification.png"
                    _verification(geometry, metrics, dimensions, source)
                    frames = [source] * frame_count
                    pcm = b"\x00" * (frame_count * 1600 * 4)
                else:
                    item = rend/f"{index:02d}"
                    info = _ready_window(item, clip)
                    size = info["video"]["width"], info["video"]["height"]
                    if dimensions is not None and size != dimensions:
                        raise ValueError("mixed render resolutions in film")
                    dimensions = size
                    frames = verified_frames(item/"frames", range(clip.source_first, clip.source_stop))
                    with wave.open(str(item/info["timeline_wav"]["file"]), "rb") as source:
                        source.setpos(clip.source_first * 1600)
                        pcm = source.readframes(frame_count*1600)
                    picked.append({"clip":index, "window_sha256":hash_file(item/"window.json"),
                                   "state_id":info["state_id"], "request_id":info["render_request_id"]})
                if len(frames) != frame_count or len(pcm) != frame_count * 1600 * 4:
                    raise ValueError("source picture or audio is short")
                for offset, frame in enumerate(frames):
                    (storage/f"frame-{clip.timeline_first+offset:06d}.png").symlink_to(frame.resolve())
                audio.writeframesraw(pcm)

        main = output/"corner-case-challenge-v1.mp4"
        media = _build_media(output, storage, tuple(range(plan.frame_count)), plan.fps, dimensions, wav, main)
    for i, language in enumerate(("en", "zh-CN")):
        _captions(plan.clips, records, output/f"challenge.{language}.srt", language=i)
    _captions(plan.clips, records, output/"challenge.debug.en.srt", debug=True)
    write_json(output/"film-manifest.json", {"film_sha256": hash_file(main), "frame_count": plan.frame_count,
               "fps": plan.fps, "width": dimensions[0], "height": dimensions[1], "media": media,
               "edit_sha256":hash_file(edit), "onboard_windows":picked,
               "verification_source_figure_sha256": figure_state["geometry_sha256"],
               "verification_source_phase_sha256": hash_file(phases_path),
               "verification_image_sha256": hash_file(output/"verification.png")})
    return main


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("plan", "assemble"))
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--edit", type=Path, required=True)
    cli.add_argument("--windows", type=Path)
    cli.add_argument("--measurement", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--combined-run", type=Path, help="Optional independently sealed H08 run")
    args = cli.parse_args()
    if args.mode == "plan":
        make_edit(args.run, args.edit, args.combined_run)
        print(args.edit)
    elif args.windows and args.measurement and args.output:
        print(assemble(args.run, args.edit, args.windows, args.measurement, args.output, args.combined_run))
    else:
        cli.error("assemble needs --windows, --measurement and --output")


if __name__ == "__main__":
    main()
