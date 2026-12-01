"""Create captioned, debug and chapter editions from one validated film timeline."""

import argparse
from dataclasses import asdict
from pathlib import Path
import json
import subprocess

import numpy as np

from mower_pov.cases.edit_manifest import CHAPTER_FRAMES, FPS, ClipSpec, EpisodeMedia, validate_edit
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from assemble_challenge import _TITLES, source_run


def _clock(frame):
    centiseconds = round(frame * 100 / FPS)
    hours, tail = divmod(centiseconds, 360_000)
    minutes, tail = divmod(tail, 6_000)
    seconds, sub = divmod(tail, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{sub:02d}"


def _dialogue(first, stop, style, text):
    return f"Dialogue: 0,{_clock(first)},{_clock(stop)},{style},,0,0,0,,{text}"


_MODE_ZH = {
    "BRAKE": "制动 · 已发出关刀指令",
    "WAIT": "等待 · 尚未确认安全通行",
    "CLEAR_CONFIRM": "持续清空确认",
    "RESUME": "恢复未完成作业",
}


def _ass(clips, traces, output, size, *, debug=False):
    w, h = size
    content = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Chapter,Noto Sans CJK SC,{round(h*.036)},&H00EDF5ED,&H00EDF5ED,&H40233027,&H80312E21,"
        f"-1,0,0,0,100,100,1,0,1,3,1,7,{round(w*.042)},48,{round(h*.063)},1",
        f"Style: Jump,Noto Sans CJK SC,{round(h*.025)},&H00F1F7E8,&H00F1F7E8,&H70342215,&H80312E21,"
        f"0,0,0,0,100,100,1,0,1,3,1,7,{round(w*.044)},48,{round(h*.115)},1",
        f"Style: State,Noto Sans CJK SC,{round(h*.025)},&H00EFDEAB,&H00EFDEAB,&H70262313,&H80312E21,"
        f"-1,0,0,0,100,100,0,0,1,3,1,9,48,{round(w*.038)},{round(h*.065)},1",
        f"Style: Debug,DejaVu Sans Mono,{round(h*.019)},&H00D5F3FF,&H00D5F3FF,&H5026180F,&H8026180F,"
        f"0,0,0,0,100,100,0,0,1,3,1,2,40,40,{round(h*.10)},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    previous = None
    for clip in clips:
        first, stop = clip.timeline_first, clip.timeline_stop
        starts_chapter = previous != clip.section
        if starts_chapter and clip.section != "verification":
            content.append(_dialogue(first, min(stop, first+80), "Chapter", _TITLES[clip.section][1]))
        previous = clip.section
        if clip.section == "intro":
            content.append(_dialogue(first, stop, "Jump", "模拟场景 · 固定机载相机"))
        if starts_chapter and clip.section in {"H06", "H07", "H08"} and not clip.label:
            content.append(_dialogue(first, min(stop, first+100), "Jump", "仿真控制 · 当前几何观测"))
        if clip.label:
            label = (f"独立变体 · 通道净宽 {clip.label.split()[-2]} 米" if clip.label.startswith("Separate variant")
                     else f"任务摘录 · {clip.label}")
            content.append(_dialogue(first, min(stop, first+90), "Jump", label))
        if clip.view != "onboard":
            continue
        trace = traces[clip.case_id]
        if clip.section in {"H06", "H07", "H08"}:
            indices = np.minimum(np.arange(clip.source_first, clip.source_stop)*8, len(trace.story.mode)-1)
            modes = trace.story.mode[indices]
            boundaries = np.r_[0, np.flatnonzero(modes[:-1] != modes[1:]) + 1, len(modes)]
            for i, j in zip(boundaries[:-1], boundaries[1:], strict=True):
                label = _MODE_ZH.get(modes[i])
                if label:
                    content.append(_dialogue(first+int(i), first+int(j), "State", label))
        if debug:
            for offset in range(0, stop-first, 15):
                frame = clip.source_first + offset
                index = min(8*frame, len(trace.story.mode)-1)
                rotor = trace.story.rotor_fraction[index]
                v = trace.trajectory.v_mps[index]
                mode = trace.story.mode[index]
                content.append(_dialogue(first+offset, min(stop, first+offset+15), "Debug",
                                         f"T+{frame/FPS:.2f}s  {mode}  {v:+.2f} m/s  rotor {rotor:.0%}"))
    output.write_text("\n".join(content) + "\n", encoding="utf-8")


def _run(*arguments):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", *map(str, arguments)], check=True)


def _probe(video, frames, dimensions):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(video),
    ], text=True)
    picture, sound = json.loads(output)["streams"]
    if (picture["codec_type"] != "video" or sound["codec_type"] != "audio"
            or abs(float(picture["start_time"])) > 1e-6 or abs(float(sound["start_time"])) > 1e-6
            or int(picture["nb_read_frames"]) != frames or picture["avg_frame_rate"] != "30/1"
            or (picture["width"], picture["height"]) != dimensions
            or int(sound["sample_rate"]) != 48000 or sound["channels"] != 2
            or abs(float(sound["duration"]) - frames/FPS) > 1/FPS):
        raise ValueError(f"{video} differs from its registered frame or audio window")
    decoded = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video), "-map", "0:v:0",
        "-map", "0:a:0", "-c:v", "rawvideo", "-threads:v", "1", "-c:a", "pcm_s16le",
        "-f", "streamhash", "-hash", "SHA256", "-",
    ], text=True).splitlines()
    if len(decoded) != 2:
        raise ValueError(f"{video} did not decode both requested streams")
    return {"file":video.name, "sha256":hash_file(video), "frames":frames, "seconds":frames/FPS,
            "width":dimensions[0], "height":dimensions[1], "decoded_streams":decoded}


def finalize(run, edit, folder, combined_run=None):
    data = json.loads(edit.read_text())
    checks = json.loads((folder/"film-manifest.json").read_text())
    clean = folder/"corner-case-challenge-v1.mp4"
    if checks["film_sha256"] != hash_file(clean) or checks["edit_sha256"] != hash_file(edit):
        raise ValueError("unmatched clean master or edit")
    records, traces = {}, {}
    for key, episode in data["episodes"].items():
        stage = source_run(run, key, combined_run)
        if hash_file(stage/"episodes"/key/"manifest.json") != episode["manifest_sha256"]:
            raise ValueError("episode manifest differs from the edit")
        _, trace, verdict = load_episode(stage, key)
        records[key] = EpisodeMedia(key, trace.state_id, trace.config.frame_count, verdict["outcome"])
        traces[key] = trace
    clips = tuple(ClipSpec(**value) for value in data["clips"])
    result = validate_edit(clips, records)
    dimensions = checks["width"], checks["height"]
    videos = {}
    for basename, debug in (("corner-case-challenge-captioned", False), ("corner-case-challenge-debug", True)):
        ass = folder/f"{basename}.ass"
        version = folder/f"{basename}.mp4"
        _ass(clips, traces, ass, dimensions, debug=debug)
        # Pass the internal file path to libass after rejecting filter syntax separators.
        if any(char in str(ass) for char in "':,;[]\\"):
            raise ValueError("caption output must use a plain filesystem path")
        _run("-i", clean, "-vf", f"ass='{ass}'", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
             "-threads", "12", "-c:a", "copy", "-movflags", "+faststart", version)
        videos[basename] = _probe(version, result.frame_count, dimensions)
    chapters = folder/"chapters"
    chapters.mkdir(exist_ok=True)
    selected = folder/"corner-case-challenge-captioned.mp4"
    chapter_reports = {}
    offset = 0
    for section, frames in CHAPTER_FRAMES.items():
        if section.startswith("H"):
            video = chapters/f"{section}.mp4"
            _run("-ss", f"{offset/FPS:.6f}", "-i", selected, "-t", f"{frames/FPS:.6f}",
                 "-vf", "scale=960:540:flags=lanczos", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                 "-threads", "8", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", video)
            chapter_reports[section] = _probe(video, frames, (960,540))
        offset += frames
    write_json(folder/"viewing-editions.json", {
        "edit_sha256": hash_file(edit), "clean_master_sha256": hash_file(clean),
        "editions":videos, "chapters":chapter_reports,
        "status":{"automatic_media_check":"PASS", "human_continuous_view":"pending","human_audition":"pending"},
    })
    return videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("edit", type=Path)
    parser.add_argument("film", type=Path)
    parser.add_argument("--combined-run", type=Path)
    args = parser.parse_args()
    print(json.dumps(finalize(args.run,args.edit,args.film,args.combined_run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
