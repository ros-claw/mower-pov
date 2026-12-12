"""Render a sealed product mission at its original 30 fps cadence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave

from mower_pov.audio import synthesize_audio
from mower_pov.cache import compute_run_id, load_bundle
from mower_pov.cases.evidence import atomic_write, hash_file, load_episode, write_json
from mower_pov.cases.render_failure import _bundle
from mower_pov.cases.schema import read_json
from mower_pov.rendering.blender_scene import PRESETS
from mower_pov.rendering.driver import RenderRequest, _stats, render_frames
from package_continuous import _picture_timing
from render_challenge import verified_frames
from render_product import CASE_ID, FPS, SAMPLES_PER_FRAME, _timestamp

PRESET = "continuous"
DIMENSIONS = PRESETS[PRESET][:2]
FILM_NAME = "U04-双圈修边-原速.mp4"
DEFAULT_GPUS = "0,1,2,3,0,1,2,3"
SAMPLE_RATE = FPS * SAMPLES_PER_FRAME
COLOR = ("format=gbrp,zscale=matrixin=gbr:transferin=iec61966-2-1:"
         "primariesin=709:rangein=full:matrix=709:transfer=709:primaries=709:"
         "range=limited,format=yuv420p")


@dataclass(frozen=True)
class FilmEdition:
    filename: str
    preset: str = PRESET
    profile: str | None = None
    art: str | None = None
    hud_size: tuple[int, int] = (312, 184)


def film_edition(case_id):
    """Keep presentation settings together without altering the physical mission."""
    if case_id == "U10-morning-yard":
        return FilmEdition("U10-晨光里的后院-完整原速.mp4", "continuous-hd", "u09-presentation-280",
                           "morning-yard", (468, 276))
    product_name = {
        "U05-efficient-mission": "U05-弓字高效割草-原速.mp4",
        "U06-precision-mission": "U06-视觉避障精修-原速.mp4",
        "U07-yard-autonomy": "U07-后院自主割草-原速.mp4",
        "U08-ordered-mowing": "U08-有序覆盖割草-原速.mp4",
        "U09-280-u08-planner": "U09-家庭庭院割草-完整原速.mp4",
    }.get(case_id, FILM_NAME)
    return FilmEdition(product_name)


@dataclass(frozen=True)
class Shard:
    worker: int
    device: int
    frames: tuple[int, ...]

    @property
    def name(self):
        return f"shard-{self.worker:02d}-gpu-{self.device}"


@dataclass(frozen=True)
class Preview:
    tag: str
    first: int
    stop: int


def _previews(stage, frame_count, brakes=None):
    docking = stage["docking"]
    windows = (
        ("first-perimeter", stage["inner_start_s"] + 4),
        ("second-perimeter", stage["trim_start_s"] + 4),
        ("dock-contact", docking["charging_start_s"] - 1.5),
        ("yard-reveal", docking["reveal_start_s"] + 4),
    )
    if stage.get("strategy") == "coverage-first-parallel":
        encounters = tuple((actor+"-yield", time+.9) for actor,time in (brakes or {}).items()
                           if actor in {"dog", "hedgehog"})
        windows = (("first-cut", stage["work_start_s"]+.8), *encounters, *windows)
    elif stage.get("strategy") == "vision-mapped-precision":
        encounters = tuple((actor+"-yield", time+2) for actor,time in (brakes or {}).items()
                           if actor in {"dog", "hedgehog"})
        if stage["inner_done_s"] <= stage["inner_start_s"]:
            windows = windows[1:]
        windows = (("first-cut", stage["work_start_s"]+.8),
                   ("toy-detected", stage["perception"]["first_seen_s"]+.8),
                   ("toy-relocated", stage["perception"]["sensor_examples"][-1]["time_s"]),
                   *encounters, ("known-planter-trim", stage["obstacle_trim_start_s"]+3), *windows)
        if stage["perception"]["later_sensor_examples"]:
            seen = stage["perception"]["later_sensor_examples"][-1]["time_s"]
            windows = (*windows, ("toy-reacquired", seen))
        if stage["recovery_start_s"] is not None:
            windows = (*windows, ("recovered-swath", stage["recovery_start_s"]+4))
    elif stage.get("strategy") in {"observed-yard-coverage","ordered-yard-coverage"}:
        perception = stage["perception"]
        if stage["inner_done_s"] <= stage["inner_start_s"]:
            windows = windows[1:]
        encounters = tuple((actor+"-yield", time+2.) for actor,time in (brakes or {}).items()
                           if actor in {"dog","hedgehog"})
        decision = stage["deferral"]
        windows = (("first-cut", stage["work_start_s"]+1.),
                   ("toy-detected", perception["first_seen_s"]+2.),
                   ("parked-toy-avoidance", perception["closest_pass_s"]),
                   *encounters,
                   *((("animal-reassign", decision["time_s"]+2.),) if decision else ()),
                   ("known-planter-trim", stage["obstacle_trim_start_s"]+4.),
                   ("completed-yard", docking["reveal_end_s"]-1.6), *windows)
        if stage["recovery_start_s"] is not None:
            windows = (*windows, ("recovered-swath", stage["recovery_start_s"]+7.))
    return tuple(Preview(tag, max(0, round((second - 1.5) * FPS)),
                         min(frame_count, round((second + 1.5) * FPS)))
                 for tag, second in windows)


def _shards(frame_count, devices, windows):
    if frame_count < 1 or not devices or any(device < 0 for device in devices):
        raise ValueError("a positive source frame count and valid GPU indices are required")
    priority = {}
    for first, stop in windows:
        if not 0 <= first < stop <= frame_count:
            raise ValueError("review window falls outside the source timeline")
        priority.update(dict.fromkeys(range(first, stop)))
    body = [frame for frame in range(frame_count) if frame not in priority]
    priority = tuple(priority)
    jobs = []
    count = len(devices)
    for worker, device in enumerate(devices):
        start = worker * len(body) // count
        stop = (worker + 1) * len(body) // count
        frames = priority[worker::count] + tuple(body[start:stop])
        if frames:
            jobs.append(Shard(worker, device, frames))
    return tuple(jobs)


def _render_shards(bundle, scratch, blender, shards, preset):
    def render(shard):
        folder = scratch / shard.name
        print(f"{shard.name}: {len(shard.frames)} frames", flush=True)
        result = render_frames(RenderRequest(bundle, shard.frames, preset, folder, blender,
                                             device="OPTIX", gpu_index=shard.device,
                                             deep_focus=True, png_only=True))
        if result.failed_frames or result.produced_frames != shard.frames:
            raise RuntimeError(f"incomplete product render in {folder}. See {result.worker_log}")
        print(f"{shard.name}: verified {len(shard.frames)} frames", flush=True)

    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        tuple(pool.map(render, shards))


def _prepare(args):
    episode = args.run / "episodes" / args.case_id
    spec, trace, verdict = load_episode(args.run, args.case_id)
    if not verdict["passed"] or trace.trajectory is None or trace.config.render.fps != FPS:
        raise ValueError("film requires a passing 30 fps product mission")
    if any(path.resolve().is_relative_to(episode.resolve()) for path in (args.output, args.scratch)):
        raise ValueError("render output must be outside the sealed episode directory")
    stage = read_json(episode / "continuous-course.json")
    camera = {"dock_pose": stage["dock_pose"], "undock_s": stage["undock_s"], **stage["docking"],
              "camera_edition": "cinematic"}
    edition = film_edition(args.case_id)
    if edition.art:
        camera["art_direction"] = edition.art
    if args.presentation_profile is not None:
        from mower_pov.final_closeout.geometry_audit import resolved_profile

        profile = resolved_profile(args.presentation_profile, trace.config.mower,
                                   cut_height_m=trace.config.grass.cut_height_m)
        lock = Path(__file__).resolve().parents[1] / "assets" / "animals" / "dog" / "assets.lock.json"
        camera.update(vehicle_profile_id=profile.id, animal_asset_id="u09-closeout-actors",
                      dog_asset_lock_sha256=hash_file(lock))
    bundle = _bundle(spec, trace, args.output / "state", product=camera)
    return episode, trace, stage, bundle


def _render_stage(args, trace, stage, bundle):
    frame_count = trace.config.frame_count
    brakes = (_actor_brakes(args.run/"episodes"/args.case_id)
              if stage.get("strategy") in {"coverage-first-parallel", "vision-mapped-precision",
                                           "observed-yard-coverage","ordered-yard-coverage"} else None)
    previews = _previews(stage, frame_count, brakes)
    devices = tuple(map(int, args.gpus.split(",")))
    shards = _shards(frame_count, devices, [(row.first, row.stop) for row in previews])
    args.scratch.mkdir(parents=True, exist_ok=True)
    plan_path = args.scratch / "render-plan.json"
    plan = {"state_id": trace.state_id, "bundle_id": bundle.name, "frame_count": frame_count,
            "fps": FPS, "preset": args.preset, "shards": [shard.name for shard in shards],
            "previews": [{"tag": row.tag, "first": row.first, "stop": row.stop} for row in previews]}
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError(f"existing render plan differs from this request: {plan_path}")
    write_json(plan_path, plan)
    _render_shards(bundle, args.scratch, args.blender, shards, args.preset)


def _source_frames(scratch, plan, first, stop):
    if not 0 <= first < stop <= plan["frame_count"]:
        raise ValueError("encode window falls outside the sealed source timeline")
    selected = []
    owners = {}
    fingerprint_settings = None
    expected = {"run_id": plan["bundle_id"], "preset": plan.get("preset", PRESET), "fps": FPS, "device": "OPTIX",
                "deep_focus": True, "format": "PNG", "linear": False}
    for name in plan["shards"]:
        if not name.startswith("shard-") or Path(name).name != name:
            raise ValueError("invalid directory in render plan")
        folder = scratch / name
        request = read_json(folder / "request.json")
        identity = request["identity"]
        settings = {key: value for key, value in identity.items() if key not in ("frames", "gpu_index")}
        if (request["fingerprint"] != compute_run_id(identity)
                or any(settings.get(key) != value for key, value in expected.items())
                or (fingerprint_settings is not None and settings != fingerprint_settings)):
            raise ValueError(f"mismatched render request in {folder}")
        fingerprint_settings = settings
        frames = []
        for frame in identity["frames"]:
            if type(frame) is not int or not 0 <= frame < plan["frame_count"]:
                raise ValueError(f"out-of-range source frame {frame} in {folder}")
            if frame in owners:
                raise ValueError(f"duplicate source frame {frame} in {folder} and {owners[frame]}")
            owners[frame] = folder
            if first <= frame < stop:
                frames.append(frame)
        if frames:
            selected.append((folder, frames))
    if len(owners) != plan["frame_count"]:
        raise ValueError("render requests do not cover the complete source timeline")

    def verify(item):
        folder, frames = item
        return dict(zip(frames, verified_frames(folder, frames), strict=True))

    with ThreadPoolExecutor(max_workers=min(4, len(selected))) as pool:
        return {frame: path for batch in pool.map(verify, selected) for frame, path in batch.items()}


def _audio_window(wav, first, stop):
    start_sample, stop_sample = first * SAMPLES_PER_FRAME, stop * SAMPLES_PER_FRAME
    digest = sha256()
    with wave.open(str(wav), "rb") as sound:
        available = sound.getnframes()
        padding = max(0, stop_sample - available)
        if ((sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) != (SAMPLE_RATE, 2, 2)
                or start_sample >= available or padding > SAMPLES_PER_FRAME // 2):
            raise ValueError("source WAV does not cover the expected 48 kHz stereo audio window")
        sound.setpos(start_sample)
        remaining = min(stop_sample, available) - start_sample
        while remaining:
            count = min(remaining, SAMPLE_RATE)
            pcm = sound.readframes(count)
            if len(pcm) != 4 * count:
                raise ValueError("source WAV has truncated PCM data")
            digest.update(pcm)
            remaining -= count
    digest.update(b"\0" * (padding * 4))
    return {"sample_rate_hz": SAMPLE_RATE, "channels": 2, "first_sample": start_sample,
            "stop_sample": stop_sample, "timeline_wav_samples": available, "tail_padding_samples": padding,
            "source_pcm_window_sha256": digest.hexdigest()}


def _movie_probe(movie, length, dimensions, audio):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-show_chapters", "-of", "json", str(movie),
    ]))
    picture, sound = (next(row for row in probe["streams"] if row["codec_type"] == kind)
                      for kind in ("video", "audio"))
    samples = audio["stop_sample"] - audio["first_sample"]
    if ((picture["width"], picture["height"]) != dimensions or picture["codec_name"] != "h264"
            or picture["pix_fmt"] != "yuv420p" or Fraction(picture["avg_frame_rate"]) != FPS
            or Fraction(picture["duration_ts"]) * Fraction(picture["time_base"]) != Fraction(length, FPS)
            or picture.get("color_range") != "tv" or any(picture.get(key) != "bt709" for key in
               ("color_primaries", "color_transfer", "color_space"))):
        raise ValueError(f"unexpected encoded picture format or duration in {movie}")
    if (sound["codec_name"] != "aac" or int(sound["sample_rate"]) != SAMPLE_RATE or sound["channels"] != 2
            or sound["start_pts"] != 0 or Fraction(sound["time_base"]) != Fraction(1, SAMPLE_RATE)
            or sound["duration_ts"] != samples):
        raise ValueError(f"AAC timing does not cover exactly {samples} source samples in {movie}")
    return probe, sound["duration_ts"]


def _stream_hashes(movie):
    decoded = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "6", "-i", str(movie),
        "-map", "0:v:0", "-map", "0:a:0", "-fps_mode", "passthrough",
        "-threads:v", "1", "-c:v", "rawvideo", "-c:a", "pcm_s16le",
        "-f", "streamhash", "-hash", "SHA256", "-",
    ], text=True)
    rows = decoded.splitlines()
    if len(rows) != 2 or not all(row.startswith(prefix) and len(row) == len(prefix) + 64 for row, prefix in
                                 zip(rows, ("0,v,SHA256=", "1,a,SHA256="))):
        raise ValueError(f"full decode did not return one video hash and one audio hash for {movie}")
    return decoded


def _chapter_files(folder, first, stop, cues):
    subtitles = folder / "chapters.srt"
    metadata = folder / "chapters.ffmetadata"
    captions = []
    chapters = [";FFMETADATA1"]
    for index, (frame, title) in enumerate(cues):
        start = frame - first
        end = (cues[index+1][0] if index+1 < len(cues) else stop) - first
        caption_end = min(end, start + 4 * FPS)
        captions.append(f"{index + 1}\n{_timestamp(start)} --> {_timestamp(caption_end)}\n{title}\n")
        chapters.append(f"[CHAPTER]\nTIMEBASE=1/{FPS}\nSTART={start}\nEND={end}\ntitle={title}")
    subtitles.write_text("\n".join(captions), encoding="utf8")
    metadata.write_text("\n".join(chapters) + "\n", encoding="utf8")
    return subtitles, metadata


def _encode_window(destination, sources, first, stop, wav, *, hud=None, cues=(), dimensions=DIMENSIONS):
    if not 0 <= first < stop or set(sources) != set(range(first, stop)):
        raise ValueError("encode requires exactly one picture per consecutive source frame")
    audio = _audio_window(wav, first, stop)
    length = stop - first
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".u04-encoding-", dir=destination.parent) as tmp:
        folder = Path(tmp)
        for frame in range(first, stop):
            (folder / f"{frame - first:06d}.png").symlink_to(sources[frame].resolve())
        movie = folder / "out.mp4"
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "4", "-framerate", str(FPS),
               "-i", str(folder / "%06d.png")]
        color = ["-vf", COLOR, "-filter_threads", "4", "-map", "0:v:0"]
        if hud is not None:
            cmd += ["-threads", "2", "-i", str(hud)]
            timing = f"settb=expr=1/{FPS},setpts=N,format=rgba"
            margin, hud_scale = 24, ""
            if dimensions == (1920, 1080):
                margin, hud_scale = 36, ",scale=468:276:flags=lanczos"
            overlay = (f"[0:v]{timing}[base];[1:v]trim=start_frame={first}:end_frame={stop},"
                       f"{timing}{hud_scale}[hud];[base][hud]overlay=x=main_w-overlay_w-{margin}:y={margin}:"
                       f"format=rgb:alpha=straight:shortest=1,{COLOR},fps={FPS}[picture]")
            color = ["-filter_complex_threads", "4", "-filter_complex", overlay, "-map", "[picture]"]
        cmd += ["-i", str(wav)]
        audio_index = 1 if hud is None else 2
        chapters = []
        if cues:
            subtitles, metadata = _chapter_files(folder, first, stop, cues)
            cmd += ["-f", "ffmetadata", "-i", str(metadata)]
            chapters = ["-map_chapters", str(audio_index + 1)]
        audio_trim = (f"atrim=start_sample={audio['first_sample']}:end_sample={audio['stop_sample']},"
                      "asetpts=PTS-STARTPTS")
        if audio["tail_padding_samples"]:
            audio_trim += f",apad=whole_len={length * SAMPLES_PER_FRAME}"
        cmd += [*color, "-map", f"{audio_index}:a:0", *chapters, "-fps_mode", "passthrough",
                "-threads:v", "8", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                "-af", audio_trim, "-c:a", "aac", "-b:a", "224k", "-movie_timescale", str(SAMPLE_RATE),
                "-video_track_timescale", str(SAMPLE_RATE), "-movflags", "+faststart", str(movie)]
        subprocess.run(cmd, check=True)
        probe, audio["muxed_samples"] = _movie_probe(movie, length, dimensions, audio)
        with ThreadPoolExecutor(max_workers=2) as pool:
            picture_check = pool.submit(_picture_timing, movie, length)
            hash_check = pool.submit(_stream_hashes, movie)
            picture, decoded = picture_check.result(), hash_check.result()

        movie.replace(destination)
        if cues:
            subtitles.replace(destination.with_suffix(".srt"))
        probe["format"]["filename"] = destination.name
        write_json(destination.with_suffix(".ffprobe.json"), probe)
        destination.with_suffix(".decode.sha256").write_text(decoded, encoding="ascii")

    return {"source_frames": [first, stop], "duration_s": length / FPS, "picture": picture, "audio": audio,
            "file": destination.name, "sha256": hash_file(destination)}


def _hud_artifact(hud, state_id, frame_count, edition=FilmEdition(FILM_NAME)):
    width, height = edition.hud_size
    sidecar = hud.with_suffix(".json")
    record = read_json(sidecar)
    expected = {"state_id": state_id, "frame_count": frame_count, "fps": FPS,
                "first_frame": 0, "last_frame": frame_count - 1, "width": width, "height": height}
    if edition.art:
        expected["style"] = edition.art
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"HUD does not match the sealed timeline (U04 or later): {sidecar}")
    if hash_file(hud) != record["sha256"]:
        raise ValueError(f"HUD checksum differs from its manifest: {hud}")
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_packets",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,time_base:packet=pts",
        "-of", "json", str(hud),
    ]))
    stream, packets = probe["streams"][0], probe["packets"]
    tick = Fraction(stream["time_base"])
    if ((stream["codec_name"], stream["pix_fmt"], stream["width"], stream["height"]) != ("ffv1", "bgra", width, height)
            or Fraction(stream["avg_frame_rate"]) != FPS or len(packets) != frame_count
            or any(abs(row["pts"] * tick - Fraction(i, FPS)) > tick / 2 for i, row in enumerate(packets))):
        raise ValueError(f"HUD stream does not contain one alpha frame per source picture: {hud}")
    return {**record, "file": hud.name, "manifest": sidecar.name, "manifest_sha256": hash_file(sidecar)}


def _timeline(output, bundle):
    from mower_pov import audio, morning_sound
    sources = {Path(m.__file__).name: hash_file(Path(m.__file__)) for m in (audio, morning_sound)}
    wav, descriptor = output / "timeline.wav", output / "timeline.json"
    with (output / ".timeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if descriptor.exists() and wav.exists():
            info = read_json(descriptor)
            if (info["render_bundle_id"] == bundle.name and info.get("sources") == sources
                    and info["sha256"] == hash_file(wav)):
                return wav, info
        print("Synthesizing full-timeline stereo audio", flush=True)
        synthesize_audio(load_bundle(bundle), wav)
        info = {"render_bundle_id": bundle.name, "sources": sources, "file": wav.name, "sha256": hash_file(wav)}
        write_json(descriptor, info)
    return wav, info


def _actor_brakes(episode):
    actions = read_json(episode / "observation-action-log.json")["actions"]
    brake = {}
    for row in actions:
        if row["mode"] == "BRAKE":
            brake.setdefault(row["blocked_by"], row["time_s"])
    return brake


def _chapter_cues(episode, stage, frame_count):
    brake = _actor_brakes(episode)
    docking = stage["docking"]
    strategy = stage.get("strategy")
    precision = strategy in {"vision-mapped-precision", "observed-yard-coverage", "ordered-yard-coverage"}
    perception = stage.get("perception", {})
    opening = "待命"
    if strategy == "ordered-yard-coverage":
        diameter_cm = 200 * stage["blade_radius_m"]
        opening = f"待命 · {diameter_cm:g} cm 仿真刀盘"
    times = (
        (0, opening),
        (stage["undock_s"], "驶离充电桩"),
        (stage["work_start_s"], "开始平行弓字割草"),
        (perception.get("first_seen_s"), "机载视觉发现未标注玩具车"),
        (perception.get("handoff_s"), "更新玩具车估计位置并规划避让"),
        (brake.get("dog"), "小狗横穿，停车等待"),
        (brake.get("hedgehog"), "检测到刺猬，停车等待"),
        ((stage.get("deferral") or {}).get("time_s"), "撤离并暂缓受阻区域"),
        (stage.get("recovery_start_s"), "回访并补割"),
        (stage.get("obstacle_trim_start_s"), "标注花坛修边" if precision else "修整障碍物周边"),
        (stage["inner_start_s"] if stage["inner_done_s"] > stage["inner_start_s"] else None,
         "内缘择段补割" if precision else "第一圈修边"),
        (stage["trim_start_s"], "全程贴外缘收边" if precision else "第二圈修边"),
        (stage["return_start_s"], "停刀返航"),
        (docking["corridor_start_s"], "低速对接"),
        (docking["charging_start_s"], "接通充电"),
        (docking["reveal_start_s"], "庭院全景"),
    )
    chapters = {round(second * FPS): title for second, title in times if second is not None}
    return tuple((frame, chapters[frame]) for frame in sorted(chapters) if 0 <= frame < frame_count)


def _copy_ledgers(output, scratch, plan, sources):
    evidence = output / "render-ledgers"
    evidence.mkdir(parents=True, exist_ok=True)
    digests, rows = {}, {}

    def copy(source, destination):
        with source.open("rb") as stream:
            atomic_write(destination, lambda out: shutil.copyfileobj(stream, out), "wb")
        digests[str(destination.relative_to(output))] = hash_file(destination)

    copy(scratch / "render-plan.json", evidence / "render-plan.json")
    for name in plan["shards"]:
        folder = evidence / name
        folder.mkdir(exist_ok=True)
        for filename in ("request.json", "frames.jsonl"):
            copy(scratch / name / filename, folder / filename)
        rows.update({row["frame"]: row for row in _stats(folder / "frames.jsonl") if "frame" in row})

    def write_sources(out):
        for frame in range(plan["frame_count"]):
            path, row = sources[frame], rows[frame]
            if abs(row["absolute_s"] - frame / FPS) > 1e-10:
                raise ValueError(f"ledger source timestamp differs at frame {frame}")
            record = {"output_frame": frame, "source_frame": frame, "source_s": frame / FPS,
                      "shard": path.parent.name, "png": path.name, "sha256": row["files"][path.name]}
            out.write(json.dumps(record, sort_keys=True) + "\n")

    mapping = output / "frame-sources.jsonl"
    atomic_write(mapping, write_sources)
    digests[mapping.name] = hash_file(mapping)
    return digests


def _encode_stage(args, episode, trace, stage, bundle):
    plan = read_json(args.scratch / "render-plan.json")
    count = trace.config.frame_count
    expected = {"state_id": trace.state_id, "bundle_id": bundle.name, "frame_count": count,
                "fps": FPS, "preset": args.preset}
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("render plan differs from the sealed product mission")
    edition = film_edition(args.case_id)
    hud = _hud_artifact(args.hud, trace.state_id, count, edition) if args.hud is not None else None
    dimensions = PRESETS[args.preset][:2]
    if args.stage == "preview":
        windows = [Preview(**row) for row in plan["previews"]]
        print("Verifying preview source frames", flush=True)
        sources = [_source_frames(args.scratch, plan, row.first, row.stop) for row in windows]
        wav, _ = _timeline(args.output, bundle)
        previews = {}
        for row, images in zip(windows, sources, strict=True):
            print(f"Encoding {row.tag} [{row.first}, {row.stop})", flush=True)
            destination = args.output / "preview" / f"{args.case_id.split('-', 1)[0]}-{row.tag}.mp4"
            previews[row.tag] = _encode_window(destination, images, row.first, row.stop, wav,
                                              hud=args.hud, dimensions=dimensions)
        write_json(args.output / "preview" / "preview-manifest.json", {
            "state_id": trace.state_id, "render_bundle_id": bundle.name, "hud": hud, "previews": previews,
        })
        return

    print(f"Verifying {count} consecutive source PNGs", flush=True)
    sources = _source_frames(args.scratch, plan, 0, count)
    ledgers = _copy_ledgers(args.output, args.scratch, plan, sources)
    wav, timeline = _timeline(args.output, bundle)
    product_name = edition.filename
    destination = args.output / "film" / product_name
    cues = _chapter_cues(episode, stage, count)
    print(f"Encoding and checking {destination}", flush=True)
    media = _encode_window(destination, sources, 0, count, wav, hud=args.hud, cues=cues,
                           dimensions=dimensions)
    for key, suffix in (("subtitles", ".srt"), ("ffprobe", ".ffprobe.json"), ("decode", ".decode.sha256")):
        path = destination.with_suffix(suffix)
        media[key] = {"file": str(path.relative_to(args.output)), "sha256": hash_file(path)}
    report = args.output / "film-manifest.json"
    write_json(report, {"state_id": trace.state_id, "render_bundle_id": bundle.name,
                        "episode_manifest_sha256": hash_file(episode / "manifest.json"),
                        "stage_sha256": hash_file(episode / "continuous-course.json"),
                        "source_frames": count, "fps": FPS, "playback_speed": 1.0, "camera_edition": "cinematic",
                        "preset": args.preset, "vehicle_profile_id": args.presentation_profile,
                        "art_direction": edition.art, "media": media, "hud": hud, "timeline_wav": timeline, "ledgers": ledgers,
                        "chapters": [{"frame": frame, "time_s": frame / FPS, "title": title}
                                     for frame, title in cues]})
    print(report.resolve(), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "output", "scratch"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--preset", choices=(PRESET, "continuous-hd"))
    parser.add_argument("--presentation-profile", choices=("u09-presentation-280",))
    parser.add_argument("--stage", choices=("render", "encode", "preview"), required=True)
    parser.add_argument("--gpus", default=DEFAULT_GPUS,
                        help="GPU indices, with repeated indices assigning multiple workers")
    parser.add_argument("--hud", type=Path, help="lossless minimap video")
    args = parser.parse_args(argv)
    edition = film_edition(args.case_id)
    args.presentation_profile = args.presentation_profile or edition.profile
    args.preset = args.preset or edition.preset
    if edition.art and args.preset != edition.preset:
        parser.error(f"{args.case_id} requires the native {edition.preset} preset")
    if args.stage == "render" and args.blender is None:
        parser.error("--blender is required for rendering")
    if args.stage == "encode" and args.hud is None:
        parser.error("--hud is required for the finished film")
    episode, trace, stage, bundle = _prepare(args)
    if args.stage == "render":
        _render_stage(args, trace, stage, bundle)
    else:
        _encode_stage(args, episode, trace, stage, bundle)


if __name__ == "__main__":
    main()
