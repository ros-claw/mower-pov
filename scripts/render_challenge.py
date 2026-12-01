"""Render a sealed static hero episode to an absolute-time onboard review."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave

from mower_pov.audio import synthesize_audio
from mower_pov.cache import load_bundle
from mower_pov.cases.contracts_v2 import HeroSpec
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.render_failure import _bundle
from mower_pov.cases.schema import read_json
from mower_pov.rendering.blender_scene import PRESETS
from mower_pov.rendering.driver import RenderRequest, render_frames
from mower_pov.rendering.preview import encode_preview, frame_sources, mux_audio


def _window(stage, fps, frame_count, selection=None):
    first, stop = selection if selection is not None else (stage.get("clip_first"), stage.get("clip_stop"))
    if (fps != 30 or type(first) is not int or type(stop) is not int
            or not 0 <= first < stop <= frame_count or stop - first < 3):
        raise ValueError("the window must contain at least three source frames on the 30 fps timeline")
    keys = ([first, (first + stop) // 2, stop - 1] if selection is not None
            else stage.get("key_frames", [first, (first + stop) // 2, stop - 1]))
    if (not isinstance(keys, list) or len(keys) != 3
            or any(type(frame) is not int or not 0 <= frame < frame_count for frame in keys)
            or not keys[0] < keys[1] < keys[2]):
        raise ValueError("hero-stage.json must give three distinct, increasing absolute key frames")
    if "segments" not in stage:
        raise ValueError("hero-stage.json is missing the recorded segments")
    return tuple(range(first, stop)), tuple(keys)


def _artifact(file, output):
    return {"file": str(file.relative_to(output)), "sha256": hash_file(file)}


def verified_frames(directory, frame_indices):
    """Bind the picture bytes at assembly time to the renderer's frame ledger."""
    ledger = {}
    with (directory/"frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if "frame" in record:
                ledger[record["frame"]] = record["files"]
    indices = tuple(frame_indices)
    sources = frame_sources([directory], indices)
    for frame, path in zip(indices, sources, strict=True):
        expected = ledger.get(frame, {}).get(path.name)
        if expected is None or hash_file(path) != expected:
            raise ValueError(f"damaged or unregistered source frame {path}")
    return sources


def _build_media(output, images, frames, fps, dimensions, wav, video):
    with TemporaryDirectory(prefix=".encode-", dir=output) as folder:
        silent = Path(folder) / "silent.mp4"
        report = encode_preview([images], frames, fps, silent)
        report.update(mux_audio(silent, wav, frames[0], frames[-1] + 1, fps, video))
    response = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format",
        "-of", "json", str(video),
    ], text=True)
    probe = json.loads(response)
    streams = probe["streams"]
    if len(streams) != 2 or [stream["codec_type"] for stream in streams] != ["video", "audio"]:
        raise ValueError("preview must contain an onboard video stream and a stereo audio stream")
    picture, sound = streams
    if ((picture["width"], picture["height"]) != dimensions
            or int(picture["nb_read_frames"]) != len(frames)
            or Fraction(picture["avg_frame_rate"]) != fps
            or picture["codec_name"] != "h264" or sound["codec_name"] != "aac"
            or abs(float(picture["start_time"])) > 1e-6
            or abs(float(sound["start_time"])) > 1e-6):
        raise ValueError("muxed preview differs from the requested video window")
    probe_path = output / "ffprobe.json"
    write_json(probe_path, probe)
    decoded = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
        "-map", "0:v:0", "-map", "0:a:0", "-c:v", "rawvideo", "-threads:v", "1",
        "-c:a", "pcm_s16le", "-f", "streamhash", "-hash", "SHA256", "-",
    ], text=True)
    if not decoded.startswith("0,v,SHA256=") or "\n1,a,SHA256=" not in decoded:
        raise ValueError("full decode did not return hashes for both streams")
    decode_path = output / "decode.sha256"
    decode_path.write_text(decoded, encoding="ascii")

    first_sample, stop_sample = report["audio_start_sample"], report["audio_end_sample"]
    with wave.open(str(wav), "rb") as source:
        source.setpos(first_sample)
        pcm = source.readframes(stop_sample - first_sample)
        if len(pcm) != (stop_sample - first_sample) * source.getnchannels() * source.getsampwidth():
            raise ValueError("timeline WAV did not contain the full source sample window")
    report.update(source_pcm_window_sha256=sha256(pcm).hexdigest(),
                  ffprobe=_artifact(probe_path, output), decoded_streams=_artifact(decode_path, output))
    return report


def render_window(run, identifier, output, blender, device, gpu_index, *, selection=None,
                  preset="hero", shutter_ms=0., shutter_samples=1):
    case, trace, _ = load_episode(run, identifier)
    if not isinstance(case, HeroSpec) or trace.trajectory is None:
        raise ValueError(f"{identifier} must be a v2 hero case with an executed trajectory")
    episode = run / "episodes" / identifier
    if output.resolve().is_relative_to(episode.resolve()):
        raise ValueError("preview output must be outside the sealed episode directory")
    stage_path = episode / "hero-stage.json"
    stage = read_json(stage_path)
    frames, keys = _window(stage, trace.config.render.fps, trace.config.frame_count, selection)
    seen = tuple(sorted(set(frames + keys)))
    output.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(_bundle(case, trace, output / "state"))
    images = output / "frames"
    result = render_frames(RenderRequest(
        bundle.run_dir, seen, preset, images, blender, device=device, gpu_index=gpu_index,
        deep_focus=True, png_only=True, shutter_ms=shutter_ms, shutter_samples=shutter_samples,
    ))
    if result.failed_frames or result.produced_frames != seen:
        raise ValueError(f"Blender did not finish the hero frame window. See {result.worker_log}")

    key_dir = output / "keyframes"
    key_dir.mkdir(exist_ok=True)
    fps = bundle.resolved_config.render.fps
    key_artifacts = []
    for frame, source in zip(keys, frame_sources([images], keys)):
        destination = key_dir / source.name
        shutil.copyfile(source, destination)
        key_artifacts.append({"absolute_frame": frame, "absolute_s": frame / fps,
                              **_artifact(destination, output)})

    wav = synthesize_audio(bundle, output / "timeline.wav")
    video = output / f"{identifier}.mp4"
    media = _build_media(output, images, frames, fps, PRESETS[preset][:2], wav, video)
    episode_record = read_json(episode / "manifest.json")
    request_path = images / "request.json"
    request = read_json(request_path)
    report = output / "window.json"
    write_json(report, {
        "case_id": identifier, "state_id": trace.state_id, "scenario_digest": trace.scenario_id,
        "episode_request_id": episode_record["request_id"],
        "episode_manifest_sha256": hash_file(episode / "manifest.json"),
        "stage_sha256": hash_file(stage_path), "segments": stage["segments"],
        "geometry_id": bundle.manifest["identity"]["hero_geometry_id"],
        "render_bundle_id": bundle.run_id, "render_request_id": request["fingerprint"],
        "render_request": _artifact(request_path, output),
        "frame_ledger": _artifact(images / "frames.jsonl", output),
        "preset": preset, "device": result.device,
        "absolute_first_frame": frames[0], "absolute_stop_frame_exclusive": frames[-1] + 1,
        "keyframes": key_artifacts, "timeline_wav": _artifact(wav, output),
        "video": {**media, **_artifact(video, output)},
        "review": {"keyframes": "pending", "normal_speed_video": "pending", "audition": "pending"},
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Root of the sealed numeric evidence")
    parser.add_argument("case_id", help="Hero case identifier in request.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", type=Path, default=Path("blender"))
    parser.add_argument("--device", choices=("CPU", "CUDA", "OPTIX", "HIP", "ONEAPI", "METAL"),
                        default="CPU")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--frames", help="Absolute frames as first:stop, with stop excluded")
    parser.add_argument("--preset", choices=PRESETS, default="hero")
    parser.add_argument("--shutter-ms", type=float, default=0.)
    parser.add_argument("--shutter-samples", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        selection = tuple(map(int, args.frames.split(":"))) if args.frames else None
        if selection is not None and len(selection) != 2:
            raise ValueError("--frames expects first:stop")
        print(render_window(args.run, args.case_id, args.output, args.blender, args.device, args.gpu_index,
                            selection=selection, preset=args.preset, shutter_ms=args.shutter_ms,
                            shutter_samples=args.shutter_samples))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"render_challenge: {exc}\n")


if __name__ == "__main__":
    main()
