"""Prepare and encode the closeout's short, frame-verified review deliverables."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.render_failure import _bundle
from mower_pov.cases.schema import read_json


WINDOWS = {
    "wheel-dock": (60, 297, "U09-轮胎接地与出桩"),
    "wheel-roll": (409, 530, "U09-驱动轮完整滚动周期"),
    "dog-studio": (0, 300, "U09-暖棕犬接触样片-中性光"),
    "dog-yard": (0, 300, "U09-暖棕犬接触样片-庭院低机位"),
    "hedgehog-study": (1740, 1995, "U09-刺猬慢走与停留"),
    "hedgehog-pov": (1880, 2270, "U09-刺猬让行与换行-连续回放"),
    "dog-live": (483, 806, "U09-小狗横穿-实景观测回放"),
}


def prepare(run, case_id, output):
    spec, trace, verdict = load_episode(run, case_id)
    if not verdict["passed"]:
        raise ValueError("provide a sealed passing 28 cm profile replay for the scene samples")
    if abs(spec.robot.blade_radius_m - .14) > 1e-9:
        raise ValueError("the closeout presentation profile uses a 28 cm deck")
    stage = read_json(run / "episodes" / case_id / "continuous-course.json")
    root = Path(__file__).resolve().parents[1]
    inputs = (
        *sorted((root / "src/mower_pov/final_closeout").glob("*.py")),
        *sorted((root / "src/mower_pov/rendering").glob("blender_*.py")),
        *sorted((root / "src/mower_pov/actors").glob("*.py")),
        *sorted((root / "configs/robot-profiles").glob("*.json")),
        *sorted((root / "assets/animals/dog").glob("*lock*")),
        root / "src/mower_pov/terrain.py",
        Path(__file__), Path(__file__).with_name("blender_u09_review.py"),
    )
    code_hashes = {str(path.resolve().relative_to(root)): hash_file(path) for path in inputs}
    review_digest = sha256(json.dumps(code_hashes, sort_keys=True).encode()).hexdigest()
    product = {
        "dock_pose": stage["dock_pose"], "undock_s": stage["undock_s"], **stage["docking"],
        "camera_edition": "closeout-review", "vehicle_profile_id": "u09-presentation-280",
        "animal_asset_id": "u09-closeout-actors", "u09_review_digest": review_digest,
    }
    state = output / "render-state"
    world = _bundle(spec, trace, state, product=product)
    dog_empty_yard = _bundle(replace(spec, actors=()), trace, state,
                             product={**product, "test_fixture": "dog-review-same-behavior"})
    result = {"world_state_id": trace.state_id, "case_id": case_id,
              "world_bundle": str(world), "dog_empty_yard": str(dog_empty_yard),
              "review_digest": review_digest, "render_source_sha256": code_hashes,
              "source_episode_manifest_sha256": hash_file(run / "episodes" / case_id / "manifest.json"),
              "source_rendered_actor_model_used_by_sensor": False,
              "windows": WINDOWS}
    write_json(output / "review-inputs.json", result)
    print(json.dumps(result, ensure_ascii=False))


def verified_frames(folder, first, stop):
    rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    images = [row for row in rows if "frame" in row]
    if [row["frame"] for row in images] != list(range(first, stop)):
        raise ValueError(f"non-consecutive or incomplete frame ledger in {folder}")
    for row in images:
        frame = row["frame"]
        expected = f"frame-{frame:06d}.png"
        if (row["file"] != expected or abs(row["time_s"] - frame / 30) > 1e-9
                or row["sha256"] != hash_file(folder / expected)):
            raise ValueError(f"frame hash or absolute clock mismatch for {expected}")
    return rows[0]


def encode(kind, folder, output, review_plan):
    first, stop, title = WINDOWS[kind]
    render = verified_frames(folder, first, stop)
    plan = read_json(review_plan)
    if (render.get("review_digest") != plan["review_digest"]
            or render.get("source_world_state") != plan["world_state_id"]
            or render.get("kind") != kind):
        raise ValueError("source frames do not match the locked review plan and requested sample")
    movie = output / f"{title}.mp4"
    target = movie.with_name(f".{movie.stem}.pending.mp4")
    output.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4",
            "-framerate", "30", "-start_number", str(first), "-i", str(folder / "frame-%06d.png"),
            "-frames:v", str(stop - first), "-vf",
            "format=gbrp,zscale=matrixin=gbr:transferin=iec61966-2-1:primariesin=709:rangein=full:"
            "matrix=709:transfer=709:primaries=709:range=limited,format=yuv420p",
            "-threads:v", "4", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", str(target),
        ], check=True)
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(target),
        ], text=True))
        video, = probe["streams"]
        if (video["codec_type"] != "video" or video["avg_frame_rate"] != "30/1"
                or int(video["nb_frames"]) != stop - first):
            raise ValueError("review movie did not preserve the source interval at 30 fps")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(target),
                        "-f", "null", "-"], check=True)
        target.replace(movie)
    finally:
        target.unlink(missing_ok=True)
    metadata = {
        "file": movie.name, "sha256": hash_file(movie), "first": first, "stop": stop,
        "fps": 30, "duration_s": (stop - first) / 30, "playback_rate": 1.,
        "width": video["width"], "height": video["height"], "audio": "silent_visual_review",
        "render": render, "frame_ledger_sha256": hash_file(folder / "frames.jsonl"),
        "program_decode": "PASS",
    }
    write_json(movie.with_suffix(".json"), metadata)
    print(movie)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="stage", required=True)
    inputs = actions.add_parser("prepare")
    inputs.add_argument("--run", type=Path, required=True)
    inputs.add_argument("--case", default="U09-280-u08-planner")
    inputs.add_argument("--output", type=Path, required=True)
    codec = actions.add_parser("encode")
    codec.add_argument("kind", choices=WINDOWS)
    codec.add_argument("--frames", type=Path, required=True)
    codec.add_argument("--output", type=Path, required=True)
    codec.add_argument("--review-plan", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.run, args.case, args.output)
    else:
        encode(args.kind, args.frames, args.output, args.review_plan)


if __name__ == "__main__":
    main()
