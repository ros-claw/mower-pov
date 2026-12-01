"""Render an edit or a complete episode with repeatable GPU-local shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from tempfile import TemporaryDirectory

from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.rendering.blender_scene import PRESETS
from render_challenge import _build_media, verified_frames


def _render_jobs(run, output, blender, devices, preset, tasks, shutter_ms):
    output.mkdir(parents=True, exist_ok=True)
    renderer = Path(__file__).with_name("render_challenge.py")
    available = Queue()
    for index in devices:
        available.put(index)

    def one(task):
        name, case_id, first, stop = task
        device = available.get()
        try:
            target = output/name
            target.mkdir(exist_ok=True)
            arguments = [
                sys.executable, "-u", str(renderer), str(run), case_id, "--output", str(target),
                "--blender", str(blender), "--preset", preset, "--device", "OPTIX", "--gpu-index", str(device),
                "--frames", f"{first}:{stop}", "--shutter-ms", str(shutter_ms),
                "--shutter-samples", "3" if shutter_ms else "1",
            ]
            print(f"GPU {device} starts {name} {case_id} [{first},{stop}) {preset}", flush=True)
            with (target/"render.log").open("w") as log:
                subprocess.run(arguments, check=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
                               stdout=log, stderr=subprocess.STDOUT)
            print(f"GPU {device} finished {name}", flush=True)
            return target
        finally:
            available.put(device)

    # Longest first balances lots of unequal windows near the end of the batch.
    ordered = sorted(tasks, key=lambda task: task[2] - task[3])
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        return list(pool.map(one, ordered))


def render_edit(run, edit, output, blender, devices, preset, shutter_ms, indices=None):
    data = json.loads(edit.read_text())
    request = hash_file(run/"request.json")
    if request not in {data["request_sha256"], data.get("combined_request_sha256")}:
        raise ValueError("edit differs from the episode request")
    tasks = [(f"{index:02d}", row["case_id"], row["source_first"], row["source_stop"])
             for index, row in enumerate(data["clips"])
             if row["view"] == "onboard" and (indices is None or index in indices)]
    if not tasks:
        raise ValueError("no selected onboard clips")
    if data.get("combined_request_sha256") is not None:
        combined = request == data["combined_request_sha256"]
        if any((identifier == "H08-coverage-recovery") != combined for _, identifier, _, _ in tasks):
            raise ValueError("selected clips do not all come from the supplied source run")
    _render_jobs(run, output, blender, devices, preset, tasks, shutter_ms)


def render_full(run, identifier, output, blender, devices, preset, shutter_ms):
    _, trace, _ = load_episode(run, identifier)
    stop, fps = trace.config.frame_count, trace.config.render.fps
    if stop < 3 * len(devices):
        raise ValueError("too many GPU shards for this episode duration")
    bounds = [i * stop // len(devices) for i in range(len(devices) + 1)]
    tasks = [(f"shard-{i:02d}", identifier, a, b) for i,(a,b) in enumerate(zip(bounds,bounds[1:]))]
    shards = _render_jobs(run, output, blender, devices, preset, tasks, shutter_ms)
    wav = shards[0]/"timeline.wav"
    with TemporaryDirectory(prefix=".full-frames-", dir=output) as folder:
        frames = Path(folder)
        for shard in shards:
            report = json.loads((shard/"window.json").read_text())
            if report["state_id"] != trace.state_id or hash_file(shard/"timeline.wav") != hash_file(wav):
                raise ValueError("full replay shards differ in state or source audio")
            indices = range(report["absolute_first_frame"], report["absolute_stop_frame_exclusive"])
            for path in verified_frames(shard/"frames", indices):
                (frames/path.name).symlink_to(path.resolve())
        media = _build_media(output, frames, tuple(range(stop)), fps, PRESETS[preset][:2],
                             wav, output/f"{identifier}-full-episode.mp4")
    write_json(output/"full-episode-manifest.json", {
        "case_id": identifier, "state_id":trace.state_id, "preset":preset, "fps":fps, "frame_count":stop,
        "shard_windows": {shard.name:hash_file(shard/"window.json") for shard in shards},
        "media":media, "video_sha256":hash_file(output/f"{identifier}-full-episode.mp4"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--preset", choices=PRESETS, default="hero")
    parser.add_argument("--shutter-ms", type=float, default=0.)
    plan = parser.add_mutually_exclusive_group(required=True)
    plan.add_argument("--edit", type=Path)
    plan.add_argument("--full")
    parser.add_argument("--clips", help="Render only listed edit indices, e.g. 1,4,7")
    args = parser.parse_args()
    devices = tuple(int(value) for value in args.gpus.split(","))
    if len(set(devices)) != len(devices) or any(device < 0 for device in devices):
        parser.error("GPU indices must be unique nonnegative integers")
    if args.edit:
        indices = {int(value) for value in args.clips.split(",")} if args.clips else None
        render_edit(args.run, args.edit, args.out, args.blender, devices,args.preset,args.shutter_ms,indices)
    else:
        render_full(args.run, args.full, args.out, args.blender, devices,args.preset,args.shutter_ms)


if __name__ == "__main__":
    main()
