"""Render one episode at 1x with an early playable proof from the same frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from mower_pov.audio import synthesize_audio
from mower_pov.cache import load_bundle
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.render_failure import _bundle
from mower_pov.cases.schema import read_json
from mower_pov.rendering.blender_scene import PRESETS
from mower_pov.rendering.driver import RenderRequest, render_frames
from render_challenge import _build_media, verified_frames


def _partitions(first, stop, devices):
    count = min(len(devices), stop-first)
    if count <= 0:
        raise ValueError("a positive source window and a GPU are required")
    bounds = [first + i*(stop-first)//count for i in range(count+1)]
    return [(device, tuple(range(a, b))) for device, a, b in zip(devices[:count], bounds, bounds[1:])]


def _render_group(bundle, destination, first, stop, devices, blender, preset):
    def one(task):
        index, frames = task
        folder = destination/f"frames-{frames[0]:06d}-{frames[-1]+1:06d}"
        print(f"GPU {index} renders [{frames[0]}, {frames[-1]+1})", flush=True)
        result = render_frames(RenderRequest(bundle.run_dir, frames, preset, folder, blender,
                                             device="OPTIX", gpu_index=index, deep_focus=True,
                                             png_only=True))
        if result.failed_frames or result.produced_frames != frames:
            raise ValueError(f"incomplete absolute frame range at {folder}. See {result.worker_log}")
        print(f"GPU {index} verified {len(frames)} frames", flush=True)
        return folder, frames

    tasks = _partitions(first,stop,devices)
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        return list(pool.map(one,tasks))


def _encode(groups, output, basename, bundle, wav, fps, dimensions, start, stop):
    output.mkdir(parents=True, exist_ok=True)
    expected = tuple(range(start,stop))
    supplied = tuple(frame for _, frames in groups for frame in frames)
    if supplied != expected:
        raise ValueError("source frame intervals must be contiguous and ordered")
    video = output/basename
    with TemporaryDirectory(prefix=".frames-", dir=output) as directory:
        staging = Path(directory)
        for folder, ids in groups:
            request = read_json(folder/"request.json")
            if request["identity"]["run_id"] != bundle.run_id:
                raise ValueError("one render shard belongs to a different input bundle")
            for frame in verified_frames(folder, ids):
                (staging/frame.name).symlink_to(frame.resolve())
        media = _build_media(output, staging, expected, fps, dimensions, wav, video)
    write_json(output/"media-manifest.json", {
        "episode_state_id": bundle.manifest["identity"]["state_id"],
        "scene_id":bundle.manifest["identity"]["hero_geometry_id"],
        "render_bundle_id":bundle.run_id,
        "source_frames":[start,stop],
        "complete_uninterrupted_episode":start == 0 and stop == bundle.resolved_config.frame_count,
        "shards":[{"first":frames[0],"stop":frames[-1]+1,
                   "request_sha256":hash_file(folder/"request.json"),
                   "ledger_sha256":hash_file(folder/"frames.jsonl")} for folder,frames in groups],
        "media":media, "file":video.name,"sha256":hash_file(video),
        "human_video_review":"pending","human_audition":"pending",
    })
    print(video.resolve(),flush=True)
    return video


def render(run, output, scratch, blender, devices, preset):
    case_id = "U01-continuous-lawn"
    spec, trace, verdict = load_episode(run, case_id)
    if not verdict["passed"] or trace.trajectory is None:
        raise ValueError("continuous lawn render requires a verified execution")
    stage = read_json(run/"episodes"/case_id/"continuous-course.json")
    config = trace.config
    fps = config.render.fps
    cutoff = min(config.frame_count-1, round((stage["adjacent_return_pass_s"][0]+6.0)*fps))
    if cutoff < fps*5:
        raise ValueError("edge preview must include a complete adjacent return moment")
    output.mkdir(parents=True,exist_ok=True)
    scratch.mkdir(parents=True,exist_ok=True)
    bundle = load_bundle(_bundle(spec, trace, output/"state"))
    wav = synthesize_audio(bundle, output/"timeline.wav")
    dimensions = PRESETS[preset][:2]

    opening = _render_group(bundle, scratch, 0, cutoff, devices, blender, preset)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first_media = pool.submit(_encode, opening, output/"edge-proof", "U01-edge-proof.mp4",
                                  bundle,wav,fps,dimensions,0,cutoff)
        body = _render_group(bundle, scratch, cutoff, config.frame_count, devices, blender, preset)
        first_media.result()
    return _encode(opening+body, output/"film", "U01-continuous-lawn.mp4",
                   bundle,wav,fps,dimensions,0,config.frame_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--blender",type=Path,required=True)
    parser.add_argument("--preset",choices=PRESETS,default="continuous")
    parser.add_argument("--gpus",default="0,1,2,3")
    args = parser.parse_args()
    devices = tuple(map(int,args.gpus.split(",")))
    if len(set(devices)) != len(devices) or any(index < 0 for index in devices):
        parser.error("GPU indices must be unique and nonnegative")
    render(args.run,args.output,args.scratch,args.blender,devices,args.preset)


if __name__ == "__main__":
    main()
