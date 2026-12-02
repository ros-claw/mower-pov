"""Encode a contiguous U02 excerpt from the verified master frames."""

import argparse
from pathlib import Path
import time
from tempfile import TemporaryDirectory

from mower_pov.cases.evidence import hash_file, write_json
from mower_pov.cases.schema import read_json
from mower_pov.rendering.blender_scene import PRESETS
from mower_pov.rendering.driver import _stats
from render_challenge import _build_media, verified_frames
from render_enclosed import CASE_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--start-frame", default=0, type=int)
    parser.add_argument("--stop-frame", default=360, type=int)
    parser.add_argument("--label", default="opening", choices=("opening","trim-lap","hedgehog"))
    parser.add_argument("--case-id", default=CASE_ID)
    args = parser.parse_args()
    output = args.root/args.label
    output.mkdir(parents=True, exist_ok=True)
    frames = tuple(range(args.start_frame,args.stop_frame))
    if not frames:
        parser.error("the excerpt needs a positive frame range")
    groups = []
    for folder in sorted(args.scratch.glob("frames-*")):
        _, start, stop = folder.name.split("-")
        span = tuple(range(max(int(start),frames[0]),min(int(stop),frames[-1]+1)))
        if span:
            groups.append((folder,span))
    if tuple(frame for _,span in groups for frame in span) != frames:
        parser.error("render shards do not span this contiguous frame window")
    for _ in range(180):
        records = {entry["frame"]:entry["files"] for folder,_ in groups
                   for entry in _stats(folder/"frames.jsonl") if "frame" in entry}
        if all(frame in records for frame in frames):
            break
        time.sleep(5)
    else:
        raise TimeoutError("the selected range did not finish rendering")

    sources = tuple(source for folder,span in groups for source in verified_frames(folder,span))
    run_ids = {read_json(folder/"request.json")["identity"]["run_id"] for folder,_ in groups}
    run_id, = run_ids
    video = output/f"{args.case_id}-{args.label}.mp4"
    with TemporaryDirectory(prefix=".opening-",dir=output) as staging:
        for source in sources:
            (Path(staging)/source.name).symlink_to(source.resolve())
        media = _build_media(output,Path(staging),frames,30,PRESETS["continuous"][:2],args.root/"timeline.wav",video)
    write_json(output/f"{args.label}-manifest.json", {
        "file":video.name, "sha256":hash_file(video), "source_frames":[frames[0],frames[-1]+1],
        "render_bundle_id":run_id, "media":media,
        "source_frame_sha256":{str(frame):records[frame][path.name] for frame,path in zip(frames,sources,strict=True)}
    })
    print(video.resolve())


if __name__ == "__main__":
    main()
