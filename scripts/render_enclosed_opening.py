"""Encode the opening 12 seconds from the same verified U02 master frames."""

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
    args = parser.parse_args()
    output = args.root/"opening"
    output.mkdir(parents=True, exist_ok=True)
    frames = tuple(range(360))
    group, = args.scratch.glob("frames-000000-*")
    ledger = group/"frames.jsonl"
    for _ in range(180):
        records = {entry["frame"]:entry["files"] for entry in _stats(ledger) if "frame" in entry}
        if all(frame in records for frame in frames):
            break
        time.sleep(5)
    else:
        raise TimeoutError("the first 12 seconds of the master did not finish")

    sources = verified_frames(group, frames)
    request = read_json(group/"request.json")
    video = output/f"{CASE_ID}-opening.mp4"
    with TemporaryDirectory(prefix=".opening-",dir=output) as staging:
        for source in sources:
            (Path(staging)/source.name).symlink_to(source.resolve())
        media = _build_media(output,Path(staging),frames,30,PRESETS["continuous"][:2],args.root/"timeline.wav",video)
    write_json(output/"opening-manifest.json", {
        "file":video.name, "sha256":hash_file(video), "source_frames":[0,len(frames)],
        "render_bundle_id":request["identity"]["run_id"], "media":media,
        "source_frame_sha256":{str(frame):records[frame][path.name] for frame,path in zip(frames,sources,strict=True)}
    })
    print(video.resolve())


if __name__ == "__main__":
    main()
