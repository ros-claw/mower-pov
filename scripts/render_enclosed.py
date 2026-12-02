"""Render a sealed U02 enclosure run from start to stop at its original frame rate."""

import argparse
from pathlib import Path

from mower_pov.audio import synthesize_audio
from mower_pov.cache import load_bundle
from mower_pov.cases.evidence import load_episode
from mower_pov.cases.render_failure import _bundle
from mower_pov.rendering.blender_scene import PRESETS
from render_continuous import _encode, _render_group


CASE_ID = "U02-enclosed-trim"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--gpus", nargs="+", default=(0, 1, 2, 3), type=int)
    parser.add_argument("--preset", default="continuous", choices=PRESETS)
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("provide unique, nonnegative GPU indices")
    spec, episode, verdict = load_episode(args.run, CASE_ID)
    if not verdict["passed"] or episode.trajectory is None:
        parser.error("rendering requires a sealed, passing enclosure evaluation")

    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(_bundle(spec, episode, args.output/"state"))
    wav = synthesize_audio(bundle, args.output/"timeline.wav")
    frames = episode.config.frame_count
    fps = episode.config.render.fps
    dimensions = PRESETS[args.preset][:2]
    groups = _render_group(bundle, args.scratch, 0, frames, args.gpus, args.blender, args.preset)
    _encode(groups, args.output/"film", f"{CASE_ID}.mp4", bundle, wav, fps, dimensions, 0, frames)


if __name__ == "__main__":
    main()
