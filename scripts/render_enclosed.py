"""Render a sealed U02 enclosure run from start to stop at its original frame rate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from math import ceil, floor
from pathlib import Path

from mower_pov.audio import synthesize_audio
from mower_pov.cache import load_bundle
from mower_pov.cases.evidence import load_episode, write_json
from mower_pov.cases.render_failure import _bundle
from mower_pov.cases.schema import read_json
from mower_pov.rendering.blender_scene import PRESETS
from render_continuous import _encode, _render_group


CASE_ID = "U02-enclosed-trim"


def _actor_window(numeric,case_id,actor,fps,frames):
    episode = numeric/"episodes"/case_id
    events = read_json(episode/"actor-events.json")
    stage = read_json(episode/"continuous-course.json")
    started = next(row["time_s"] for row in events if row["actor_id"]==actor and row["kind"]=="triggered")
    brake = stage["recovery_by_actor"][actor]["brake_s"]
    actions = read_json(episode/"observation-action-log.json")["actions"]
    resumed = next(row["time_s"] for row in actions if row["mode"]=="RESUME" and row["time_s"] > brake)
    return max(0,floor((started-.8)*fps)),min(frames,ceil((resumed+2.)*fps))


def _remaining_spans(first,stop,frames,devices):
    remaining = first + frames - stop
    bounds = [remaining*index//len(devices) for index in range(len(devices)+1)]
    for device,left,right in zip(devices,bounds[:-1],bounds[1:],strict=True):
        before = (left,min(right,first))
        after = (max(left,first)+stop-first,right+stop-first)
        yield device, tuple((a,b) for a,b in (before,after) if a < b)


def _priority_groups(args,bundle,frames,fps):
    render = _render_group
    devices = args.gpus
    first, stop = _actor_window(args.run,args.case_id,args.prioritize_actor,fps,frames)
    if not 0 < first < stop < frames or len(devices) < 2:
        return render(bundle,args.scratch,0,frames,devices,args.blender,args.preset)
    priority = render(bundle,args.scratch,first,stop,devices,args.blender,args.preset)
    write_json(args.output/"prioritized-window.json",{"first":first,"stop":stop,"actor":args.prioritize_actor})

    def finish(task):
        device, spans = task
        return [group for a,b in spans
                for group in render(bundle,args.scratch,a,b,(device,),args.blender,args.preset)]

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for groups in pool.map(finish,_remaining_spans(first,stop,frames,devices)):
            priority.extend(groups)
    return sorted(priority,key=lambda group:group[1][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--prioritize-actor")
    parser.add_argument("--gpus", nargs="+", default=(0, 1, 2, 3), type=int)
    parser.add_argument("--preset", default="continuous", choices=PRESETS)
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("provide unique, nonnegative GPU indices")
    spec, episode, verdict = load_episode(args.run, args.case_id)
    if not verdict["passed"] or episode.trajectory is None:
        parser.error("rendering requires a sealed, passing enclosure evaluation")

    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(_bundle(spec, episode, args.output/"state"))
    wav = synthesize_audio(bundle, args.output/"timeline.wav")
    frames = episode.config.frame_count
    fps = episode.config.render.fps
    dimensions = PRESETS[args.preset][:2]
    if args.prioritize_actor:
        groups = _priority_groups(args,bundle,frames,fps)
    else:
        groups = _render_group(bundle, args.scratch, 0, frames, args.gpus, args.blender, args.preset)
    _encode(groups, args.output/"film", f"{args.case_id}.mp4", bundle, wav, fps, dimensions, 0, frames)


if __name__ == "__main__":
    main()
