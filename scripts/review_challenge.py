"""Record objective playback evidence for the two continuous deliverables."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
from time import monotonic

from mower_pov.cases.evidence import hash_file, write_json


_STATUS = re.compile(r"(\d+\.\d+)\s+[AM]-[AV]:\s*([+-]?\d+\.\d+)\s+fd=\s*(\d+)")


def _play(video, expected_sha, seconds, log):
    if hash_file(video) != expected_sha:
        raise ValueError(f"unverified playback input {video}")
    # The SDL dummy device's sample clock advances faster than wall time.
    # Use the player's external clock to verify 1× pacing on a virtual sink.
    command = ["xvfb-run", "-a", "ffplay", "-autoexit", "-stats", "-sync", "ext",
               "-noframedrop", str(video)]
    started = monotonic()
    with log.open("wb") as stream:
        subprocess.run(command, stdout=stream, stderr=stream, check=True, timeout=seconds+45,
                       env={**os.environ, "SDL_AUDIODRIVER":"dummy", "SDL_RENDER_DRIVER":"software"})
    elapsed = monotonic() - started
    matches = [(float(clock), float(delta), int(drop))
               for clock, delta, drop in _STATUS.findall(log.read_text())]
    measured = [abs(delta) for clock, delta, _ in matches if clock >= .25]
    if not matches or matches[-1][0] < seconds-.25 or elapsed < seconds-.25 or max(
            row[2] for row in matches) != 0:
        last_clock = matches[-1][0] if matches else None
        drops = max((row[2] for row in matches), default=None)
        raise ValueError(f"playback clock {last_clock}, wall {elapsed:.3f}s, drops {drops} for {video}")
    return {"source":video.name, "sha256":expected_sha, "expected_duration_s":seconds,
            "wall_s":elapsed, "final_clock_s":matches[-1][0], "drop_frames":0,
            "median_absolute_player_av_delta_s":statistics.median(measured),
            "log_sha256":hash_file(log), "clock_source":"external", "virtual_video":True, "virtual_audio":True}


def review(root):
    variants = json.loads((root/"film/viewing-editions.json").read_text())
    main = variants["editions"]["corner-case-challenge-captioned"]
    full = json.loads((root/"full/full-episode-manifest.json").read_text())
    name = f"{full['case_id']}-full-episode.mp4"
    jobs = ((root/"film"/main["file"], main["sha256"], main["seconds"], root/"film-playback.log"),
            (root/"full"/name, full["video_sha256"], full["frame_count"]/full["fps"], root/"h08-playback.log"))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        stages = list(pool.map(lambda args: _play(*args), jobs))
    output = root/"review.json"
    write_json(output, {"program_playback":"PASS","playback":stages,
                        "human_continuous_view":"pending","human_audition":"pending"})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery_root", type=Path)
    print(review(parser.parse_args().delivery_root))


if __name__ == "__main__":
    main()
