"""Produce the morning yard from a single sealed episode, or repeat any one stage."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from render_product_raw import film_edition

ROOT = Path(__file__).resolve().parents[1]
CASE = "U10-morning-yard"
STAGES = ("simulate", "measure", "baseline", "compare", "map", "render", "encode", "review")


def production_steps(scratch, output, gpus, blender):
    scratch, output = scratch.resolve(), output.resolve()
    if (scratch.is_relative_to(output) or output.is_relative_to(scratch / "frames")
            or output.is_relative_to(scratch / "baseline")):
        raise ValueError("keep scratch outside the delivery directory")
    py = sys.executable
    run = str(output / "numeric")
    shared = ["--run", run, "--case-id", CASE]
    frames = str(scratch / "frames")
    hud = str(scratch / "minimap.mkv")
    renderer = [py, "scripts/render_product_raw.py", *shared, "--output", str(output),
                "--scratch", frames]
    return {
        "simulate": [py, "-m", "mower_pov", "cases", "run", "scenarios/suites/morning-yard.json",
                     "--policy", "challenge-v2", "--out", run, "--timeout-s", "700"],
        "measure": [py, "scripts/audit_mowing_path.py", *shared,
                    "--output", str(output / "travel.json")],
        "baseline": [py, "-m", "mower_pov", "cases", "run", "benchmarks/morning-yard/suite.json",
                     "--policy", "challenge-v2", "--out", str(scratch / "baseline"), "--timeout-s", "700"],
        "compare": [py, "scripts/compare_morning_yard.py", "--old-run", str(scratch / "baseline"),
                    "--new-run", run, "--output", str(output / "U09-U10-comparison.png")],
        "map": [py, "scripts/product_minimap.py", *shared, "--style", film_edition(CASE).art,
                "--output", hud],
        "render": [*renderer, "--stage", "render", "--gpus", gpus,
                   "--blender", str(blender or "blender")],
        "encode": [*renderer, "--stage", "encode", "--hud", hud],
        "review": [py, "scripts/morning_review.py", "--output", str(output)],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--gpus", default="0", help="OptiX device indices, one per worker")
    parser.add_argument("--blender", default=os.environ.get("MOWER_BLENDER", "blender"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(map(str, (ROOT / "src", ROOT / "scripts")))
    blender = str(Path(args.blender).resolve()) if os.sep in args.blender else args.blender
    steps = production_steps(args.scratch, args.output, args.gpus, blender)
    for name, cmd in steps.items():
        if args.stage not in (name, "all"):
            continue
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
