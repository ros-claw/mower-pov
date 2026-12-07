"""Verify the U08 checkout, archived configuration, and recorded episode."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import BadZipFile, ZipFile

import numpy as np

from ..cases.coverage_v2 import _sweep, build_target_grid
from ..cases.evidence import CorruptEvidence, hash_file, load_episode, write_json
from ..cases.regions import resolve_regions
from ..cases.resolve import scenario_digest
from ..cases.schema import load_spec, read_json


CASE_ID = "U08-ordered-mowing"
CONFIG = Path("scenarios/hero-video-v1") / f"{CASE_ID}.json"
SOURCE_ARCHIVE = "mower-pov-u08-source.zip"
METRIC_DEFINITIONS = {
    "target_area_m2": "Original grass target mask at 0.01 m resolution, excluding registered non-target surfaces.",
    "target_cut_area_m2": "Unique target cell centers touched during effective cutting, integrated over actual motion.",
    "repeat_area_m2": "Unique target cells with another cutting contact after a break in coverage of that cell.",
    "travel_m": "Length of the complete executed XY center path.",
    "blade_off_travel_m": "Executed XY distance on intervals starting with the effective cutting mask off.",
    "primary_work_time_s": "First effective cut to the measured end of main rows, including real animal responses.",
}


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _measure(spec, trace, stage):
    grid = build_target_grid(resolve_regions(spec), .01)
    cut, repeated = _sweep(trace.trajectory, grid, spec.robot.blade_radius_m, measure_repeat=True)
    area = grid.resolution_m ** 2
    travel = np.linalg.norm(np.diff(trace.trajectory.position_m[:, :2], axis=0), axis=1)
    return {
        "target_id": grid.target_id,
        "target_area_m2": int(grid.target_mask.sum()) * area,
        "target_cut_area_m2": int(cut.sum()) * area,
        "target_fraction_cut": int(cut.sum()) / int(grid.target_mask.sum()),
        "repeat_area_m2": int(repeated.sum()) * area,
        "travel_m": float(travel.sum()),
        "blade_off_travel_m": float(travel[~trace.trajectory.blade_enabled[:-1]].sum()),
        "primary_work_time_s": stage["primary_stop_s"] - stage["work_start_s"],
        "blade_diameter_m": 2 * spec.robot.blade_radius_m,
    }


def capture_baseline(repo_root: Path, commit: str, evidence_root: Path):
    """Read one pinned U08 baseline. Missing evidence cannot count as verified."""
    actual = _git(repo_root, "rev-parse", "HEAD")
    worktree = _git(repo_root, "status", "--porcelain=v1", "--untracked-files=all")
    manifest_path = evidence_root / "delivery-manifest.json"
    source = evidence_root / SOURCE_ARCHIVE
    run = evidence_root / "numeric"
    checks = {
        "exact_commit": "PASS" if actual == commit else "FAIL",
        "clean_worktree": "PASS" if not worktree else "FAIL",
        "source_configuration": "NOT_EVALUATED",
        "verified_episode": "NOT_EVALUATED",
        "recomputed_metrics": "NOT_EVALUATED",
    }
    metrics, problems = {}, []
    config_path = repo_root / CONFIG
    config_digest = hash_file(config_path) if config_path.is_file() else None
    evidence = {"delivery_manifest": str(manifest_path), "source_archive": str(source),
                "numeric_request": str(run / "request.json")}
    if manifest_path.is_file() and source.is_file() and config_digest:
        try:
            manifest = read_json(manifest_path)
            with ZipFile(source) as archive:
                archived_config = archive.read(f"mower-pov/{CONFIG.as_posix()}")
            trusted = (manifest["source_commit"] == commit
                       and manifest["files"][SOURCE_ARCHIVE] == hash_file(source)
                       and config_digest == sha256(archived_config).hexdigest())
            checks["source_configuration"] = "PASS" if trusted else "FAIL"
        except (ValueError, BadZipFile, OSError, KeyError) as exc:
            checks["source_configuration"] = "FAIL"
            problems.append(str(exc))
    else:
        problems.append("source archive, checkout configuration or delivery manifest is missing")

    stage_path = run / "episodes" / CASE_ID / "continuous-course.json"
    state_id = None
    if manifest_path.is_file() and (run / "request.json").is_file() and stage_path.is_file() and config_digest:
        try:
            manifest = read_json(manifest_path)
            spec, trace, verdict = load_episode(run, CASE_ID)
            state_id = trace.state_id
            original = load_spec(config_path).case
            matched = (
                trace.state_id == manifest["episode_state_id"]
                and scenario_digest(spec) == scenario_digest(original) == trace.scenario_id
                and trace.trajectory is not None
                and trace.config.mower.blade_radius_m == spec.robot.blade_radius_m
                and verdict["passed"]
            )
            checks["verified_episode"] = "PASS" if matched else "FAIL"
            if matched:
                stage = read_json(stage_path)
                metrics = _measure(spec, trace, stage)
                recorded = verdict["metrics"]
                keys = ("target_area_m2", "target_cut_area_m2", "target_fraction_cut", "repeat_area_m2")
                correct = metrics["target_id"] == manifest["target_id"] == recorded["target_id"] and all(
                    abs(metrics[key] - recorded[key]) <= 1e-9 for key in keys
                )
                checks["recomputed_metrics"] = "PASS" if correct else "FAIL"
                metrics["docking_position_error_m_full_precision"] = stage["docking"]["pose_error_m"]
                metrics["docking_heading_error_deg_full_precision"] = stage["docking"]["heading_error_deg"]
        except (ValueError, CorruptEvidence, OSError, KeyError) as exc:
            checks["verified_episode"] = "FAIL"
            problems.append(str(exc))
    else:
        problems.append("sealed episode, task summary or request is missing")
    status = ("FAIL" if "FAIL" in checks.values() else
              "NOT_EVALUATED" if "NOT_EVALUATED" in checks.values() else "PASS")
    return {
        "status": status, "commit": actual, "expected_commit": commit, "dirty": bool(worktree),
        "worktree_status": worktree.splitlines(), "config_sha256": config_digest,
        "robot_profile_id": "u08-research-408", "state_id": state_id, "checks": checks,
        "metrics": metrics, "metric_definitions": METRIC_DEFINITIONS, "evidence_paths": evidence,
        "missing": problems,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("commit")
    parser.add_argument("delivery", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = capture_baseline(args.repo, args.commit, args.delivery)
    write_json(args.output, report)
    print(report["status"])
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
