"""Compare sealed joint and sequential H08 replays on the registered combined suite."""

import argparse
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mower_pov.cases.combined_course import combined_candidates
from mower_pov.cases.coverage_v2 import build_target_grid
from mower_pov.cases.evidence import verify_episode, write_json
from mower_pov.cases.hero import _actor_margin
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.resolve import canonical_digest, scenario_digest
from mower_pov.cases.runner import load_suite, validate_suite
from mower_pov.cases.schema import read_json
from mower_pov.cases.schema_v2 import load_hero_spec


_SUITE_PATH = Path(__file__).resolve().parents[1] / "scenarios" / "suites" / "combined-v1.json"
_RATES = {"observations_hz": 30, "policy_hz": 60, "world_hz": 240}


@dataclass(frozen=True)
class _Run:
    id: str
    policy_version: str
    identity: dict
    cases: list[dict]
    summary: list[dict]


def _request(root, policy, suite, specs):
    header = read_json(root / "request.json")
    fingerprint = header.pop("request_id")
    if header["suite"] != suite.id or canonical_digest(header) != fingerprint:
        raise ValueError(f"{root} does not have a valid {suite.id} request")
    sources = header["identity"]
    actual_policy, version = sources["policy"]
    if actual_policy != policy:
        raise ValueError(f"{root} uses {actual_policy}, expected {policy}")
    expected_cases = [
        {"id": spec.id, "digest": scenario_digest(spec), "seed_override": entry.seed, "valid": True}
        for entry, spec in zip(suite.cases, specs)
    ]
    for record in expected_cases:
        record["request_id"] = canonical_digest({"sources": sources, "case": record})
    if header["cases"] != expected_cases:
        raise ValueError(f"{root} does not match the registered {suite.id} scenarios")
    summary = read_json(root / "summary.json")
    if (summary["suite_id"] != suite.id or summary["policy_id"] != policy
            or summary["request_id"] != fingerprint or summary["incomplete"]
            or [row["id"] for row in summary["rows"]] != [spec.id for spec in specs]):
        raise ValueError(f"{root} does not contain a finished {suite.id} run")
    identity = {k: v for k, v in sources.items() if k != "policy"}
    return _Run(fingerprint, version, identity, expected_cases, summary["rows"])


def _trace_metrics(path, spec):
    with np.load(path, allow_pickle=False) as trace:
        times = trace["trajectory/time_s"]
        if (times.ndim != 1 or len(times) < 2 or times[0] != 0
                or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.)):
            raise ValueError(f"invalid recorded time axis in {path}")
        position = trace["trajectory/position_m"]
        yaw = trace["trajectory/unwrapped_yaw"]
        tracks = trace["story/tracks"]
        if (position.shape != (len(times), 3) or yaw.shape != times.shape or tracks.ndim != 3
                or tracks.shape[:2] != (len(times), len(spec.actors)) or tracks.shape[2] < 2
                or not all(np.isfinite(values).all() for values in (position, yaw, tracks))):
            raise ValueError(f"invalid recorded chassis or actor tracks in {path}")
        trajectory = SimpleNamespace(time_s=times, position_m=position, unwrapped_yaw=yaw)
        story = SimpleNamespace(tracks=tracks)
        margin, time = _actor_margin(spec, trajectory, story)
    return float(times[-1]), margin, time


def _episode(root, record, summary, spec, regions, candidates):
    directory = root / "episodes" / spec.id
    manifest_id = verify_episode(directory, record["request_id"])
    verdict = read_json(directory / "verdict.json")
    trace_path = directory / "trace.json"
    trace = read_json(trace_path) if trace_path.is_file() else {}
    case_path = directory / "case.json"
    if case_path.is_file():
        case = load_hero_spec(case_path)
        if scenario_digest(case) != record["digest"] or resolve_regions(case).geometry_id != regions.geometry_id:
            raise ValueError(f"{directory} has a different scenario or geometry")
    elif trace or verdict["passed"]:
        raise ValueError(f"{directory} lacks its registered scenario")
    if trace and trace["scenario_id"] != record["digest"]:
        raise ValueError(f"{directory} trace has a different scenario identity")
    if (summary["case_digest"] != record["digest"] or summary["outcome"] != verdict["outcome"]
            or summary["passed"] != verdict["passed"] or summary["state_id"] != trace.get("state_id")
            or summary["directory"] != f"episodes/{spec.id}"):
        raise ValueError(f"{directory} summary differs from its sealed evidence")

    paths = {"observations": directory / "observation-action-log.json", "trace": directory / "trace.npz",
             "actor_events": directory / "actor-events.json", "plan": directory / "hero-stage.json"}
    missing = [name for name, path in paths.items() if not path.is_file()]
    metrics = verdict["metrics"]
    if metrics is None:
        missing.append("coverage_reference")
    if verdict["passed"] and missing:
        raise ValueError(f"{directory} passed without complete episode evidence: {', '.join(missing)}")

    if paths["observations"].is_file():
        log = read_json(paths["observations"])
        if any(log.get(field) != value for field, value in _RATES.items()):
            raise ValueError(f"{directory} uses a different observation and control model")
    stage = read_json(paths["plan"]) if paths["plan"].is_file() else {}
    if stage and (stage["candidates"] != len(candidates) or not 0 <= stage["safe_candidates"] <= len(candidates)):
        raise ValueError(f"{directory} has a different candidate lane library")
    reference_id = target_id = resolution = None
    if metrics is not None:
        resolution = metrics["resolution_m"]
        grid = build_target_grid(regions, resolution)
        target_id = grid.target_id
        area = np.count_nonzero(grid.target_mask) * resolution ** 2
        if metrics["target_id"] != target_id or not isclose(metrics["target_area_m2"], area, abs_tol=1e-10):
            raise ValueError(f"{directory} has a different coverage target")
        reference_id = metrics["reference_id"]

    duration = dynamic_margin = dynamic_time = None
    if paths["trace"].is_file():
        duration, dynamic_margin, dynamic_time = _trace_metrics(paths["trace"], spec)
    clearance = verdict.get("clearance")
    static_bound = clearance["lower_bound_m"] if clearance else None
    static_margin = static_bound - clearance["required_m"] if clearance else None
    events = read_json(paths["actor_events"]) if paths["actor_events"].is_file() else None
    return {
        "manifest_id": manifest_id,
        "state_id": trace.get("state_id"),
        "plan_id": stage.get("plan_id"),
        "planned_lane_count": stage.get("safe_candidates"),
        "target_id": target_id,
        "reference_id": reference_id,
        "reference_witnesses": stage.get("reference_witnesses"),
        "resolution_m": resolution,
        "duration_s": duration,
        "within_simulation_budget": duration <= spec.duration_s + 1e-9 if duration is not None else None,
        "minimum_static_clearance_m": static_bound,
        "minimum_static_margin_m": static_margin,
        "minimum_dynamic_margin_m": dynamic_margin,
        "minimum_dynamic_margin_time_s": dynamic_time,
        "actor_events": events,
        "missing_measurements": missing,
        "verdict": verdict,
    }


def _deltas(joint, sequential):
    changes = {}
    for field in ("duration_s", "minimum_static_margin_m", "minimum_dynamic_margin_m"):
        a, b = joint[field], sequential[field]
        changes[field] = a - b if a is not None and b is not None else None
    for field in ("target_fraction_cut", "reference_fraction_cut", "target_cut_area_m2",
                  "repeat_area_m2", "largest_residual_m2"):
        a, b = ((item["verdict"]["metrics"] or {}).get(field) for item in (joint, sequential))
        changes[field] = a - b if a is not None and b is not None else None
    return changes


def compare(joint, sequential):
    """Read exact paired metrics while preserving failures and missing measurements."""
    suite = load_suite(_SUITE_PATH)
    specs = validate_suite(suite)
    roots = (Path(joint), Path(sequential))
    policies = ("challenge-v2", "combined-sequential")
    requests = [_request(root, policy, suite, specs) for root, policy in zip(roots, policies)]
    joint_run, sequential_run = requests
    if joint_run.policy_version != sequential_run.policy_version or joint_run.identity != sequential_run.identity:
        raise ValueError("paired requests differ in evaluator, sources or computation budget")
    pairs = []
    for index, spec in enumerate(specs):
        if spec.task != "combined" or spec.observation != "current_truth_geometry":
            raise ValueError(f"{spec.id} does not use the combined challenge observation model")
        regions = resolve_regions(spec)
        candidates = combined_candidates(spec)
        first, second = [_episode(root, request.cases[index], request.summary[index], spec, regions, candidates)
                         for root, request in zip(roots, requests)]
        for identity in ("target_id", "reference_id", "reference_witnesses", "resolution_m"):
            a, b = first[identity], second[identity]
            if a is not None and b is not None and a != b:
                raise ValueError(f"{spec.id} differs in paired {identity}")
        paired = not (first["missing_measurements"] or second["missing_measurements"])
        pairs.append({
            "id": spec.id,
            "scenario_digest": scenario_digest(spec),
            "geometry_id": regions.geometry_id,
            "simulation_budget_s": spec.duration_s,
            "candidate_lane_count": len(candidates),
            "candidate_lane_library_id": canonical_digest(candidates),
            "observation": {"provider": spec.observation, **_RATES},
            "registered_event_ids": [event.id for event in spec.events],
            "comparison_ready": paired,
            "joint": first,
            "sequential": second,
            "joint_minus_sequential": _deltas(first, second) if paired else None,
        })
    return {
        "version": 1,
        "suite_id": suite.id,
        "policies": dict(zip(("joint", "sequential"), policies)),
        "request_ids": {"joint": joint_run.id, "sequential": sequential_run.id},
        "shared_run_identity": joint_run.identity,
        "measurements": {
            "duration_s": "Recorded simulation time through the final world sample.",
            "minimum_static_margin_m": "Independent clearance lower bound less its required margin.",
            "minimum_dynamic_margin_m": "Swept chassis separation less actor radius and keepout.",
        },
        "cases": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint", type=Path)
    parser.add_argument("sequential", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.joint, args.sequential)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(args.out)
