from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.combined_course import combined_candidates
from mower_pov.cases.evidence import seal, write_json
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.resolve import canonical_digest, scenario_digest
from mower_pov.cases.runner import load_suite, validate_suite
from mower_pov.cases.schema import read_json


SUITE = Path(__file__).resolve().parents[2] / "scenarios/suites/combined-v1.json"


def _sealed_pair(root):
    suite = load_suite(SUITE)
    specs = validate_suite(suite)
    roots = [root / "joint", root / "sequential"]
    for joint, run in zip((True, False), roots):
        run.mkdir()
        policy = "challenge-v2" if joint else "combined-sequential"
        sources = {"policy": [policy, "2"], "timeout_s": 180.,
                   "runner_sha256": "runner", "evaluator": "judge", "kernel_sha256": "kernel"}
        records, rows = [], []
        for entry, spec in zip(suite.cases, specs):
            regions = resolve_regions(spec)
            reference = build_reference(spec, regions, ())
            digest = scenario_digest(spec)
            record = {"id": spec.id, "digest": digest, "seed_override": None, "valid": True}
            request_id = canonical_digest({"sources": sources, "case": record})
            records.append({**record, "request_id": request_id})
            location = run / "episodes" / spec.id
            location.mkdir(parents=True)
            write_json(location / "case.json", read_json(entry.path))
            state = f"state-{spec.id}-{policy}"
            not_completed = not joint and spec.id == "H08-coverage-recovery"
            outcome = "TIMEOUT" if not_completed else "COMPLETED"
            write_json(location / "trace.json", {"state_id": state, "scenario_id": digest, "status": outcome})
            t = np.array([0., 11.25 if joint else 12.75])
            np.savez(location / "trace.npz", **{
                "trajectory/time_s": t,
                "trajectory/position_m": np.zeros((2, 3)),
                "trajectory/unwrapped_yaw": np.zeros(2),
                "story/tracks": np.full((2, len(spec.actors), 5), 2.),
            })
            candidates = len(combined_candidates(spec))
            write_json(location / "hero-stage.json", {"plan_id": f"plan-{state}", "candidates": candidates,
                       "safe_candidates": candidates, "reference_witnesses": []})
            write_json(location / "observation-action-log.json", {
                "observations_hz": 30, "policy_hz": 60, "world_hz": 240,
                "observations": [{}], "actions": [{}],
            })
            actor_events = [{"event_id": "ball-one", "actor_id": spec.actors[0].id,
                             "kind": "triggered", "time_s": 2. if joint else 3.}]
            write_json(location / "actor-events.json", actor_events)
            metrics = {
                "target_id": reference.target_id, "reference_id": reference.reference_id,
                "resolution_m": .01, "target_area_m2": float(reference.grid.target_mask.sum()) * .0001,
                "target_fraction_cut": .72 if joint else .71, "repeat_area_m2": .18 if joint else .21,
            }
            verdict = {"outcome": outcome, "passed": not not_completed, "validity": "VALID",
                       "metrics": metrics, "first_violation_s": None,
                       "clearance": {"lower_bound_m": .047, "required_m": .035, "status": "clear"},
                       "assertions": [{"name": "task_stopped", "status": "FAIL" if not_completed else "PASS"}]}
            write_json(location / "verdict.json", verdict)
            seal(location, request_id)
            rows.append({"id": spec.id, "case_digest": digest, "outcome": outcome, "passed": not not_completed,
                         "state_id": state, "directory": f"episodes/{spec.id}"})
        header = {"suite": suite.id, "identity": sources, "cases": records}
        request_id = canonical_digest(header)
        write_json(run / "request.json", {**header, "request_id": request_id})
        write_json(run / "summary.json", {"suite_id": suite.id, "policy_id": policy, "request_id": request_id,
                                           "rows": rows, "incomplete": []})
    return roots


def test_pair_reports_real_duration_events_safety_and_verdict_differences(tmp_path):
    from scripts.compare_challenge import compare

    joint, sequential = _sealed_pair(tmp_path)
    report = compare(joint, sequential)
    assert len(report["cases"]) == 5
    data = next(case for case in report["cases"] if case["id"] == "H08-coverage-recovery")
    assert data["joint"]["duration_s"] == 11.25
    assert data["sequential"]["duration_s"] == 12.75
    assert data["joint"]["minimum_static_margin_m"] == pytest.approx(.012)
    assert data["joint"]["minimum_dynamic_margin_m"] > 0
    assert data["joint"]["actor_events"][0]["time_s"] == 2.
    assert data["sequential"]["actor_events"][0]["time_s"] == 3.
    assert data["joint"]["verdict"]["passed"] is True
    assert data["sequential"]["verdict"]["outcome"] == "TIMEOUT"
    assert data["sequential"]["verdict"]["assertions"][0]["status"] == "FAIL"
    assert data["joint_minus_sequential"]["duration_s"] == -1.5
    assert data["joint_minus_sequential"]["repeat_area_m2"] == pytest.approx(-.03)


def test_pair_refuses_mismatched_reference_even_with_valid_artifact_seal(tmp_path):
    from scripts.compare_challenge import compare

    joint, sequential = _sealed_pair(tmp_path)
    row = read_json(sequential / "request.json")["cases"][0]
    episode = sequential / "episodes" / row["id"]
    path = episode / "verdict.json"
    verdict = read_json(path)
    verdict["metrics"]["reference_id"] = "9" * 64
    write_json(path, verdict)
    (episode / "manifest.json").unlink()
    seal(episode, row["request_id"])
    with pytest.raises(ValueError, match="reference"):
        compare(joint, sequential)


def test_pair_keeps_sealed_failure_when_policy_did_not_produce_measurements(tmp_path):
    from scripts.compare_challenge import compare

    joint, sequential = _sealed_pair(tmp_path)
    row = read_json(sequential / "request.json")["cases"][0]
    episode = sequential / "episodes" / row["id"]
    for name in ("trace.json", "trace.npz", "actor-events.json", "hero-stage.json",
                 "observation-action-log.json", "manifest.json"):
        (episode / name).unlink()
    write_json(episode / "verdict.json", {"outcome": "CRASH", "passed": False, "metrics": None,
                                          "reason": "worker exited", "assertions": []})
    seal(episode, row["request_id"])
    summary = read_json(sequential / "summary.json")
    summary["rows"][0].update(outcome="CRASH", passed=False, state_id=None)
    write_json(sequential / "summary.json", summary)

    data = compare(joint, sequential)["cases"][0]
    assert data["comparison_ready"] is False
    assert data["joint_minus_sequential"] is None
    assert data["sequential"]["duration_s"] is None
    assert data["sequential"]["verdict"]["reason"] == "worker exited"
    assert data["joint"]["verdict"]["passed"] is True
