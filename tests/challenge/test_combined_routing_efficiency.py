from pathlib import Path

import pytest

from mower_pov.cases.combined_course import plan_combined
from mower_pov.cases.hero import run_hero
from mower_pov.cases.schema_v2 import load_hero_spec


CASE = Path(__file__).resolve().parents[2] / "scenarios/hero-video-v1/H08-coverage-recovery.json"


def _cut_lanes(plan):
    return [segment for segment in plan.motion.segments if segment.kind == "line"
            and segment.label.startswith("lane-")]


def test_joint_order_shortens_h08_replay_with_the_same_lanes_and_actor_events():
    spec = load_hero_spec(CASE)
    sequential_plan = plan_combined(spec, "sequential")
    joint_plan = plan_combined(spec, "joint")
    sequential_lanes, joint_lanes = map(_cut_lanes, (sequential_plan, joint_plan))
    assert joint_lanes[:5] == sequential_lanes[:5]
    assert sorted(lane.label for lane in joint_lanes) == sorted(lane.label for lane in sequential_lanes)
    assert len(joint_lanes) == joint_plan.considered == sequential_plan.considered
    assert joint_plan.motion.time_s[-1] < sequential_plan.motion.time_s[-1]

    sequential = run_hero(spec, "sequential")
    joint = run_hero(spec, "joint")
    assert joint.verdict.passed and sequential.verdict.passed
    assert joint.replay.events == sequential.replay.events
    assert {event.event_id for event in joint.replay.events if event.kind == "triggered"} == {"roll-one", "roll-two"}
    assert joint.trace.trajectory.time_s[-1] < sequential.trace.trajectory.time_s[-1] - .5
    assert joint.verdict.metrics.target_id == sequential.verdict.metrics.target_id
    assert joint.verdict.metrics.reference_id == sequential.verdict.metrics.reference_id
    assert joint.verdict.metrics.target_cut_area_m2 == pytest.approx(sequential.verdict.metrics.target_cut_area_m2,
                                                                    abs=.001)
