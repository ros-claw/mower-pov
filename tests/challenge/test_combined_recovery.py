from pathlib import Path

import numpy as np

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.combined_course import combined_candidates, plan_combined
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec

CASE = Path(__file__).resolve().parents[2] / "scenarios/hero-video-v1/H08-coverage-recovery.json"


def test_combined_pair_uses_same_candidate_library_and_legal_connections():
    spec = load_hero_spec(CASE)
    regions = resolve_regions(spec)
    candidates = combined_candidates(spec)
    assert len(candidates) >= 8
    for policy in ("sequential", "joint"):
        plan = plan_combined(spec, policy)
        assert plan.considered == len(candidates)
        assert plan.motion.time_s[-1] <= spec.duration_s
        assert minimum_clearance(plan.motion.xy, plan.motion.yaw, plan.motion.time_s, regions,
                                 spec.robot, spec.clearance_m, plan.motion.cut_enabled).safe
        assert np.count_nonzero(plan.motion.cut_enabled) > 2400
