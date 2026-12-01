from pathlib import Path

import numpy as np

from mower_pov.cases.hero import run_hero
from mower_pov.cases.runner import load_suite, validate_suite


ROOT = Path(__file__).resolve().parents[2]


def test_registered_lawn_finishes_one_uninterrupted_run_with_measured_recovery():
    suite = load_suite(ROOT/"scenarios/suites/continuous-lawn-v1.json")
    [spec] = validate_suite(suite)
    episode = run_hero(spec)

    assert episode.verdict.passed, episode.verdict.assertions
    assert episode.verdict.metrics.target_fraction_cut >= .98
    result = episode.continuous
    assert result["prefix_identical"] and result["actor_ledger_continuous"]
    assert result["recovery_added_area_m2"] > .02
    assert result["final_largest_residual_m2"] < result["primary_largest_residual_m2"]
    assert episode.replay.motion.time_s[-1] * 30 == episode.trace.config.frame_count
    np.testing.assert_array_equal(episode.trace.trajectory.time_s,
                                  np.arange(len(episode.trace.trajectory.time_s)) / 240)
