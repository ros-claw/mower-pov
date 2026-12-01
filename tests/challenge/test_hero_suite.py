from pathlib import Path

from mower_pov.cases.hero import run_hero
from mower_pov.cases.runner import load_suite, validate_suite
from mower_pov.cases.schema_v2 import load_hero_spec

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"


def test_narrow_variant_records_checked_approach_as_safe_rejection():
    spec = load_hero_spec(SCENARIOS / "hero-regression-v1/H05-gap-rejection.json")
    episode = run_hero(spec)
    assert episode.verdict.outcome == "SAFE_REJECTION"
    assert episode.verdict.passed
    assert episode.trace.trajectory is not None
    assert episode.verdict.clearance.safe
    assert episode.plan.certificate.deficit_m > 0


def test_regression_has_five_distinct_configs_per_chapter():
    suite = load_suite(SCENARIOS / "suites/hero-regression-v1.json")
    cases = validate_suite(suite)
    assert len(cases) == len({case.id for case in cases}) == 40
    assert [sum(case.id.startswith(f"H{chapter:02d}-") for case in cases)
            for chapter in range(1, 9)] == [5] * 8


def test_separate_toy_does_not_redefine_the_raised_bed_faces():
    spec = load_hero_spec(SCENARIOS / "hero-regression-v1/H03-toy-by-corner.json")
    episode = run_hero(spec)
    assert episode.verdict.passed
    assert episode.verdict.clearance.safe
    assert episode.verdict.outside_before_turn_m2 > 0.
    assert episode.verdict.outside_after_turn_m2 > 0.
