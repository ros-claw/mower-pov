from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases import hero
from mower_pov.cases.hero import run_hero
from mower_pov.cases.hero_motion import primitive_trace, Segment
from mower_pov.cases.schema_v2 import load_hero_spec
from mower_pov.policies.edge_coverage import NoHeroPlan, _corner_candidates

ROOT = Path(__file__).resolve().parents[2] / "scenarios/hero-video-v1"


def test_independent_second_pass_adds_cut_in_fixed_corner_roi():
    spec = load_hero_spec(ROOT / "H02-inner-90.json")
    run = run_hero(spec)
    assert run.verdict.passed
    assert run.verdict.metrics.target_fraction_cut >= .98
    assert 0. < run.verdict.corner_first_pass_fraction < .90
    assert run.verdict.corner_added_area_m2 > .01
    assert run.verdict.metrics.target_id == run.reference.target_id


def test_reverse_segments_use_signed_wheels_and_disengage_cutting():
    motion = primitive_trace((0.,0.,0.), (
        Segment("line", .3, .2, True, "mow"),
        Segment("reverse", .3, .12, False, "back-off"),
    ))
    reverse = motion.v_mps < 0
    assert np.any(reverse)
    assert np.all(motion.rotor_fraction[reverse] < .28)
    assert np.all(motion.v_mps[reverse] >= -.12 - 1e-10)
    assert motion.xy[-1, 0] == pytest.approx(0.)


def test_route_search_includes_an_optional_short_reverse():
    spec = load_hero_spec(ROOT / "H02-inner-90.json")
    routes = list(_corner_candidates(spec))
    assert any(all(segment.kind != "reverse" for segment in route) for route in routes)
    assert any(any(segment.kind == "reverse" and not segment.blade_command and segment.speed_limit <= .12
                   for segment in route) for route in routes)


def test_same_corner_approach_is_rejected_with_two_solid_edges():
    spec = load_hero_spec(ROOT / "H02-inner-90.json")
    walls = replace(spec, regions=tuple(
        replace(region, kind="solid") if region.kind == "paving" else region
        for region in spec.regions
    ))
    with pytest.raises(NoHeroPlan):
        run_hero(walls)


def test_cut_state_judge_rejects_early_rendered_grass(monkeypatch):
    spec = load_hero_spec(ROOT / "H02-inner-90.json")
    original = hero.compute_cut_state

    def premature_cut(*args):
        cut = original(*args)
        return replace(cut, t_first_cut_s=np.where(np.isfinite(cut.t_first_cut_s), 0, np.inf),
                       root_first_cut_s=np.where(np.isfinite(cut.root_first_cut_s), 0, np.inf))

    monkeypatch.setattr(hero, "compute_cut_state", premature_cut)
    result = run_hero(spec)
    assert not result.verdict.passed
    for name in ("cut_state_causal_prefixes", "grass_root_timestamps_have_active_contact"):
        assert any(check.name == name and check.status == "FAIL" for check in result.verdict.assertions)
