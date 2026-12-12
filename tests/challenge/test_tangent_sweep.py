import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.contracts_v2 import BASE_ROBOT
from mower_pov.cases.coverage_v2 import build_target_grid
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.product_dock import dock_measurement
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec, normalize_hero_spec, parse_hero_spec
from mower_pov.cases.yard_navigation import occupied_disc

CASE = Path("scenarios/hero-video-v1/U10-morning-yard.json")


def test_planner_selection_preserves_previous_identity_and_target():
    data = json.loads(CASE.read_text())
    spec = parse_hero_spec(data)
    assert spec.planner == "tangent-sweep-v1"
    assert spec.robot == BASE_ROBOT
    grid = build_target_grid(resolve_regions(spec), .01)
    assert grid.target_id == "0a28de381a901d1b93ef99756ccf816c8e08a52fcf194c3428fb290da60aaf02"
    assert grid.target_mask.sum() == 145920
    assert normalize_hero_spec(spec) != normalize_hero_spec(replace(spec, planner=None))
    del data["planner"]
    assert "planner" not in json.loads(normalize_hero_spec(parse_hero_spec(data)))
    with pytest.raises(ValueError):
        parse_hero_spec(dict(data, planner="unknown"))
    with pytest.raises(ValueError):
        parse_hero_spec(dict(data, planner="tangent-sweep-v1", task="yard-product"))


def test_tangent_sweep_and_return():
    from mower_pov.cases.tangent_sweep import plan_tangent_sweep, plan_tangent_finish

    base = load_hero_spec(CASE)
    shape = occupied_disc("vision-estimated-toy", (1.789, .098), .237)
    spec = replace(base, regions=(*base.regions, shape))
    legs, info = plan_tangent_sweep(spec)
    assert info["in_place_yaw_rad"] < 15.
    assert not any(leg.kind == "pivot" and leg.blade_command for leg in legs)
    sweep = primitive_trace(spec.initial_pose, legs, spec.robot)
    grid = build_target_grid(resolve_regions(base), .01)
    deficit = (grid.x_m < -1.28) & (grid.x_m > -2.45) & (abs(grid.y_m[:, None] - .048) < .14)
    pose = (*sweep.xy[-1], sweep.yaw[-1])
    repair, planter, inner, outer, dock = plan_tangent_finish(spec, pose, grid, grid.target_mask & ~deficit)
    assert repair and planter and outer
    assert not any(leg.kind in {"reverse", "pivot"} for leg in dock)
    motion = primitive_trace(pose, (*repair, *planter, *inner, *outer, *dock), spec.robot)
    assert dock_measurement(spec, motion)["contact"]
    assert sum(leg.amount for leg in dock if leg.kind == "line") < 1.4


def test_recovery_route_is_chosen_from_the_live_cut_mask():
    from mower_pov.cases.tangent_sweep import plan_tangent_finish

    base = load_hero_spec(CASE)
    spec = replace(base, regions=(*base.regions, occupied_disc("vision-estimated-toy", (1.789, .098), .237)))
    grid = build_target_grid(resolve_regions(base), .01)
    no_gap = grid.target_mask.copy()
    no_gap[:, grid.x_m > -1.30] = False
    pose = (-1.50, .324, 0.)
    repair, planter, _, _, _ = plan_tangent_finish(spec, pose, grid, no_gap)
    assert not repair
    assert not any(part.label.startswith("precision-recovery-") for part in planter)

    gap = (abs(grid.y_m[:, None] - .048) < .13) & (grid.x_m < -1.45) & (grid.x_m > -2.35)
    repair, *_ = plan_tangent_finish(spec, pose, grid, no_gap & ~gap)
    assert any(part.blade_command and part.label == "precision-recovery-cut" for part in repair)
    assert any(not part.blade_command and part.label == "precision-recovery-crossing" for part in repair)


def test_numeric_identity_tracks_tangent_planner_edits(monkeypatch):
    from mower_pov.cases.resolve import source_digest

    original = Path.read_bytes
    before = source_digest("hero")

    def edited(path):
        data = original(path)
        return data + b"\n# edited planner\n" if path.name == "tangent_sweep.py" else data

    monkeypatch.setattr(Path, "read_bytes", edited)
    source_digest.cache_clear()
    try:
        assert source_digest("hero") != before
    finally:
        source_digest.cache_clear()


def test_inner_lap_estimate_excludes_already_cut_cells():
    from mower_pov.cases.tangent_sweep import assess_inner_lap

    spec = load_hero_spec(CASE)
    grid = build_target_grid(resolve_regions(spec), .01)
    assessment = assess_inner_lap(spec, grid, grid.target_mask)
    assert assessment["new_cut_m2"] == 0.
    assert assessment["already_cut_m2"] > 2.
    assert assessment["lap_only_s"] > 35.
