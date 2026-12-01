from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases import hero
from mower_pov.cases.hero import run_hero
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.regions import region_mask, resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec
from mower_pov.policies.edge_coverage import NoHeroPlan

ROOT = Path(__file__).resolve().parents[2] / "scenarios/hero-video-v1"


@pytest.fixture(scope="module")
def edge():
    return load_hero_spec(ROOT / "H01-edge-flush.json")


@pytest.fixture(scope="module")
def edge_run(edge):
    return run_hero(edge)


def test_flush_edgeband_is_cut_and_wheels_can_enter_paving(edge, edge_run):
    assert edge_run.verdict.passed
    assert edge_run.verdict.metrics.target_fraction_cut >= .98
    assert edge_run.verdict.metrics.largest_residual_m2 <= .01
    trajectory = edge_run.trace.trajectory
    contacts = edge_run.trace.cut_state.wheel_contact_xy_m.reshape(-1, 2)
    assert np.any(region_mask(resolve_regions(edge), contacts, "paving"))
    assert np.any(trajectory.wheel_speeds[:, 0] * trajectory.wheel_speeds[:, 1] < 0)


def test_same_edge_path_fails_against_a_solid_wall(edge, edge_run):
    wall = replace(edge, regions=tuple(
        replace(region, kind="solid") if region.kind == "paving" else region for region in edge.regions
    ))
    trace = edge_run.trace.trajectory
    clearance = minimum_clearance(trace.position_m[:, :2], trace.unwrapped_yaw, trace.time_s,
                                  resolve_regions(wall), wall.robot, wall.clearance_m, trace.blade_enabled)
    assert not clearance.safe
    with pytest.raises(NoHeroPlan):
        run_hero(wall)


def test_outer_corner_has_continuous_clearance_and_wall_residual():
    case = load_hero_spec(ROOT / "H03-outer-sweep.json")
    result = run_hero(case)
    assert result.verdict.passed
    assert result.verdict.clearance.lower_bound_m >= case.clearance_m
    assert result.verdict.metrics.proven_unreachable_area_m2 > 0
    assert result.verdict.metrics.target_fraction_cut < 1


def test_blade_off_outer_corner_fails_even_when_motion_is_clear(monkeypatch):
    case = load_hero_spec(ROOT / "H03-outer-sweep.json")
    original = hero.plan_edge_coverage

    def blade_off_plan(spec, regions, reference):
        plan = original(spec, regions, reference)
        segments = tuple(replace(segment, blade_command=False) for segment in plan.segments)
        return replace(plan, segments=segments, motion=primitive_trace(spec.initial_pose, segments, spec.robot))

    monkeypatch.setattr(hero, "plan_edge_coverage", blade_off_plan)
    result = run_hero(case)
    assert result.verdict.clearance.safe
    assert not result.verdict.passed
    assert any(check.name == "outer_corner_cuts_on_both_faces" and check.status == "FAIL"
               for check in result.verdict.assertions)


def test_outer_corner_works_with_unavailable_reference_witness():
    case = load_hero_spec(ROOT / "H03-outer-sweep.json")
    narrower = replace(case, regions=tuple(
        replace(region, polygon_xy_m=tuple((max(x, -.72), y) for x, y in region.polygon_xy_m))
        if region.kind == "drivable" else region for region in case.regions
    ))
    result = run_hero(narrower)
    assert result.verdict.passed
    assert result.reference.witness_digests == ()
    assert result.verdict.metrics.unknown_area_m2 > 0
