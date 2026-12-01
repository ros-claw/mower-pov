from dataclasses import replace

import numpy as np
import pytest

from mower_pov.cases.contracts import RobotSpec
from mower_pov.cases.contracts_v2 import HeroSpec, RegionShape
from mower_pov.cases.coverage_v2 import evaluate_coverage
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import resolve_regions
from mower_pov.contracts import Trajectory


def _rectangle(name, kind, x0, y0, x1, y1):
    return RegionShape(name, kind, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _spec(*extras, transform=(0., 0., 0.)):
    return HeroSpec(version=2, id="coverage-fixture", seed=1, mode="offline_plan_replay",
                    observation="known_static_geometry", robot=RobotSpec(.50, .42, .32, .14, .30, .35, .80, 1.20),
                    regions=(_rectangle("yard", "drivable", -2., -2., 2., 2.),
                             _rectangle("lawn", "grass", 0., 0., .60, .40),
                             _rectangle("roi", "target", 0., 0., .60, .40), *extras),
                    transform=transform, clearance_m=.035, initial_pose=(.16, .20, 0.), task="edge",
                    duration_s=10, min_coverage=.98, max_residual_m2=.01)


def _trajectory(positions, *, times=None, yaw=0., enabled=None):
    positions = np.asarray(positions, dtype=float)
    n = len(positions)
    t = np.arange(n, dtype=float) if times is None else np.asarray(times, dtype=float)
    blade = np.ones(n, dtype=bool) if enabled is None else np.asarray(enabled, dtype=bool)
    heading = np.full(n, yaw)
    rotation = np.array(((np.cos(yaw), -np.sin(yaw), 0.), (np.sin(yaw), np.cos(yaw), 0.), (0., 0., 1.)))
    return Trajectory(t, np.column_stack((positions, np.zeros(n))), np.repeat(rotation[None], n, axis=0),
                      heading, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, 2)), blade)


def test_uncut_grass_stays_in_fixed_denominator_with_paving_cutout():
    spec = _spec(_rectangle("paving", "paving", .40, .20, .60, .40))
    regions = resolve_regions(spec)
    xy = regions.initial_pose[:2]
    parked = _trajectory([xy, xy])
    reference = build_reference(spec, regions, (parked,))
    off = evaluate_coverage(spec, replace(parked, blade_enabled=np.zeros(2, bool)), reference)
    on = evaluate_coverage(spec, parked, reference)

    assert off.target_id == on.target_id == reference.target_id
    assert off.reference_id == on.reference_id == reference.reference_id
    assert off.target_area_m2 == on.target_area_m2 == pytest.approx(.20)
    assert off.target_fraction_cut == 0.
    assert on.target_fraction_cut == pytest.approx(np.pi * .14**2 / .20, abs=.003)
    assert on.reference_fraction_cut == 1.
    assert on.largest_residual_m2 == pytest.approx(.20 - on.target_cut_area_m2)


def test_reference_hash_changes_with_witness_time_and_cannot_follow_an_episode():
    spec = _spec()
    regions = resolve_regions(spec)
    xy = regions.initial_pose[:2]
    short = _trajectory([xy, xy], times=[0., 1.])
    long = _trajectory([xy, xy], times=[0., 2.])
    reference = build_reference(spec, regions, (short,))
    different = build_reference(spec, regions, (long,))

    measured = evaluate_coverage(spec, long, reference)
    assert measured.reference_id == reference.reference_id != different.reference_id
    assert measured.target_id == reference.target_id == different.target_id
    assert np.array_equal(reference.achievable_mask, different.achievable_mask)
    with pytest.raises(ValueError):
        reference.grid.target_mask.setflags(write=True)
