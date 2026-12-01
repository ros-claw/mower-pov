from dataclasses import replace

import numpy as np
import pytest

from mower_pov.cases.coverage_v2 import TargetGrid, convergence_report, evaluate_coverage, swept_target_mask
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import resolve_regions

from test_target_identity import _rectangle, _spec, _trajectory


def test_witness_miss_and_proven_unreachable_are_distinct():
    spec = replace(_spec(_rectangle("wall", "solid", -1., -1., 1., 0.)), initial_pose=(.16, .30, 0.))
    regions = resolve_regions(spec)
    xy = regions.initial_pose[:2]
    witness = _trajectory([xy, xy])
    reference = build_reference(spec, regions, (witness,))
    measured = evaluate_coverage(spec, witness, reference)

    # 0.21 m inscribed chassis disk plus 0.035 m stand-off minus the 0.14 m cutter.
    # At a 1 cm grid, all 10 rows y=0.005 through y=0.095 are strictly inside.
    assert reference.proven_unreachable_mask[:10].all()
    assert not reference.proven_unreachable_mask[10:].any()
    assert reference.unknown_mask[12:, -1].all()
    assert measured.proven_unreachable_area_m2 == pytest.approx(.060)
    assert measured.unknown_area_m2 > .10
    assert (measured.reference_area_m2 + measured.proven_unreachable_area_m2 + measured.unknown_area_m2
            == pytest.approx(measured.target_area_m2))


def test_reference_rejects_uncertified_clearance_and_displacement_inconsistent_with_rates():
    spec = _spec()
    regions = resolve_regions(spec)
    inconsistent = _trajectory([(.16, .20), (.26, .20)])
    with pytest.raises(ValueError, match="rates"):
        build_reference(spec, regions, (inconsistent,))

    blocked = _spec(_rectangle("wall", "solid", -1., -1., 1., 0.))
    regions = resolve_regions(blocked)
    xy = regions.initial_pose[:2]
    with pytest.raises(ValueError, match="clearance"):
        build_reference(blocked, regions, (_trajectory([xy, xy]),))


def test_reference_rejects_slow_sideways_drift_and_enabled_reverse():
    spec = _spec()
    regions = resolve_regions(spec)
    drift = _trajectory([(.16, .20), (.16, .2005)])
    with pytest.raises(ValueError, match="differential-drive"):
        build_reference(spec, regions, (drift,))

    v = np.array([0., -.10, 0.])
    reverse = replace(_trajectory([(.16, .20), (.11, .20), (.06, .20)]),
                      v_mps=v, wheel_speeds=np.column_stack((v, v)))
    with pytest.raises(ValueError, match="reverse"):
        build_reference(spec, regions, (reverse,))


def test_actual_disc_sweep_and_repeat_area_converge_at_10_5_and_2_mm():
    spec = _spec(transform=(.037, .061, .23))
    regions = resolve_regions(spec)
    x, y, yaw = regions.initial_pose
    xy = np.array([x, y])
    end = xy + .28 * np.array([np.cos(yaw), np.sin(yaw)])
    witness = _trajectory([xy, xy], yaw=yaw)
    twice = _trajectory([xy, end, end, end, xy], yaw=yaw, enabled=[True, True, False, True, True])
    report = convergence_report(spec, twice, regions, (witness,))
    expected_area = np.pi * .14**2 + .28 * .28

    assert report["status"] == "STABLE"
    assert [level["resolution_m"] for level in report["levels"]] == [.010, .005, .002]
    assert len({level["target_id"] for level in report["levels"]}) == 1
    for level in report["levels"]:
        assert level["target_area_m2"] == pytest.approx(.24, abs=.002)
        assert level["target_cut_area_m2"] == pytest.approx(expected_area, abs=.002)
        assert level["repeat_area_m2"] == level["target_cut_area_m2"]

    reference = build_reference(spec, regions, (witness,))
    continuous = _trajectory([xy, end, end], yaw=yaw)
    assert evaluate_coverage(spec, continuous, reference).repeat_area_m2 == 0.


def test_contact_only_at_terminal_sample_requires_terminal_blade_activation():
    grid = TargetGrid(.01, np.array([.25]), np.array([0.]), np.ones((1, 1), bool), "terminal")
    positions = [(0., 0.), (.125, 0.)]
    off = _trajectory(positions, enabled=[True, False])
    on = _trajectory(positions, enabled=[False, True])

    assert not swept_target_mask(off, grid, .125).any()
    assert swept_target_mask(on, grid, .125).all()


def test_small_area_discrepancy_can_mask_large_coverage_percentage_change():
    spec = _spec()
    spec = replace(spec, regions=tuple(
        _rectangle("task", "target", 0., 0., .03, .03) if region.kind == "target" else region
        for region in spec.regions
    ))
    pose = (-.1325, .015)
    report = convergence_report(spec, _trajectory([pose, pose]), resolve_regions(spec), ())
    assert report["last_step_area_change_m2"]["target_cut_area_m2"] < .001
    assert report["last_step_coverage_change_pp"]["target_fraction_cut"] > .5
    assert report["status"] == "UNSTABLE"


def test_largest_residual_reports_one_contiguous_uncut_patch():
    spec = _spec()
    regions = resolve_regions(spec)
    reference = build_reference(spec, regions, ())
    sweep = _trajectory([(.30, -.1), (.30, .50)], yaw=np.pi / 2)
    result = evaluate_coverage(spec, sweep, reference)

    assert result.target_cut_area_m2 == pytest.approx(.112)
    assert result.largest_residual_m2 == pytest.approx(.064)
