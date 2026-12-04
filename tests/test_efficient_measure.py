from pathlib import Path

import numpy as np
import pytest


def test_cut_yield_preserves_separate_stationary_area_and_full_travel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_efficient_product import cut_yield_windows

    # Progress from 0 to 1 m with the cutter on, stop and cut one cell, travel
    # 1 m with the cutter off, and travel a final 1.25 m with the cutter on.
    times = np.arange(6, dtype=float)
    distance = np.array([0., 1., 1., 2., 3., 3.25])
    active_grass = np.array([True, True, False, True, True])
    cuts = np.array([.25, .75, 1.5, 4.5])

    result = cut_yield_windows(times, distance, active_grass, cuts, .01, 1., .015)

    assert result["moving_first_cut_m2"] == pytest.approx(.03)
    assert result["stationary_first_cut_m2"] == pytest.approx(.01)
    assert result["zero_new_cut_active_grass_m"] == pytest.approx(1.)
    assert result["low_yield_active_grass_m"] == pytest.approx(1.)
    assert result["active_grass_m"] == pytest.approx(2.25)


def test_cut_yield_keeps_active_runs_separate_at_cutter_off_boundary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_efficient_product import cut_yield_windows

    times = np.arange(4, dtype=float)
    distance = np.array([0., .6, .8, 1.2])
    active_grass = np.array([True, False, True])

    result = cut_yield_windows(times, distance, active_grass, np.array([.5]), .04, 1., .02)

    assert result["active_grass_m"] == pytest.approx(1.)
    assert result["low_yield_active_grass_m"] == pytest.approx(.4)
    assert result["zero_new_cut_active_grass_m"] == pytest.approx(.4)


def test_repeated_centerline_requires_the_disc_to_leave_between_visits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_efficient_product import repeated_centerline_mask
    from mower_pov.cases.coverage_v2 import TargetGrid

    x = np.array([-.2, -.04, .04, .2, .04, -.04, -.2])
    times = np.arange(len(x), dtype=float)
    positions = np.column_stack((x, np.zeros_like(x)))
    grid = TargetGrid(.01, np.array([0.]), np.array([0.]), np.ones((1, 1), dtype=bool), "test")

    result = repeated_centerline_mask(times, positions, grid, np.array([[.375]]),
                                      np.ones(6, dtype=bool), .14)

    np.testing.assert_array_equal(result, [False, False, False, False, True, False])
