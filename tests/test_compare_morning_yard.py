"""Metrics that distinguish an actual route from a theoretical sweep."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_motion_sums_separate_blade_off_travel_from_stationary_pivots():
    from compare_morning_yard import motion_metrics

    tr = SimpleNamespace(
        position_m=np.array([[0, 0, 0], [1, 0, .1], [1, 0, .1], [1, 0, .1], [1, 2, 0]]),
        time_s=np.array([0., 1., 1.6, 2., 3.]),
        unwrapped_yaw=np.array([0., .5, 1., 1.00000002, 1.]),
        blade_enabled=np.array([False, False, False, True, False]),
    )
    measured = motion_metrics(tr)
    assert measured["travel_m"] == pytest.approx(3.)
    assert measured["blade_off_travel_m"] == pytest.approx(1.)
    assert measured["in_place_turn_s"] == pytest.approx(.6)
    assert measured["elapsed_s"] == pytest.approx(3.)


def test_comparison_rejects_a_changed_target_or_cutting_width():
    from compare_morning_yard import compare_metrics

    base = dict(conditions_id="fixed", target_id="lawn", blade_radius_m=.14, target_fraction_cut=.75, travel_m=30.,
                blade_off_travel_m=5., in_place_turn_s=1., elapsed_s=120.,
                target_cut_area_m2=10., repeat_area_m2=2.)
    for change in (dict(target_id="altered"), dict(blade_radius_m=.22), dict(conditions_id="different")):
        with pytest.raises(ValueError):
            compare_metrics(base, {**base, **change})
    delta = compare_metrics(base, {**base, "target_fraction_cut": .77, "travel_m": 29.})
    assert delta["coverage_percentage_points"] == pytest.approx(2)
    assert delta["travel_m"] == pytest.approx(-1)


def test_comparison_preserves_physics_and_actor_inputs():
    from compare_morning_yard import conditions_id
    import json

    root = Path(__file__).resolve().parents[1]
    old = json.loads((root/"benchmarks/morning-yard/U09-280-u08-planner.json").read_text())
    new = json.loads((root/"scenarios/hero-video-v1/U10-morning-yard.json").read_text())
    assert conditions_id(old) == conditions_id(new)
    for key in ("seed", "actors", "events", "observation", "constraints", "robot", "regions"):
        assert conditions_id({**old, key:None}) != conditions_id(new)
