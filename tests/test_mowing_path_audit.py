import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_path_audit_separates_cutting_translation_from_stationary_rotation():
    from audit_mowing_path import audit_interval

    trace = SimpleNamespace(
        time_s=np.array([0., 1., 2., 3., 4.]),
        position_m=np.array([[0., 0.], [1., 0.], [1., 0.], [1., 1.], [1., 1.]]),
        unwrapped_yaw=np.array([0., 0., np.pi / 2, np.pi / 2, np.pi / 2]),
        blade_enabled=np.array([True, False, False, False, False]),
    )
    stats = audit_interval(trace, 0., 4.)
    assert stats["travel_m"] == pytest.approx(2.)
    assert stats["blade_off_travel_m"] == pytest.approx(1.)
    assert stats["in_place_turn_deg"] == pytest.approx(90.)
    assert stats["in_place_turn_s"] == pytest.approx(1.)
    assert stats["still_s"] == pytest.approx(1.)
    assert audit_interval(trace, 2., 3.)["blade_off_travel_m"] == pytest.approx(1.)
