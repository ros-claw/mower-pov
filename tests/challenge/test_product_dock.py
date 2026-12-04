from pathlib import Path
from math import pi

import numpy as np

from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


_CASE = Path("scenarios/hero-video-v1/U04-product-mission.json")


def test_real_dock_departure_starts_still_backs_out_and_reaches_work():
    from mower_pov.cases.product_dock import WORK_START, departure_legs

    case = load_hero_spec(_CASE)
    motion = primitive_trace(resolve_regions(case).initial_pose, departure_legs(case), case.robot)
    assert list(s.label for s in motion.segments[:3]) == ["docked", "wake", "undock-reverse"]
    assert np.min(motion.v_mps) < -.08
    assert not np.any(motion.cut_enabled)
    assert np.allclose((*motion.xy[-1], motion.yaw[-1] % (2*pi)), WORK_START, atol=1e-10) or (
        np.allclose(motion.xy[-1], WORK_START[:2], atol=1e-10) and abs(np.sin(motion.yaw[-1])) < 1e-10
        and np.cos(motion.yaw[-1]) > .999999)


def test_dock_accepts_a_settled_forward_corridor_and_rejects_lateral_miss():
    from dataclasses import replace
    from mower_pov.cases.product_dock import dock_measurement, return_legs

    case = load_hero_spec(_CASE)
    start = (-1.6, 1.065, pi)
    motion = primitive_trace(start,return_legs(case,start),case.robot)
    report = dock_measurement(case,motion)
    assert report["contact"] and report["blade_fully_stopped_before_dock"]
    assert report["heading_error_deg"] < .01
    wrong = replace(motion,xy=motion.xy + (0., .055))
    assert not dock_measurement(case,wrong)["contact"]
