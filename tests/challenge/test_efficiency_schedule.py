from pathlib import Path

import numpy as np

from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import Segment, primitive_trace
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


def test_covered_straight_switches_the_cutter_off_without_losing_area():
    from mower_pov.cases.efficient_product import _avoid_empty_blade_passes

    spec = load_hero_spec(Path("scenarios/hero-video-v1/U05-efficient-mission.json"))
    grid = build_target_grid(resolve_regions(spec), .01)
    start = (-2.30, -.78, 0.)
    legs = (Segment("line", .70, .30, True, "covered-strip"),
            Segment("line", .60, .30, True, "remaining-strip"))
    covered = swept_target_mask(primitive_trace(start, legs[:1], spec.robot), grid, spec.robot.blade_radius_m)
    revised, metres = _avoid_empty_blade_passes(spec, start, legs, covered, grid)

    assert metres == .70
    assert [leg.blade_command for leg in revised] == [False, True]
    original = swept_target_mask(primitive_trace(start, legs, spec.robot), grid, spec.robot.blade_radius_m)
    new = swept_target_mask(primitive_trace(start, revised, spec.robot), grid, spec.robot.blade_radius_m)
    np.testing.assert_array_equal(original | covered, new | covered)
