from pathlib import Path

import numpy as np

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.contracts_v2 import WORLD_HZ
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.irregular_routes import _boundary
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.cases.schema_v2 import parse_hero_spec


def test_two_perimeter_laps_close_and_reach_each_side_at_certified_clearance():
    from mower_pov.cases.efficient_edges import plan_edges

    spec = parse_hero_spec(read_json(Path("scenarios/hero-video-v1/U04-product-mission.json")))
    regions = resolve_regions(lawn_spec(spec))
    grid = build_target_grid(regions, .01)
    previous = grid.target_mask & (grid.y_m[:, None] > -.65) & (grid.y_m[:, None] < .75)
    start = (1.30, .03, np.pi / 2)
    inner, outer = plan_edges(spec, start, grid, previous)
    cut = previous.copy()
    for route, prefix in ((inner, "efficient-inner-"), (outer, "efficient-outer-")):
        assert all(leg.label.startswith(prefix) for leg in route)
        assert all(not leg.blade_command for leg in route if leg.label.startswith(prefix + "entry"))
        assert sum(leg.blade_command and leg.label.startswith(prefix + "edge-") for leg in route) >= 8
        trace = primitive_trace(start, route, spec.robot)
        certificate = minimum_clearance(trace.xy, trace.yaw, trace.time_s, regions,
                                        spec.robot, spec.clearance_m, trace.cut_enabled)
        assert certificate.safe
        pieces = [leg for leg in trace.segments if leg.label.startswith(prefix)
                  and not leg.label.startswith(prefix + "entry")]
        begin, end = (round(t * WORLD_HZ) for t in (pieces[0].start_s, pieces[-1].end_s))
        assert np.allclose(trace.xy[begin], trace.xy[end], atol=1e-7)
        assert np.isclose(trace.yaw[end] - trace.yaw[begin], 2 * np.pi, atol=1e-7)
        assert np.all(trace.cut_enabled[begin:end])
        swept = swept_target_mask(trace, grid, spec.robot.blade_radius_m)
        assert np.count_nonzero(swept & ~cut) > 4000
        cut |= swept
        start = (*trace.xy[end], trace.yaw[end])

    _, _, normals, offsets = _boundary(regions)
    insets = (trace.xy[begin:end] @ normals.T - offsets).min(axis=0)
    assert np.all(insets < .285)
    assert np.all(insets[[0, 5]] < .252)
    assert start[1] > 1.05
    assert abs(np.sin(start[2])) < 1e-8 and np.cos(start[2]) < 0
