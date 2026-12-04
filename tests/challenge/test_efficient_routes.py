from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.cases.schema_v2 import parse_hero_spec


@pytest.fixture(scope="module")
def product():
    return parse_hero_spec(read_json(Path("scenarios/hero-video-v1/U04-product-mission.json")))


@pytest.fixture(scope="module")
def sweep(product):
    from mower_pov.cases.efficient_routes import plan_sweep

    legs, metadata = plan_sweep(product)
    return legs, primitive_trace(product.initial_pose, legs, product.robot), metadata


def test_first_cut_starts_at_the_dock_aligned_lawn_entry(product, sweep):
    _, motion, _ = sweep
    first = np.flatnonzero(motion.cut_enabled)[0]
    assert -2.616 <= motion.xy[first, 0] <= -2.610
    assert motion.xy[first, 1] == pytest.approx(-.78)
    assert motion.time_s[first] < 15.
    result = minimum_clearance(motion.xy[first:], motion.yaw[first:], motion.time_s[first:],
                               resolve_regions(lawn_spec(product)), product.robot,
                               product.clearance_m, motion.cut_enabled[first:])
    assert result.safe, result


def test_sweep_progresses_in_parallel_lanes_with_short_transfers(product, sweep):
    legs, motion, metadata = sweep
    rows = [leg for leg in legs if leg.kind == "line" and leg.label.startswith("sweep-row-")]
    assert len(rows) >= 9
    first_rows = [phase for phase in motion.segments if phase.label.startswith("sweep-row-")][:4]
    first_tick = np.searchsorted(motion.time_s, first_rows[0].start_s)
    fourth_end = np.searchsorted(motion.time_s, first_rows[-1].end_s)
    assert np.linalg.norm(np.diff(motion.xy[first_tick:fourth_end + 1], axis=0), axis=1).sum() > 8.
    headings = [motion.yaw[np.searchsorted(motion.time_s, phase.start_s)] for phase in first_rows]
    assert np.allclose(np.cos(headings), (1., -1., 1., -1.))
    assert metadata["row_pairs_adjacent"] >= 5
    assert metadata["sweep_transfer_distance_m"] < 13.
    grid = build_target_grid(resolve_regions(product), .01)
    cut = swept_target_mask(motion, grid, product.robot.blade_radius_m)
    assert cut.sum() / grid.target_mask.sum() > .53


def test_sweep_plan_is_independent_of_actor_tracks_and_triggers(product, sweep):
    from mower_pov.cases.efficient_routes import plan_sweep

    observed_geometry = tuple(region for region in product.regions if region.kind != "trigger")
    quiet = replace(product, actors=(), events=(), regions=observed_geometry)
    assert plan_sweep(quiet) == (sweep[0], sweep[2])


def test_adjacent_rows_use_continuous_cutting_turns_where_the_footprint_fits(sweep):
    legs, motion, _ = sweep
    arcs = [leg for leg in legs if leg.kind == "arc" and leg.label.startswith("sweep-turn")]
    assert len(arcs) >= 7
    assert all(leg.blade_command for leg in arcs)
    assert motion.time_s[-1] < 230.
