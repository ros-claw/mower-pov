"""The continuous course makes persistent grass and physical clearance observable."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.continuous_layout import opening_legs
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.regions import grass_mask, region_mask, resolve_regions
from mower_pov.cases.schema_v2 import load_hero_spec


@pytest.fixture(scope="module")
def opening():
    scenario = Path(__file__).resolve().parents[2] / "scenarios/hero-video-v1/U01-continuous-lawn.json"
    spec = load_hero_spec(scenario)
    return spec, resolve_regions(spec), primitive_trace(spec.initial_pose, opening_legs(spec), spec.robot)


def test_adjacent_pass_faces_short_and_uncut_grass_at_the_flush_patio(opening):
    spec, regions, motion = opening
    assert region_mask(regions, [[0., -.02]], "paving").item()
    assert grass_mask(regions, [[0., .02]]).item()
    apron = (motion.xy[:, 0] > 1.8) & (np.abs(motion.omega_radps) > .1)
    assert np.any(apron & region_mask(regions, motion.xy, "paving"))

    returning = np.flatnonzero((motion.xy[:, 0] < .85) & (motion.xy[:, 0] > .80)
                               & (motion.yaw > 3.) & (motion.v_mps > .2))[0]
    grid = build_target_grid(regions, .01)
    prefix = slice(returning + 1)
    visible_history = SimpleNamespace(position_m=motion.xy[prefix], blade_enabled=motion.cut_enabled[prefix])
    cut = swept_target_mask(visible_history, grid, spec.robot.blade_radius_m)
    col = np.searchsorted(grid.x_m, -.4)
    assert cut[np.searchsorted(grid.y_m, .10), col]
    assert not cut[np.searchsorted(grid.y_m, .37), col]


def test_hose_requires_a_detour_and_the_traversed_aisle_has_real_clearance(opening):
    spec, regions, motion = opening
    direct = minimum_clearance([[-1.58, .28], [-2.35, .28]], [np.pi, np.pi], [0., 1.],
                               regions, spec.robot, spec.clearance_m)
    assert direct.violated and direct.object_id.startswith("hose-")
    actual = minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions,
                               spec.robot, spec.clearance_m, motion.cut_enabled)
    assert actual.safe, actual

    beds = {region.id: region.polygon_xy_m for region in regions.regions if region.kind == "solid"}
    west_face = max(x for x, _ in beds["brick-raised-planter-lawn"])
    east_face = min(x for x, _ in beds["brick-raised-planter-terrace"])
    assert east_face - west_face == pytest.approx(.54)
    throat = (np.abs(motion.xy[:, 0] - 2.64) < .01) & (np.abs(motion.xy[:, 1] - 1.26) < .01)
    assert np.any(throat & (motion.v_mps > .1) & (motion.v_mps <= .15) & ~motion.cut_enabled)
