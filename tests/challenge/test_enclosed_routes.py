"""Infield work and the closing contour keep the entire chassis inside the turf."""

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.contracts_v2 import BASE_ROBOT, HeroSpec, RegionShape
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.enclosed_routes import (
    edge_legs,
    interior_legs,
    perimeter_band,
    recovery_legs,
)
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.regions import resolve_regions


def _rectangle(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


@pytest.fixture(scope="module")
def yard():
    turf = _rectangle(-2.4, -1.1, 2.4, 1.1)
    regions = tuple(RegionShape(kind, kind, turf) for kind in ("grass", "target", "drivable"))
    regions += (
        RegionShape("planter", "solid", _rectangle(-1.05, -.04, -.65, .28)),
        RegionShape("toy", "solid", _rectangle(.63, -.36, .96, -.14)),
    )
    spec = HeroSpec(2, "U02-test", 1, "causal-current-truth", BASE_ROBOT, regions,
                    (0., 0., 0.), (-1.9, .6, 0.), "current_truth_geometry",
                    "enclosed", 380, .60, None, .035)
    resolved = resolve_regions(spec)
    return spec, resolved, build_target_grid(resolved, .01)


def _certify(motion, spec, regions):
    clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions,
                                  spec.robot, spec.clearance_m, motion.cut_enabled)
    assert clearance.safe, clearance


def _end(motion):
    return (*motion.xy[-1], motion.yaw[-1])


def test_infield_leaves_registered_perimeter_uncut_and_detours_both_objects(yard):
    spec, regions, grid = yard
    segments = interior_legs(spec)
    assert segments[0].label == "interior-dog-row"
    assert segments[0].blade_command
    assert segments[0].amount == pytest.approx(3.8)
    motion = primitive_trace(spec.initial_pose, segments, spec.robot)
    _certify(motion, spec, regions)
    for y, blocker in ((.35, "planter"), (-.40, "toy")):
        direct = minimum_clearance([[-1.9, y], [1.9, y]], [0., 0.], [0., 1.],
                                   regions, spec.robot, spec.clearance_m)
        assert direct.violated and direct.object_id == blocker
    mask = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    assert not (mask & perimeter_band(spec, grid)).any()
    assert mask.sum() * grid.resolution_m ** 2 > 5.1


def test_recovery_restores_cells_in_a_partly_missed_row(yard):
    spec, regions, grid = yard
    motion = primitive_trace(spec.initial_pose, interior_legs(spec), spec.robot)
    first = primitive_trace(spec.initial_pose, interior_legs(spec)[:1], spec.robot)
    first_cut = swept_target_mask(first, grid, spec.robot.blade_radius_m)
    pending = first_cut & (grid.x_m > .25)
    legs = recovery_legs(spec, _end(motion), grid, pending)
    patch = primitive_trace(_end(motion), legs, spec.robot)
    _certify(patch, spec, regions)
    actual = swept_target_mask(patch, grid, spec.robot.blade_radius_m)
    assert (actual & pending).sum() == pending.sum()
    assert not np.any(actual & perimeter_band(spec, grid))
    assert not recovery_legs(spec, _end(motion), grid, np.zeros_like(pending))


def test_final_cutting_route_trims_all_four_faces_and_closes(yard):
    spec, regions, grid = yard
    start = (1.9, .60, 0.)
    motion = primitive_trace(start, edge_legs(spec, start), spec.robot)
    _certify(motion, spec, regions)
    trims = [leg for leg in motion.segments if leg.label.startswith("trim-")
             and not leg.label.startswith("trim-entry")]
    assert sum(leg.kind == "arc" for leg in trims) == 4
    a, b = np.rint(np.array([trims[0].start_s, trims[-1].end_s]) * 240).astype(int)
    assert np.allclose(motion.xy[a], motion.xy[b], atol=1e-9)
    assert motion.yaw[b] - motion.yaw[a] == pytest.approx(2 * np.pi)
    assert motion.cut_enabled[a:b].all()
    mask = swept_target_mask(motion, grid, spec.robot.blade_radius_m)
    for x, y in ((-2.2, 0.), (2.2, 0.), (0., -0.9), (0., .9)):
        r = abs(grid.y_m - y).argmin()
        c = abs(grid.x_m - x).argmin()
        assert perimeter_band(spec, grid)[r, c] and mask[r, c]
