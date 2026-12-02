"""Safe mowing and a closed filleted contour on the eight-sided yard."""

from dataclasses import replace

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.contracts_v2 import BASE_ROBOT, HeroSpec, RegionShape
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.irregular_routes import boundary_edge_distances, edge_legs, interior_legs, recovery_legs
from mower_pov.cases.regions import resolve_regions


@pytest.fixture(scope="module")
def yard():
    turf = ((-2.9, -1.30), (1.85, -1.30), (2.55, -.95), (2.95, -.28),
            (2.95, .70), (2.15, 1.35), (-2.40, 1.35), (-2.90, .75))
    regions = tuple(RegionShape(kind, kind, turf) for kind in ("grass", "target", "drivable"))
    regions += (
        RegionShape("planter", "solid", ((-.98, -.10), (-.58, -.10), (-.58, .16), (-.98, .16))),
        RegionShape("toy", "solid", ((.90, -.57), (1.14, -.57), (1.14, -.34), (.90, -.34))),
    )
    spec = HeroSpec(2, "U03-irregular-trim", 1, "causal-current-truth", BASE_ROBOT, regions,
                    (0., 0., 0.), (-2., .88, 0.), "current_truth_geometry",
                    "enclosed", 420, .79, None, .035)
    resolved = resolve_regions(spec)
    return spec, resolved, build_target_grid(resolved, .01)


def _certify(motion, spec, regions):
    clearance = minimum_clearance(motion.xy, motion.yaw, motion.time_s, regions,
                                  spec.robot, spec.clearance_m, motion.cut_enabled)
    assert clearance.safe, clearance


@pytest.fixture(scope="module")
def primary(yard):
    spec, _, _ = yard
    return primitive_trace(spec.initial_pose, interior_legs(spec), spec.robot)


def _finish(motion):
    return (*motion.xy[-1], motion.yaw[-1])


def test_work_rows_leave_the_irregular_trim_band(yard, primary):
    spec, regions, grid = yard
    _certify(primary, spec, regions)
    cut = swept_target_mask(primary, grid, spec.robot.blade_radius_m)
    distances = boundary_edge_distances(regions, grid)
    assert distances.shape == (8, *grid.target_mask.shape)
    assert not np.any(cut & (distances.min(axis=0) < .30))
    assert cut.sum() * grid.resolution_m**2 > 8.5
    for label, y in (("interior-dog-row", .88), ("interior-hedgehog-row", -.82)):
        leg, = (record for record in primary.segments if record.label == label)
        first, last = np.rint(np.array([leg.start_s, leg.end_s]) * 240).astype(int)
        assert abs(primary.xy[last, 0] - primary.xy[first, 0]) > 4.
        assert primary.xy[first, 1] == pytest.approx(y)


def test_both_measured_actor_holes_are_repaired_before_trimming(yard, primary):
    spec, regions, grid = yard
    xx, yy = np.meshgrid(grid.x_m, grid.y_m)
    holes = {}
    for actor, affected in (("dog", xx > .3), ("hedgehog", xx < -.3)):
        row, = (item for item in primary.segments if item.label == f"interior-{actor}-row")
        samples = (primary.time_s >= row.start_s) & (primary.time_s <= row.end_s)
        disks = replace(primary, rotor_fraction=primary.rotor_fraction * samples)
        holes[actor] = swept_target_mask(disks, grid, .14) & affected
    patch = primitive_trace(_finish(primary), recovery_legs(spec, _finish(primary), grid, holes), spec.robot)
    _certify(patch, spec, regions)
    repaired = swept_target_mask(patch, grid, spec.robot.blade_radius_m)
    for mask in holes.values():
        assert np.any(mask) and np.all(repaired[mask])


def test_final_loop_is_safe_closed_and_lifts_coverage_above_old_footprint(yard, primary):
    spec, regions, grid = yard
    start = _finish(primary)
    motion = primitive_trace(start, edge_legs(spec, start), spec.robot)
    _certify(motion, spec, regions)
    loop = [leg for leg in motion.segments if leg.label.startswith("trim-") and not leg.label.startswith("trim-entry")]
    assert sum(leg.kind == "arc" for leg in loop) == 8
    first, last = np.rint(np.array([loop[0].start_s, loop[-1].end_s]) * 240).astype(int)
    assert np.allclose(motion.xy[first], motion.xy[last], atol=1e-8)
    assert motion.yaw[last] - motion.yaw[first] == pytest.approx(2 * np.pi)
    assert motion.cut_enabled[first:last].all()
    cut = (swept_target_mask(primary, grid, .14) | swept_target_mask(motion, grid, .14))
    assert cut.sum() / grid.target_mask.sum() > .79
