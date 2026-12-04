from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.irregular_routes import boundary_edge_distances
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema_v2 import parse_hero_spec
from mower_pov.cases.schema import read_json


@pytest.fixture(scope="module")
def product():
    base = parse_hero_spec(read_json(Path("scenarios/hero-video-v1/U03-irregular-trim.json")))
    return replace(base, id="U04-product", task="product", initial_pose=(-3.52,-.78,np.pi))


def _certify(spec, motion):
    regions = resolve_regions(spec)
    assert minimum_clearance(motion.xy,motion.yaw,motion.time_s,regions,
                             spec.robot,spec.clearance_m,motion.cut_enabled).safe


def _pose(trajectory, index=-1):
    return (*trajectory.xy[index], trajectory.yaw[index])


@pytest.fixture(scope="module")
def primary(product):
    from mower_pov.cases.product_routes import WORK_START, interior_legs, lawn_spec

    return primitive_trace(WORK_START,interior_legs(product),product.robot), lawn_spec(product)


def test_hedgehog_row_precedes_remaining_work_and_has_safe_alternate(product, primary):
    from mower_pov.cases.product_routes import alternate_legs

    motion, spec = primary
    leg, = (piece for piece in motion.segments if piece.label == "interior-hedgehog-row")
    assert leg.start_s < motion.time_s[-1]*.40
    end = _pose(motion,round(leg.end_s*240))
    stopped = (1.42,-.82,np.pi)
    retreat = alternate_legs(product,stopped,end)
    assert retreat[0].kind == "reverse"
    diverted = primitive_trace(stopped,retreat,product.robot)
    _certify(spec,diverted)
    assert not diverted.cut_enabled.any()
    assert np.allclose(diverted.xy[-1],end[:2])
    assert abs((diverted.yaw[-1]-end[2]+np.pi)%(2*np.pi)-np.pi) < 1e-8
    nearest = np.linalg.norm(diverted.xy - (.30,-.82), axis=1)
    assert nearest.min() >= 1.08


def test_inner_trim_adds_ground_before_a_closed_perimeter(product, primary):
    from mower_pov.cases.product_routes import edge_legs, inner_trim_legs

    motion, spec = primary
    regions = resolve_regions(spec)
    grid = build_target_grid(regions,.01)
    _certify(spec,motion)
    existing = swept_target_mask(motion,grid,.14)
    reserve = boundary_edge_distances(regions,grid).min(axis=0) < .30
    assert not np.any(existing & reserve)
    inner = primitive_trace(_pose(motion),inner_trim_legs(product,_pose(motion),grid,existing),product.robot)
    _certify(spec,inner)
    inner_cut = swept_target_mask(inner,grid,.14)
    assert not np.any(inner_cut & reserve)
    assert np.count_nonzero(inner_cut & ~existing) > 1500
    outer = primitive_trace(_pose(inner),edge_legs(product,_pose(inner)),product.robot)
    _certify(spec,outer)
    closed = [leg for leg in outer.segments if leg.label.startswith("trim-")
              and not leg.label.startswith("trim-entry")]
    assert sum(leg.kind=="arc" and "corner" in leg.label for leg in closed) == 8
    assert np.allclose(outer.xy[round(closed[0].start_s*240)],outer.xy[round(closed[-1].end_s*240)])
    final = existing | inner_cut | swept_target_mask(outer,grid,.14)
    assert final.sum()/grid.target_mask.sum() > .80


def test_long_sides_use_a_certified_tighter_straight(product):
    from mower_pov.cases.product_routes import edge_legs, lawn_spec

    start = (1.30,.03,np.pi/2)
    route = edge_legs(product,start)
    assert any(leg.label.endswith("-tight") for leg in route)
    trace = primitive_trace(start,route,product.robot)
    _certify(lawn_spec(product),trace)
    # The nominal outer lane is inset .283 m. Long straight sections
    # close to the lawn edge should enter the separately certified .253 m lane.
    assert trace.xy[:,1].min() < -1.04 or trace.xy[:,1].max() > 1.09


def test_recovery_stays_tangent_beside_the_toy(product, primary):
    from mower_pov.cases.product_routes import recovery_legs

    motion,spec = primary
    grid = build_target_grid(resolve_regions(spec),.01)
    row, = (leg for leg in motion.segments if leg.label=="interior-hedgehog-row")
    xx = np.broadcast_to(grid.x_m,grid.target_mask.shape)
    selected = (motion.time_s >= row.start_s) & (motion.time_s < row.end_s) & (motion.xy[:,0] < 1.40)
    pending = swept_target_mask(replace(motion,rotor_fraction=selected.astype(float)),grid,.14)
    assert np.any(pending & (xx > 1.40))
    pose = _pose(motion)
    patch = primitive_trace(pose,recovery_legs(product,pose,grid,pending),product.robot)
    _certify(spec,patch)
    assert np.all(swept_target_mask(patch,grid,.14)[pending])


def test_first_perimeter_is_a_separate_inner_lap(product):
    from mower_pov.cases.product_routes import edge_legs, inner_perimeter_legs, lawn_spec

    start = (1.30, .03, np.pi/2)
    spec = lawn_spec(product)
    regions = resolve_regions(spec)
    grid = build_target_grid(regions, .01)
    inner = primitive_trace(start, inner_perimeter_legs(product, start), product.robot)
    outer = primitive_trace(_pose(inner), edge_legs(product,_pose(inner)), product.robot)
    _certify(spec, inner)
    _certify(spec, outer)

    def lap(motion, close):
        first = next(leg for leg in motion.segments if leg.label.endswith("edge-06"))
        last = next(leg for leg in motion.segments if leg.label == close)
        a,b = (round(t*240) for t in (first.start_s,last.end_s))
        assert np.linalg.norm(motion.xy[a]-motion.xy[b]) < .002
        assert abs(abs(motion.yaw[b]-motion.yaw[a])-2*np.pi) < .002
        return motion.xy[a:b+1]

    inner_xy = lap(inner,"inner-perimeter-close")
    outer_xy = lap(outer,"trim-close")
    assert inner_xy[:, 1].max() < outer_xy[:, 1].max() - .10
    assert inner_xy[:, 1].min() > outer_xy[:, 1].min() + .10
    cut_in = swept_target_mask(inner,grid,.14)
    cut_out = swept_target_mask(outer,grid,.14)
    assert np.count_nonzero(cut_in & ~cut_out) > 3000
    assert np.count_nonzero(cut_out & ~cut_in) > 10000
