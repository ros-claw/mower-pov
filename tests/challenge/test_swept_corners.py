"""Analytic and independently sampled clearance fixtures."""

from math import atan2
from types import SimpleNamespace

import numpy as np
import pytest

from mower_pov.cases.contracts import RobotSpec


ROBOT = RobotSpec(.50, .42, .32, .14, .30, .35, .80, 1.20)
MARGIN = .035


def _geometry(*boxes, drive=(-4., -4., 4., 4.)):
    from mower_pov.cases.contracts_v2 import RegionShape
    from mower_pov.cases.regions import resolve_regions

    def shape(label, kind, box):
        x0, y0, x1, y1 = box
        return RegionShape(label, kind, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))

    spec = SimpleNamespace(
        transform=(0., 0., 0.), initial_pose=(0., 0., 0.),
        regions=(shape("drive", "drivable", drive),
                 shape("grass", "grass", (-2., 0., 2., 2.)),
                 shape("target", "target", (-2., 0., 2., .12)),
                 *(shape(label, kind, box) for label, kind, box in boxes)),
    )
    return resolve_regions(spec)


def _check(points, yaw, regions, enabled=None):
    from mower_pov.cases.boundary_geometry import minimum_clearance

    return minimum_clearance(points, yaw, np.arange(len(points), dtype=float), regions,
                             ROBOT, MARGIN, enabled=enabled)


def test_parallel_wall_clearance_equal_to_required_margin():
    wall = ("wall", "solid", (-2., -.75, 2., 0.))
    result = _check([(-1., .245), (1., .245)], [0., 0.], _geometry(wall))
    assert result.safe
    assert result.object_id == "wall"
    assert result.lower_bound_m == pytest.approx(.035, abs=1e-11)


def test_cutter_clearance_across_same_wall_is_point_to_segment_minus_radius():
    cutter_wall = ("wall", "cutter_forbidden", (-2., -.75, 2., 0.))
    result = _check([(-1., .245), (1., .245)], [0., 0.], _geometry(cutter_wall), [True])
    assert result.safe
    assert result.object_id == "wall"
    assert result.kind == "cutter"
    assert result.lower_bound_m == pytest.approx(.105)


def test_flush_paving_allows_a_body_to_overhang_grass():
    from mower_pov.cases.regions import grass_mask

    wall = (-2., -.75, 2., 0.)
    points = [(-1., .05), (1., .05)]
    paved = _geometry(("patio", "paving", wall))
    assert not grass_mask(paved, [[0., -.05]])[0]
    assert _check(points, [0., 0.], paved).safe
    assert _check(points, [0., 0.], _geometry(("wall", "solid", wall))).violated


def test_rotation_contacts_wall_with_both_endpoints_clear():
    wall = _geometry(("wall", "solid", (-2., -.7, 2., 0.)))
    points = [(0., .320), (0., .320)]
    for theta in (0., 1.55):
        assert _check(points[:1], [theta], wall).safe
    result = _check(points, [0., 1.55], wall)
    assert result.violated
    assert result.object_id == "wall"
    assert 0. < result.time_s < 1.
    assert result.lower_bound_m == 0.


def test_rotating_box_bound_matches_independent_dense_wall_support():
    wall = _geometry(("wall", "solid", (-2., -.75, 2., 0.)))
    yaw = np.array([.23, 1.38])
    height = .370
    result = _check([(0., height)] * 2, yaw, wall)
    dense = np.linspace(*yaw, 100_001)
    expected = height - (.25 * np.sin(dense) + .21 * np.cos(dense)).max()
    assert expected == pytest.approx(height - np.hypot(.25, .21), abs=1e-10)
    assert yaw[0] < atan2(.25, .21) < yaw[-1]
    assert result.safe
    assert result.lower_bound_m <= expected + 1e-11
    assert expected - result.lower_bound_m <= .0001
    assert 0 <= result.conservatism_m <= .0001


def test_inactive_cutter_does_not_check_the_blade_but_active_motion_does():
    forbidden = _geometry(("keepout", "cutter_forbidden", (-.02, .05, .02, .08)))
    points = [(-.5, 0), (.5, 0)]
    assert _check(points, [0., 0.], forbidden, [False]).safe
    result = _check(points, [0., 0.], forbidden, [True])
    assert result.violated
    assert result.object_id == "keepout"
    assert 0 < result.time_s < 1
    assert result.lower_bound_m == pytest.approx(-.09)


def test_filled_regions_reject_wholly_contained_or_outside_footprints():
    solid = _geometry(("solid", "solid", (-1., -1., 1., 1.)))
    assert _check([(0., 0.)], [0.], solid).violated
    assert _check([(5., 0.)], [0.], _geometry()).violated


def test_parallel_channel_impossibility_needs_both_clearances():
    from mower_pov.cases.boundary_geometry import parallel_gap_certificate

    cert = parallel_gap_certificate(.48, ROBOT, MARGIN)
    assert cert.width_m == .48
    assert cert.required_width_m == pytest.approx(.49)
    assert parallel_gap_certificate(.49, ROBOT, MARGIN) is None
    assert parallel_gap_certificate(.54, ROBOT, MARGIN) is None


def test_single_pose_cutter_check_obeys_effective_flag():
    forbidden = _geometry(("keepout", "cutter_forbidden", (-.02, .05, .02, .08)))
    assert _check([(0., 0.)], [0.], forbidden, []).safe
    enabled = _check([(0., 0.)], [0.], forbidden, [True])
    assert enabled.violated
    assert enabled.kind == "cutter"


def test_terminal_activation_does_not_extend_back_over_travel():
    forbidden = _geometry(("keepout", "cutter_forbidden", (-.02, .05, .02, .08)))
    result = _check([(-.5, 0), (.5, 0)], [0., 0.], forbidden, [False, True])
    assert result.safe


def test_sweep_cannot_cross_the_notch_of_a_concave_drivable_polygon():
    from dataclasses import replace

    box = _geometry()
    vertices = ((-3., -2.), (3., -2.), (3., 2.), (.4, 2.),
                (.4, -.4), (-.4, -.4), (-.4, 2.), (-3., 2.))
    regions = replace(box, regions=tuple(replace(region, polygon_xy_m=vertices)
                                         if region.kind == "drivable" else region
                                         for region in box.regions))
    left, right = (-1., 0.), (1., 0.)
    assert _check([left], [0.], regions).safe
    assert _check([right], [0.], regions).safe
    result = _check([left, right], [0., 0.], regions)
    assert result.violated
    assert result.time_s == .5
