import numpy as np
import pytest

from mower_pov.final_closeout.geometry_audit import presentation_280_profile
from mower_pov.final_closeout.surface_contact import (
    PlanarSurface, dock_support_surfaces, query_support, solve_support,
)


def _surface(identifier, x0, x1, height, slope=0.):
    return PlanarSurface(identifier, ((x0, -1.), (x1, -1.), (x1, 1.), (x0, 1.)),
                         (x0, 0., height), (slope, 0.))


def test_support_queries_identify_soil_pavers_ramp_platform_and_signed_distance():
    soil = _surface("soil", -2., 2., 0.)
    paving = _surface("pavers", -1., 1., .0015)
    surfaces = (soil, paving, *dock_support_surfaces((0., 0., 0.), 0.))
    result = query_support(np.array(((-1.5, 0., .001), (-.7, 0., .001),
                                     (-.35, 0., .009), (0., 0., .012), (3., 0., 0.))), surfaces)
    assert result.surface_ids.tolist() == ["soil", "pavers", "dock-ramp", "dock-platform", ""]
    assert result.valid.tolist() == [True, True, True, True, False]
    assert result.signed_distance_m[0] == pytest.approx(.001)
    assert result.signed_distance_m[1] == pytest.approx(-.0005)
    assert result.normals_world[2, 0] < 0
    assert result.signed_distance_m[3] == pytest.approx(0.)


def test_rigid_three_wheel_support_tracks_the_same_ramp_through_turn_and_reverse():
    profile = presentation_280_profile()
    surfaces = (_surface("soil", -2., 2., 0.), _surface("pavers", -.97, .7, .0015),
                *dock_support_surfaces((0., 0., 0.), 0.))
    residuals, labels = [], set()
    for x in np.linspace(-1.05, .04, 43):
        for yaw in (0., .18):
            result = solve_support(profile, (x, 0., yaw), surfaces, caster_yaw=.48)
            assert all(result.contacts.valid)
            residuals.extend(abs(result.contacts.signed_distance_m))
            labels.update(result.contacts.surface_ids)
            np.testing.assert_allclose(result.body_matrix[:2, 3], (x, 0.))
    assert labels >= {"soil", "pavers", "dock-ramp", "dock-platform"}
    assert np.percentile(residuals, 95) <= .002
    assert max(residuals) <= .005
