from dataclasses import replace

import numpy as np
import pytest

from mower_pov.actors.behavior import SampledTrack
from mower_pov.contracts import Terrain
from mower_pov.final_closeout.actor_contact import (
    ActorAsset, SupportPatch, SupportProvider, audit_actor_motion, bake_actor_motion,
)


def track(*, offset=0.):
    time = np.arange(1201) / 120 + offset
    t = time - offset
    first = np.clip(t / 3.4, 0., 1.)
    again = np.clip((t - 5.2) / 4.4, 0., 1.)
    slow = lambda u: u * u * (3 - 2 * u)
    xy = np.column_stack((1.14 * slow(first) + .91 * slow(again), .47 * slow(again)**2))
    step = np.diff(xy, axis=0, prepend=xy[:1])
    distance = np.cumsum(np.linalg.norm(step, axis=1))
    heading = np.where(again > 0, np.arctan2(.94 * slow(again), .91), 0.)
    moving = np.clip(np.linalg.norm(step, axis=1) * 120 / .55, 0., 1.)
    return SampledTrack(time, np.column_stack((xy, heading, distance, moving)))


@pytest.fixture
def support():
    terrain = Terrain(np.full((40, 60), -.01), np.array([-2., -2.]), .1,
                      np.ones((40, 60), bool), (-9., -9., -8., -8.))
    patch = SupportPatch("sandstone", ((.78, -.65), (4., -.65), (4., 2.), (.78, 2.)),
                         (0., 0., .027))
    return SupportProvider(terrain, (patch,))


def test_planted_paws_are_world_fixed_on_soil_and_a_raised_support(support):
    gait = bake_actor_motion(ActorAsset("dog"), track(), support, 63)
    times = np.arange(601) / 60
    report = audit_actor_motion(gait, support, time_s=times)

    assert len(report.stances) > 20
    assert report.drift_p95_m <= .005
    assert report.drift_max_m <= .010
    assert report.height_error_p95_m <= .003
    contacts = np.array([foot.foot_world for t in times for foot in gait.contacts_at(t).values()
                         if foot.planted])
    assert np.isclose(contacts[:, 2], .027).any()
    assert np.isclose(contacts[:, 2], -.01).any()
    poses = [gait.evaluate(t) for t in times]
    assert any(abs(pose.body_z) > .025 for pose in poses)
    assert all(foot.planted for foot in gait.contacts_at(4.2).values())


def test_measured_sliding_and_height_error_fail_contact_audit(support):
    gait = bake_actor_motion(ActorAsset("dog"), track(), support, 63)
    times = np.arange(61) / 60 + 3.8
    observed = {float(t): {name: tuple(foot.foot_world) for name, foot in gait.contacts_at(t).items()}
                for t in times}
    baseline = audit_actor_motion(gait, support, observed=observed)
    assert baseline.observed and baseline.passed
    for i, feet in enumerate(observed.values()):
        x, y, z = feet["front_left"]
        feet["front_left"] = (x + .025 * i / 60, y, z + .013)

    measured = audit_actor_motion(gait, support, observed=observed)
    assert measured.observed and not measured.passed
    assert measured.drift_max_m == pytest.approx(.025)
    assert measured.height_error_p95_m == pytest.approx(.013)
    assert measured.target_error_max_m > .025


def test_support_provider_can_read_a_known_sloped_hard_surface(support):
    driveway = SupportPatch("driveway", ((.8, -1.), (2., -1.), (2., 1.), (.8, 1.)),
                            (.02, .01, .03))
    paved = replace(support, patches=(*support.patches, driveway))
    np.testing.assert_allclose(paved.height_m([(.2, .1), (1, .2), (1.8, -.4)]),
                               [-.01, .052, .062], atol=1e-12)


def test_planted_paws_clear_the_edge_of_a_higher_slab(support):
    cache = bake_actor_motion(ActorAsset("dog"), track(), support, 63)
    angle = np.arange(16) / 16 * (2 * np.pi)
    rim = .060 * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    planted = [foot.foot_world for t in np.arange(601) / 60
               for foot in cache.contacts_at(t).values() if foot.planted]
    x, y, z = np.asarray(planted).T
    around = np.column_stack((x, y))[:, None] + rim
    raised_edge = support.height_m(around).max(axis=1) - z
    assert raised_edge.max() <= .005


def test_grass_bends_at_the_actual_rendered_stance_anchor(support):
    from mower_pov.rendering.blender_grass import _actor_pressure

    cache = bake_actor_motion(ActorAsset("dog"), track(), support, 63)
    first = 1.6
    stance = [foot for foot in cache.contacts_at(first).values() if foot.planted]
    assert stance
    xy = np.asarray([foot.foot_world[:2] for foot in stance] + [(-1., -1.)])
    pressure = np.zeros(len(xy))
    _actor_pressure(xy, pressure, first, support.terrain, cache, None)
    np.testing.assert_allclose(pressure[:-1], .87)
    assert pressure[-1] == 0.
