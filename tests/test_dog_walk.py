from math import pi

import numpy as np
import pytest

from mower_pov.actors.behavior import SampledTrack
from mower_pov.final_closeout.actor_contact import ActorAsset, bake_actor_motion, review_dog_track

from test_actor_contact import support


def _hinge_flexion(leg, distal):
    first = np.subtract(leg.knee, leg.hip)
    second = np.subtract(distal, leg.knee)
    angle = np.clip(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)), -1., 1.)
    return float(np.degrees(np.arccos(angle)))


def _flat(support):
    return type(support)(support.terrain)


def test_neutral_front_legs_are_weight_bearing_and_hind_hocks_have_separate_articulation(support):
    cache = bake_actor_motion(ActorAsset("dog"), review_dog_track(), _flat(support), 20261202)
    pose = cache.evaluate(0.)
    for side in ("left", "right"):
        front = pose.legs[f"front_{side}"]
        assert _hinge_flexion(front, front.ankle) < 38.
        assert front.hock is None
        rear = pose.legs[f"hind_{side}"]
        assert rear.hock[0] < rear.ankle[0] - .015
        assert rear.hock[2] > rear.ankle[2] + .065
        assert rear.knee[0] > rear.hock[0] + .040


def test_walk_has_lateral_sequence_and_at_least_two_planted_feet(support):
    cache = bake_actor_motion(ActorAsset("dog"), review_dog_track(), _flat(support), 20261202)
    keys = np.arange(601) / 120
    names = ("hind_left", "front_left", "hind_right", "front_right")
    poses = [cache.evaluate(t) for t in keys]
    contacts = np.asarray([[pose.legs[f].planted for f in names] for pose in poses])
    moving = np.asarray([pose.root.moving > .22 for pose in poses])
    assert np.min(contacts[moving].sum(axis=1)) >= 2
    touchdowns = [(t + 1, i) for t, i in zip(*np.where(~contacts[:-1] & contacts[1:]))]
    sequence = [leg for t, leg in touchdowns if .9 < keys[t] < 2.9]
    assert len(sequence) >= 7
    assert all((a + 1) % 4 == b for a, b in zip(sequence, sequence[1:]))


def test_rotating_start_preserves_world_stance_angles_and_paws_keep_their_side(support):
    t = np.arange(481) / 120
    d = .33 * np.maximum(0., t - 1.)
    y = d
    z = np.zeros_like(t)
    source = SampledTrack(t, np.column_stack((z, y, np.where(t > 1., pi/2, 0.), d, .7 * (t > 1.))))
    cache = bake_actor_motion(ActorAsset("dog"), source, _flat(support), 20261202)
    angles = {}
    for t_s in np.arange(241) / 120:
        pose = cache.evaluate(t_s)
        assert pose.root.xy == source.evaluate(t_s).xy
        for name, contact in cache.contacts_at(t_s).items():
            foot = pose.legs[name]
            if contact.planted:
                orientation = pose.root.heading + foot.paw_yaw_rad
                assert orientation == pytest.approx(angles.setdefault((name, contact.stance_id), orientation))
            assert foot.ankle[1] * (1. if "left" in name else -1.) > .005


def test_start_keeps_the_far_foreleg_under_the_torso_and_finishes_swing_before_rest(support):
    cache = bake_actor_motion(ActorAsset("dog"), review_dog_track(), _flat(support), 20261202)
    t = np.arange(2 * 120 + 1) / 120
    body = [cache.evaluate(key).body_z for key in t]
    assert np.ptp(body) < .022
    final = cache.contacts_at(9.73)
    assert all(foot.planted for foot in final.values())
    assert cache.contacts_at(10.) == final
