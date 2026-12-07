from dataclasses import replace

import numpy as np
import pytest

from mower_pov.actors.behavior import SampledTrack
from mower_pov.final_closeout.actor_contact import ActorAsset, bake_actor_motion

from test_actor_contact import support, track


def test_absolute_subframe_pose_survives_jumps_and_a_timeline_origin_change(support):
    event = track(offset=100.)
    asset = ActorAsset("dog", groom_binding_digest="rest-uv-test")
    cache = bake_actor_motion(asset, event, support, 77)
    times = (100, 101.014, 103.186, 104.73, 105.22, 107.23, 109.943)
    forward = {t: cache.evaluate(t) for t in times}
    assert forward == {t: cache.evaluate(t) for t in reversed(times)}
    assert np.allclose(forward[107.23].root.xy, event.evaluate(107.23).xy)
    assert cache.groom_binding_digest == "rest-uv-test"
    changed = bake_actor_motion(replace(asset, groom_binding_digest="different"), event, support, 77)
    assert changed.identity != cache.identity


def test_heading_change_during_slow_walk_keeps_real_xy_and_hedgehog_feet_planted(support):
    time = np.arange(721) / 120
    x = np.interp(time, [0., 1.5, 2.6, 3.8, 5.8, 6.], [0., 0., .26, .26, .07, .07])
    distance = np.abs(np.diff(x, prepend=x[0])).cumsum()
    samples = np.column_stack((x, x * 0, np.where(time > 3.8, np.pi, 0.), distance,
                               np.r_[0., np.abs(np.diff(x)) * 120 / .3]))
    source = SampledTrack(time, samples)
    cache = bake_actor_motion(ActorAsset("hedgehog", scale=.72), source, support, 77)
    keys = np.arange(181) / 30
    poses = tuple(cache.evaluate(float(t)) for t in keys)
    np.testing.assert_allclose([pose.root.xy[0] for pose in poses], x[::4], atol=1e-12)
    assert max(abs(np.diff([pose.root.heading for pose in poses]))) < .65
    for t in (0., .5, 1.25, 2.8, 3.1, 3.6, 6.):
        assert all(foot.planted for foot in cache.contacts_at(t).values())
    assert any(not foot.planted for t in keys for foot in cache.contacts_at(t).values())
    for pose in poses:
        for paw in pose.legs.values():
            if paw.planted:
                assert paw.foot_world[2] == pytest.approx(-.01)


def test_sniff_and_look_have_readable_distinct_poses_with_planted_paws(support):
    from mower_pov.final_closeout.actor_contact import review_dog_track

    cache = bake_actor_motion(ActorAsset("dog"), review_dog_track(), support, 77)
    rest = cache.evaluate(3.45)
    sniff = cache.evaluate(4.19)
    look = cache.evaluate(5.10)
    assert sniff.head_pitch_rad - rest.head_pitch_rad >= .42
    assert sniff.neck_pitch_rad - rest.neck_pitch_rad >= .24
    assert look.head_yaw_rad > sniff.head_yaw_rad + .13
    assert rest.root.xy == sniff.root.xy == look.root.xy
    assert all(rest.legs[name].foot_world == sniff.legs[name].foot_world == look.legs[name].foot_world
               and sniff.legs[name].planted for name in sniff.legs)
