import numpy as np

from mower_pov.rendering.blender_dog import _bone_specs, _skin_weights


def test_ventral_chest_and_belly_do_not_follow_the_legs():
    bones = _bone_specs()
    points = np.array([
        [.08, .00, .248],     # sternum between the front legs
        [.13, .026, .235],    # chest on the inside of the shoulder
        [-.012, -.025, .265], # ventral abdomen
        [-.16, .00, .271],    # belly between the hind legs
    ])
    weights = _skin_weights(points, bones)
    limbs = [i for i, name in enumerate(bones) if "." in name]
    assert np.all(weights[:, limbs].sum(axis=1) < .10)


def test_joints_blend_local_bones_without_flexing_the_paw():
    bones = _bone_specs()
    leg = "front_right"
    _, knee, _ = bones[leg + ".upper"]
    ankle, _, _ = bones[leg + ".paw"]
    points = np.array([knee, ankle + [.025, 0., -.020]])
    weights = _skin_weights(points, bones)
    columns = {name: i for i, name in enumerate(bones)}
    assert .25 < weights[0, columns[leg + ".upper"]] < .75
    assert .25 < weights[0, columns[leg + ".lower"]] < .75
    assert weights[1, columns[leg + ".paw"]] == 1.
    offside = [i for i, name in enumerate(bones) if "." in name and not name.startswith(leg)]
    assert np.all(weights[:, offside].sum(axis=1) == 0.)
    np.testing.assert_allclose(weights.sum(axis=1), 1.)


def test_the_ear_controls_cannot_pull_on_the_back_during_a_sniff():
    bones = _bone_specs()
    weights = _skin_weights(np.array([[-.172, .083, .441], [.134, -.083, .448],
                                      [.258, .090, .492]]), bones)
    ears = [i for i, name in enumerate(bones) if name.startswith("ear")]
    assert np.all(weights[:2, ears] == 0.)
    assert weights[2, ears].sum() > .5
