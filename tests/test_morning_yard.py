"""Protect prior films and the link between cut marks and clipped geometry."""

import numpy as np

from mower_pov.rendering import blender_grass, blender_scene


def test_morning_is_opt_in_for_product_replays():
    for product in (None, {}, {"camera_edition": "cinematic"}, {"art_direction": "other"}):
        assert not blender_scene.morning_yard({"identity": {"hero_product": product}})
    assert not blender_scene.morning_yard({"identity": {}})
    assert blender_scene.morning_yard({"identity": {"hero_product": {"art_direction": "morning-yard"}}})


def test_morning_sun_lights_cottage_front_and_throws_long_diagonal_shadows():
    # The cottage looks west. The south border trees cast shadows north onto the grass.
    x, y, z = blender_scene.MORNING_RAYS
    assert x > 0 and y > 0 and z < 0
    assert 1.3 < np.hypot(x, y) / -z < 2.5


def test_only_the_actual_clipped_edge_exposes_pale_fibre():
    # First ribbon is cut through, second ends 1 cm below the deck.
    vertices = [(0, 0, 0), (.004, 0, 0), (.004, 0, .08), (0, 0, .08),
                (.01, 0, 0), (.013, 0, 0), (.013, 0, .035), (.01, 0, .035)]
    faces = [(0, 1, 2, 3), (4, 5, 6, 7)]
    color = (.08, .22, .04, 1)
    points, polygons, tint = blender_grass.fresh_cut(vertices, faces, [color] * 8, .045)
    z = np.array(points)[:, 2]
    assert z.max() == .045
    assert np.all(np.array(tint)[z == .045, 0] > .25)
    assert np.any((z < .045) & (z > .0435))
    for i in (0, 1, 4, 5, 6, 7):
        assert tuple(tint[points.index(vertices[i])]) == color
    assert len(polygons) == 3


def test_cut_lay_uses_movement_at_each_cut_never_the_future_pass():
    # The mower goes east and then reverses. An untouched root never changes.
    t = np.array([0., 1., 2.])
    positions = np.array([[0., 0.], [.25, 0.], [0., 0.]])
    cuts = np.array([.5, 1.5, np.inf])
    lay = blender_grass.mown_lay(t, positions, cuts)
    np.testing.assert_allclose(lay[:, 1], 0.)
    early = blender_grass.lay_at(1., cuts, lay)
    assert 0.1 < early[0, 0] < .42
    np.testing.assert_allclose(early[1:], 0.)
    late = blender_grass.lay_at(2., cuts, lay)
    np.testing.assert_allclose(late[0], -late[1])
    np.testing.assert_allclose(late[2], 0.)
    np.testing.assert_allclose(early[0], late[0])
    np.testing.assert_allclose(blender_grass.lay_at(.499, cuts, lay), 0.)


def test_shaded_short_blades_keep_greener_pigment_than_high_tips():
    tip = np.array([.13, .26, .05])
    lower = blender_grass.lamina_tint(tip, .94, .042, 0.)
    upper = blender_grass.lamina_tint(tip, .94, .094, 0.)
    assert 0 < lower[0] / lower[1] < upper[0] / upper[1]
    assert lower[1] < upper[1] < 1.


def test_canopy_should_read_above_young_shaded_leaves_at_high_camera_angle():
    # Compare average reflected green over a whole blade with the lower 45 mm.
    # The pigment is attached to each vertex, irrespective of cut state.
    tip = np.array([.13, .26, .05])
    f = np.linspace(.01, .99, 80)
    green = np.array([blender_grass.lamina_tint(tip, u, u * .1, 0.)[1] for u in f])
    area = (1 - f ** 1.7) * f  # Taper and projection of an arching blade.
    lower = f <= .45
    assert np.average(green, weights=area) > 2.1 * np.average(green[lower], weights=area[lower])
