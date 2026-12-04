import numpy as np

from mower_pov.rendering.blender_product_camera import reveal_position


def test_reveal_has_rigid_mount_as_exact_start_and_settles_at_yard_view():
    start = np.array([-3.7, -.78, .22])
    assert np.array_equal(reveal_position(start,0.),start)
    assert np.linalg.norm(reveal_position(start,1e-5)-start) < 1e-6
    midpoint = reveal_position(start,.40)
    assert midpoint[2] > 1.
    end = reveal_position(start,1.)
    assert end[2] > 3.8 and end[1] < -3.
    assert np.linalg.norm(reveal_position(start,1.-1e-5)-end) < 1e-6
