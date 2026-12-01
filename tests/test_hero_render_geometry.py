import numpy as np

from mower_pov.rendering import blender_hero


def test_visual_hose_follows_linked_collision_spans_in_world_coordinates():
    # The first polygon runs west-to-east and the second runs north-to-south.
    # Each physical hose endpoint is 31 mm inside its square-ended proxy.
    regions = [
        ("hose-02-r12", np.array([[1.969, 2.969], [2.031, 2.969],
                                  [2.031, 4.031], [1.969, 4.031]])),
        ("hose-01-r12", np.array([[.969, 3.031], [.969, 2.969],
                                  [2.031, 2.969], [2.031, 3.031]])),
    ]
    path, radius = blender_hero.hose_centerline(regions)
    np.testing.assert_allclose(path, [[1., 3.], [2., 3.], [2., 4.]])
    assert radius == .012


def test_legacy_combined_scene_hose_uses_a_single_nominal_span():
    region = ("hose-obstacle", np.array([[.969, 3.031], [.969, 2.969],
                                          [2.031, 2.969], [2.031, 3.031]]))
    path, radius = blender_hero.hose_centerline([region])
    np.testing.assert_allclose(sorted(tuple(point) for point in path), [[1., 3.], [2., 3.]])
    assert radius == .012
