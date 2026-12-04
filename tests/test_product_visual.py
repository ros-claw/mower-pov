from types import SimpleNamespace

import numpy as np

from mower_pov.rendering.blender_product import enclosure_rings, wheel_distance


def test_fixture_preserves_planar_chassis_envelope_and_optical_aperture():
    config = SimpleNamespace(length_m=0.50, width_m=0.42)
    rings = enclosure_rings(config)
    vertices = np.concatenate([ring for surface in rings for ring in surface])
    assert np.max(abs(vertices[:, 0])) <= 0.25
    assert np.max(abs(vertices[:, 1])) <= 0.21
    # Beyond the .18 m mount, the ivory nose stays beneath the optical axis.
    nose = vertices[vertices[:, 0] > 0.180]
    assert np.max(nose[:, 2]) < 0.20


def test_wheels_accumulate_displacement_from_sealed_signed_axle_samples():
    track = SimpleNamespace(
        time_s=np.array((0.0, 1.0, 2.0, 3.0)),
        wheel_speeds=np.array(((0.0, 0.0), (0.2, 0.3), (-0.2, 0.1), (0.0, -0.1))),
    )
    np.testing.assert_allclose(
        wheel_distance(track), ((0.0, 0.0), (0.1, 0.15), (0.1, 0.35), (0.0, 0.35)), atol=1e-12
    )
