import numpy as np
import pytest

from mower_pov.final_closeout.wheel_replay import sample_wheel_angles, wheel_angles
from mower_pov.motion import wheel_speeds


@pytest.mark.parametrize(("linear", "angular", "expected"), (
    (1., 0., (1., 1.)), (-1., 0., (-1., -1.)),
    (0., 1., (-.16, .16)), (0., -1., (.16, -.16)), (0., 0., (0., 0.)),
))
def test_signed_sealed_channels_roll_on_their_positive_lateral_axes(linear, angular, expected):
    times = np.array([2., 2.25, 3.])
    rates = wheel_speeds(np.full(3, linear), np.full(3, angular), .32)
    radii = np.array([.086, .086])
    initial = np.array([.2, -.1])
    angles = wheel_angles(times, rates, radii, initial)
    np.testing.assert_allclose(angles[-1], np.array(expected) / radii + initial)
    for angle, speed in zip(angles[-1] - initial, expected, strict=True):
        assert np.cross((0., angle, 0.), (0., 0., -.086))[0] == pytest.approx(-speed)


def test_intervals_integrate_linear_rates_for_absolute_out_of_order_samples():
    times = np.array([0., 1., 2.])
    rates = np.array(((0., 0.), (2., -2.), (0., 0.)))
    radii = np.array([.1, .1])
    angles = wheel_angles(times, rates, radii, np.zeros(2))
    first = sample_wheel_angles(np.array([1.5, .5, 1.5]), times, rates, radii, angles)
    np.testing.assert_allclose(first, ((17.5, -17.5), (2.5, -2.5), (17.5, -17.5)))
