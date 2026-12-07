"""Absolute signed rotation from the recorded differential-drive channels."""

import numpy as np


def wheel_angles(time_s, wheel_linear_speed_mps, radii_m, initial_rad):
    """Integrate each linear-speed channel with piecewise linear rates."""
    t, rates, radii, initial = map(np.asarray, (time_s, wheel_linear_speed_mps, radii_m, initial_rad))
    if (t.ndim != 1 or not len(t) or radii.ndim != 1 or len(radii) == 0
            or rates.shape != (len(t), len(radii)) or initial.shape != radii.shape
            or not all(np.isfinite(a).all() for a in (t, rates, radii, initial))
            or np.any(np.diff(t) <= 0.) or np.any(radii <= 0.)):
        raise ValueError("wheel replay requires finite ordered times, aligned rates and positive wheel radii")
    travel = (rates[:-1] + rates[1:]) * (np.diff(t)[:, None] * .5)
    return np.vstack((initial, initial + np.cumsum(travel, axis=0) / radii))


def sample_wheel_angles(query_s, time_s, wheel_linear_speed_mps, radii_m, angles_rad):
    """Sample the integral, including partial intervals, in any render order."""
    t, rates, radii, angles = map(np.asarray, (time_s, wheel_linear_speed_mps, radii_m, angles_rad))
    if len(t) == 1:
        return np.broadcast_to(angles[0], (*np.shape(query_s), len(radii))).copy()
    q = np.clip(query_s, t[0], t[-1])
    i = np.clip(np.searchsorted(t, q, side="right") - 1, 0, len(t) - 2)
    elapsed = (q - t[i])[..., None]
    gain = (rates[i + 1] - rates[i]) / (t[i + 1] - t[i])[..., None]
    return angles[i] + elapsed * (rates[i] + .5 * elapsed * gain) / radii


def caster_commands(drive_rates, track_m, caster_x_m):
    """Recover a small passive wheel's tangential direction and signed roll."""
    left, right = np.asarray(drive_rates).T
    linear = (left + right) * .5
    lateral = (right - left) * (caster_x_m / track_m)
    moving = np.hypot(linear, lateral) > 1.e-8
    row = np.arange(len(linear))
    previous = np.maximum.accumulate(np.where(moving, row + 1, 0))
    raw = np.r_[0., np.arctan2(lateral, linear)]
    direction = np.unwrap(raw[previous] * 2.) * .5
    return direction, linear * np.cos(direction) + lateral * np.sin(direction)
