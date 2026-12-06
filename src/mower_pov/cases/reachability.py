"""Constructive reachability and sufficient geometric exclusion proofs."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from ..contracts import Trajectory
from ..motion import wheel_speeds
from .boundary_geometry import minimum_clearance
from .contracts_v2 import HeroSpec
from .coverage_v2 import TargetGrid, _frozen_array, build_target_grid, swept_target_mask
from .regions import RegionSet
from .resolve import canonical_digest


@dataclass(frozen=True)
class CoverageReference:
    geometry_id: str
    reference_id: str
    grid: TargetGrid
    achievable_mask: np.ndarray
    proven_unreachable_mask: np.ndarray
    unknown_mask: np.ndarray
    witness_digests: tuple[str, ...]

    @property
    def target_id(self) -> str:
        return self.grid.target_id


class WitnessClearanceError(ValueError):
    """A valid reference path could not establish the needed clearance."""


def _array_digest(values, dtype):
    array = np.ascontiguousarray(values, dtype=dtype)
    return sha256(array.tobytes()).hexdigest()


def _certify_witness(spec, regions, trajectory):
    t = trajectory.time_s
    n = len(t)
    records = (
        (t, (n,)), (trajectory.position_m, (n, 3)), (trajectory.orientation, (n, 3, 3)),
        (trajectory.unwrapped_yaw, (n,)), (trajectory.pitch_rad, (n,)), (trajectory.roll_rad, (n,)),
        (trajectory.v_mps, (n,)), (trajectory.omega_radps, (n,)), (trajectory.wheel_speeds, (n, 2)),
    )
    if (n < 2 or any(values.shape != shape or not np.isfinite(values).all() for values, shape in records)
            or trajectory.blade_enabled.shape != (n,) or trajectory.blade_enabled.dtype != bool):
        raise ValueError("witness requires finite trajectory samples and effective boolean blade state")
    dt = np.diff(t)
    if t[0] != 0. or t[-1] > spec.duration_s + 1e-8 or np.any(dt <= 0.):
        raise ValueError("witness times must begin at zero, increase strictly, and fit the scenario budget")

    xy, yaw = trajectory.position_m[:, :2], trajectory.unwrapped_yaw
    x, y, heading = regions.initial_pose
    heading_error = (yaw[0] - heading + np.pi) % (2 * np.pi) - np.pi
    if not np.allclose(xy[0], (x, y), rtol=0., atol=1e-8) or abs(heading_error) > 1e-8:
        raise ValueError("witness must begin at the registered initial pose")

    robot = spec.robot
    v, omega = trajectory.v_mps, trajectory.omega_radps
    velocity, dyaw = np.diff(xy, axis=0) / dt[:, None], np.diff(yaw)
    angle_at_midpoint = yaw[:-1] + .5 * dyaw
    direction = np.column_stack((np.cos(angle_at_midpoint), np.sin(angle_at_midpoint)))
    chord_speed = .5 * (v[:-1] + v[1:]) * np.sinc(dyaw / (2 * np.pi))
    expected_velocity = chord_speed[:, None] * direction
    rates = ((abs(v), robot.max_speed_mps), (abs(omega), robot.max_omega_radps),
             (abs(np.diff(v)) / dt, robot.max_accel_mps2), (abs(np.diff(omega)) / dt, robot.max_alpha_radps2),
             (np.linalg.norm(velocity, axis=1), robot.max_speed_mps), (abs(dyaw) / dt, robot.max_omega_radps))
    if (any(np.any(values > limit + 1e-8) for values, limit in rates)
            or not np.allclose(trajectory.wheel_speeds, wheel_speeds(v, omega, robot.track_m), rtol=0., atol=1e-8)
            or not np.allclose(dyaw / dt, .5 * (omega[:-1] + omega[1:]), rtol=0., atol=1e-6)
            or np.any(np.linalg.norm(velocity - expected_velocity, axis=1) > 1e-6)):
        raise ValueError("witness poses, wheel speeds, and rates must satisfy the differential-drive model")

    enabled = trajectory.blade_enabled
    reverse_interval = np.minimum(v[:-1], v[1:]) < -1e-8
    if np.any(v < -.12 - 1e-8) or np.any(enabled[:-1] & reverse_interval) or (enabled[-1] and v[-1] < -1e-8):
        raise ValueError("witness reverse motion requires inactive cutting and speed at most 0.12 m/s")
    clearance = minimum_clearance(xy, yaw, t, regions, robot, spec.clearance_m, enabled)
    if not clearance.safe:
        raise WitnessClearanceError(
            f"witness clearance is {clearance.status} at {clearance.time_s:.6f} s near {clearance.object_id}")


def _solid_proof(spec, regions, grid):
    proven = np.zeros_like(grid.target_mask)
    robot = spec.robot
    # Every admissible pose contains this chassis disc, independent of yaw.
    # The distance to a solid can decrease by at most one cutter radius from its center to a cut point.
    gap = min(robot.width_m, robot.length_m) / 2 + spec.clearance_m - robot.blade_radius_m
    forbidden_surfaces = tuple(region for region in regions.regions
                               if region.kind == "solid" or
                               (spec.task == "enclosed" and region.kind == "drivable") or
                               (spec.task in {"product", "efficient-product", "perception-product",
                                              "yard-product", "ordered-yard"}
                                and region.kind == "grass"))
    if gap <= 1e-10 or not forbidden_surfaces:
        return proven
    row, col = np.nonzero(grid.target_mask)
    points = np.column_stack((grid.x_m[col], grid.y_m[row]))
    ruled_out = np.zeros(len(points), dtype=bool)
    for shape in forbidden_surfaces:
        polygon = np.asarray(shape.polygon_xy_m)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            direction = b - a
            delta = points - a
            dot = delta[:, 0] * direction[0] + delta[:, 1] * direction[1]
            projection = np.clip(dot / (direction @ direction), 0., 1.)
            offset = delta - projection[:, None] * direction
            ruled_out |= np.sum(offset ** 2, axis=1) < (gap - 1e-10) ** 2
    proven[row, col] = ruled_out
    return proven


def build_reference(spec: HeroSpec, regions: RegionSet, witnesses: Iterable[Trajectory],
                    resolution: float = .01) -> CoverageReference:
    """Classify fixed target cell centers using certified witnesses and independent solid bounds."""
    grid = build_target_grid(regions, resolution)
    achievable = np.zeros_like(grid.target_mask)
    witness_digests = []
    for witness in witnesses:
        _certify_witness(spec, regions, witness)
        swept = swept_target_mask(witness, grid, spec.robot.blade_radius_m)
        achievable |= swept
        witness_digests.append(canonical_digest({
            "times": _array_digest(witness.time_s, "<f8"),
            "position": _array_digest(witness.position_m, "<f8"),
            "orientation": _array_digest(witness.orientation, "<f8"),
            "angles": _array_digest(np.column_stack((witness.unwrapped_yaw, witness.pitch_rad, witness.roll_rad)), "<f8"),
            "rates": _array_digest(np.column_stack((witness.v_mps, witness.omega_radps, witness.wheel_speeds)), "<f8"),
            "active": _array_digest(witness.blade_enabled, "u1"),
            "mask": _array_digest(swept, "u1"),
        }))
    proven = _solid_proof(spec, regions, grid)
    if np.any(achievable & proven):
        raise ValueError("certified witness contradicts independent solid clearance proof")
    unknown = grid.target_mask & ~(achievable | proven)
    witnesses_id = tuple(sorted(set(witness_digests)))
    reference_id = canonical_digest({
        "version": 1, "target_id": grid.target_id, "geometry_id": regions.geometry_id,
        "resolution_m": grid.resolution_m, "robot": asdict(spec.robot), "clearance_m": spec.clearance_m,
        "initial_pose": regions.initial_pose, "duration_s": spec.duration_s,
        "witness_digests": witnesses_id, "shape": grid.target_mask.shape,
        "target_mask": _array_digest(grid.target_mask, "u1"), "achievable_mask": _array_digest(achievable, "u1"),
        "proven_unreachable_mask": _array_digest(proven, "u1"), "unknown_mask": _array_digest(unknown, "u1"),
    })
    return CoverageReference(regions.geometry_id, reference_id, grid,
                             _frozen_array(achievable), _frozen_array(proven), _frozen_array(unknown), witnesses_id)
