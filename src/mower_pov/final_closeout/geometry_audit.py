"""Measure mower packaging in the sealed forward/left/up body frame."""

from dataclasses import dataclass
from math import hypot, sqrt
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class WheelVolume:
    id: str
    center_m: tuple[float, float, float]
    radius_m: float
    half_width_m: float
    hub_outboard_m: float = 0.
    axis: tuple[float, float, float] = (0., 1., 0.)
    scale: tuple[float, float, float] = (1., 1., 1.)


@dataclass(frozen=True)
class RobotProfile:
    id: str
    length_m: float
    width_m: float
    track_m: float
    blade_xy_m: tuple[float, float]
    blade_radius_m: float
    blade_z_m: tuple[float, float]
    guard_radius_m: float
    guard_z_m: tuple[float, float]
    wheels: tuple[WheelVolume, ...]
    contact_x_m: float
    station_contact_x_m: float
    contact_bottom_m: float
    contact_half_spacing_m: float
    dock_protocol: Literal["forward-in/reverse-out"] = "forward-in/reverse-out"


@dataclass(frozen=True)
class PackagingFinding:
    code: str
    component: str
    margin_m: float | None = None


@dataclass(frozen=True)
class AuditResult:
    profile_id: str
    status: Literal["geometry_verified", "research_geometry_only"]
    findings: tuple[PackagingFinding, ...]
    minimum_guard_clearance_m: float
    sampled_pose_count: int


def research_408_profile() -> RobotProfile:
    """Historical U08 vertices, including the outer corner of the tread blocks."""
    tread_radius = hypot(.087, .008 + .22 * .015)
    return RobotProfile(
        "u08-research-408", .50, .42, .32, (0., 0.), .204, (.0285, .0315), .209, (.038, .047),
        (WheelVolume("left", (0., .160, .085), tread_radius, .042, .046),
         WheelVolume("right", (0., -.160, .085), tread_radius, .042, .046),
         WheelVolume("rear-caster", (-.173, 0., .030), .030, .018),
         WheelVolume("front-roller", (.164, 0., .033), .033, .022)),
        -.178, -.178, .0205, .036,
    )


def presentation_280_profile() -> RobotProfile:
    """Shared external dimensions for the separately replayed 280 mm presentation."""
    return RobotProfile(
        "u09-presentation-280", .50, .42, .32, (0., 0.), .14, (.0435, .0465), .144, (.053, .062),
        (WheelVolume("left", (0., .160, .086), .086, .0135, .019),
         WheelVolume("right", (0., -.160, .086), .086, .0135, .019),
         WheelVolume("rear-caster", (-.226, 0., .019), .019, .008)),
        .192, .192, .021, .036,
    )


def resolved_profile(identifier: str, mower, *, cut_height_m: float | None = None) -> RobotProfile:
    profiles = {p.id: p for p in (research_408_profile(), presentation_280_profile())}
    try:
        profile = profiles[identifier]
    except KeyError as exc:
        raise ValueError(f"unrecognized vehicle rendering profile {identifier!r}") from exc
    requested = (mower.length_m, mower.width_m, mower.track_m, mower.blade_radius_m, *mower.blade_xy_m)
    authored = (profile.length_m, profile.width_m, profile.track_m, profile.blade_radius_m, *profile.blade_xy_m)
    if not np.allclose(requested, authored, atol=1.e-9, rtol=0.):
        raise ValueError("the registered vehicle geometry disagrees with the numeric mower profile")
    blade_plane = sum(profile.blade_z_m) / 2
    if cut_height_m is not None and not np.isclose(cut_height_m, blade_plane, atol=1.e-9, rtol=0.):
        raise ValueError("the registered cutter plane disagrees with the sealed grass cut height")
    return profile


def _side_interval(wheel: WheelVolume) -> tuple[float, float]:
    y = wheel.center_m[1]
    extension = max(0., wheel.hub_outboard_m - wheel.half_width_m)
    return (y - wheel.half_width_m - (extension if y < 0. else 0.),
            y + wheel.half_width_m + (extension if y > 0. else 0.))


def _disc_clearance(wheel, blade_xy, radius, z_band):
    """Closest disk-to-tire section over the full overlapping height band."""
    cx, cy, cz = wheel.center_m
    height = abs(cz - np.clip(cz, *z_band))
    if height > wheel.radius_m:
        return float("inf")
    span = sqrt(max(0., wheel.radius_m ** 2 - height ** 2))
    x, y = blade_xy
    dx = x - np.clip(x, cx - span, cx + span)
    dy = y - np.clip(y, *_side_interval(wheel))
    return hypot(dx, dy) - radius


def audit_packaging(profile: RobotProfile, sampled_poses) -> AuditResult:
    """Validate the local swept cylinder, guards, wheels and docking coordinates."""
    poses = tuple(sampled_poses)
    for pose in poses:
        array = np.asarray(pose, dtype=float)
        if array.shape not in {(3,), (4, 4)} or not np.isfinite(array).all():
            raise ValueError("packaging pose must be finite (x,y,yaw) or a rigid 4×4 matrix")
        if array.shape == (4, 4):
            rot = array[:3, :3]
            if (not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-8, rtol=0.)
                    or not np.isclose(np.linalg.det(rot), 1.)):
                raise ValueError("packaging poses must preserve the right-handed body frame")
    findings = []
    guards = []
    for wheel in profile.wheels:
        x, _, z = wheel.center_m
        y_min, y_max = _side_interval(wheel)
        margin = min(profile.length_m / 2 - abs(x) - wheel.radius_m,
                     profile.width_m / 2 - max(abs(y_min), abs(y_max)))
        if margin < -1.e-9:
            findings.append(PackagingFinding("outside_collision_envelope", wheel.id, margin))
        if not np.allclose(wheel.axis, (0., 1., 0.)) or min(wheel.scale) <= 0.:
            findings.append(PackagingFinding("axle_sign", wheel.id))
        ground = z - wheel.radius_m
        if abs(ground) > .001:
            findings.append(PackagingFinding("wheel_support_offset", wheel.id, ground))
        margin = _disc_clearance(wheel, profile.blade_xy_m, profile.blade_radius_m, profile.blade_z_m)
        if margin <= 0.:
            findings.append(PackagingFinding("sweep_intersection", wheel.id, margin))
        guard = _disc_clearance(wheel, profile.blade_xy_m, profile.guard_radius_m, profile.guard_z_m)
        if guard < .001:
            findings.append(PackagingFinding("guard_clearance", wheel.id, guard))
        guards.append(guard)
    if (abs(profile.blade_xy_m[0]) + profile.guard_radius_m > profile.length_m / 2
            or abs(profile.blade_xy_m[1]) + profile.guard_radius_m > profile.width_m / 2):
        findings.append(PackagingFinding("outside_collision_envelope", "guard"))
    if profile.guard_radius_m - profile.blade_radius_m < .003:
        findings.append(PackagingFinding("blade_guard_gap", "guard"))
    if (profile.contact_x_m <= 0. or profile.station_contact_x_m <= 0.
            or abs(profile.contact_x_m - profile.station_contact_x_m) > .002):
        findings.append(PackagingFinding("contact_direction", "charge-pads"))
    return AuditResult(profile.id, "research_geometry_only" if findings else "geometry_verified",
                       tuple(findings), min(guards, default=float("inf")), len(poses))
