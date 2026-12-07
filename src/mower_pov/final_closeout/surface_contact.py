"""Rigid three-wheel support on terrain, paving, and the authored dock ramp."""

from dataclasses import dataclass, field
from math import cos, sin

import numpy as np

from ..cases.regions import polygon_mask
from ..motion import _rotation
from ..terrain import sample_height


@dataclass(frozen=True)
class PlanarSurface:
    id: str
    polygon_xy_m: tuple[tuple[float, float], ...]
    reference_xyz_m: tuple[float, float, float]
    gradient: tuple[float, float] = (0., 0.)
    _bounds: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        vertices = np.asarray(self.polygon_xy_m, dtype=float)
        object.__setattr__(self, "_bounds", np.stack((vertices.min(axis=0), vertices.max(axis=0))))

    def evaluate(self, xy):
        inside = ((xy >= self._bounds[0] - 1.e-10) & (xy <= self._bounds[1] + 1.e-10)).all(axis=1)
        valid = np.flatnonzero(inside)
        inside[valid] = polygon_mask(xy[valid], self.polygon_xy_m)
        origin = np.asarray(self.reference_xyz_m)
        heights = origin[2] + (xy - origin[:2]) @ self.gradient
        return heights, np.broadcast_to(np.asarray(self.gradient), xy.shape), inside


@dataclass(frozen=True)
class TerrainSurface:
    id: str
    terrain: object

    def evaluate(self, xy):
        terrain = self.terrain
        rise = sample_height(terrain, xy)
        half = .0005
        difference = np.column_stack(tuple(
            sample_height(terrain, xy + half * basis) - sample_height(terrain, xy - half * basis)
            for basis in np.eye(2)
        )) / (2 * half)
        limit = terrain.origin_xy_m + np.array(terrain.height_m.shape[::-1]) * terrain.cell_size_m
        inside = ((xy >= terrain.origin_xy_m) & (xy <= limit)).all(axis=1)
        return rise, difference, inside


GeometryRef = PlanarSurface | TerrainSurface


@dataclass(frozen=True)
class ContactSamples:
    surface_ids: np.ndarray
    positions_world_m: np.ndarray
    normals_world: np.ndarray
    signed_distance_m: np.ndarray
    valid: np.ndarray


def query_support(points_world_m, surfaces) -> ContactSamples:
    """Find the highest registered upward surface at each query's horizontal position."""
    points = np.asarray(points_world_m, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("support queries require a finite N×3 world position array")
    xy = points[:, :2]
    z = np.full(len(points), -np.inf)
    derivative = np.zeros_like(xy)
    ids = np.full(len(points), "", dtype=object)
    for surface in surfaces:
        height, slope, inside = surface.evaluate(xy)
        top = inside & (height >= z)
        ids[top], z[top], derivative[top] = surface.id, height[top], slope[top]
    valid = np.isfinite(z)
    z[~valid] = np.nan
    normals = np.column_stack((-derivative, np.ones(len(xy))))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals[~valid] = np.nan
    distance = (points[:, 2] - z) * normals[:, 2]
    return ContactSamples(ids, np.column_stack((xy, z)), normals, distance, valid)


DOCK_PLATFORM_Z_M = .012
_DOCK_HALF_WIDTH_M = .212
_DOCK_RAMP_START_X_M = -.430
_DOCK_PLATFORM_START_X_M = -.270
_DOCK_PLATFORM_END_X_M = .264
_DOCK_RAMP_START_Z_M = .0015


def dock_support_surfaces(anchor, grade) -> tuple[PlanarSurface, PlanarSurface]:
    """Two visible surfaces, with an identical height along their shared edge."""
    x, y, yaw = anchor
    basis = np.array(((cos(yaw), -sin(yaw)), (sin(yaw), cos(yaw))))
    width = _DOCK_HALF_WIDTH_M

    def plane(identifier, start, end, height, gradient=0.):
        bounds = np.array(((start, -width), (end, -width), (end, width), (start, width)))
        xy = bounds @ basis.T + (x, y)
        origin = basis @ (start, 0.) + (x, y)
        return PlanarSurface(identifier, tuple(map(tuple, xy)), (*origin, grade + height),
                             tuple(basis @ (gradient, 0.)))

    length = _DOCK_PLATFORM_START_X_M - _DOCK_RAMP_START_X_M
    rise = DOCK_PLATFORM_Z_M - _DOCK_RAMP_START_Z_M
    return (
        plane("dock-ramp", _DOCK_RAMP_START_X_M, _DOCK_PLATFORM_START_X_M,
              _DOCK_RAMP_START_Z_M, rise / length),
        plane("dock-platform", _DOCK_PLATFORM_START_X_M, _DOCK_PLATFORM_END_X_M, DOCK_PLATFORM_Z_M),
    )


@dataclass(frozen=True)
class RigidSupport:
    body_matrix: np.ndarray
    wheel_points_world_m: np.ndarray
    contacts: ContactSamples


def _wheel_probes(wheel, yaw):
    fore = np.array((cos(yaw), sin(yaw), 0.))
    axle = np.array((-sin(yaw), cos(yaw), 0.))
    theta = np.linspace(-np.pi / 3, np.pi / 3, 49)
    arc = wheel.radius_m * (np.sin(theta)[:, None] * fore - np.cos(theta)[:, None] * (0., 0., 1.))
    # The raised rolling land is narrower than the sidewall at hub height.
    land = wheel.half_width_m * .48
    width = np.array((-land, 0., land))
    return np.asarray(wheel.center_m) + arc[:, None, :] + width[None, :, None] * axle


def solve_support(profile, pose, surfaces, *, caster_yaw=0.) -> RigidSupport:
    """Keep sealed x/y/yaw and level the visual body on its three rolling contacts."""
    x, y, yaw = map(float, pose)
    if len(profile.wheels) != 3:
        raise ValueError("rigid support requires two drive wheels and one caster")
    probes = np.array([_wheel_probes(wheel, caster_yaw if wheel.id == "rear-caster" else 0.)
                       for wheel in profile.wheels])
    base = query_support(np.array(((x, y, 0.),)), surfaces)
    if not base.valid[0]:
        raise ValueError("body is outside the authored support surfaces")
    z, pitch, roll = base.positions_world_m[0, 2], 0., 0.
    body = np.eye(4)
    centers = np.asarray([wheel.center_m for wheel in profile.wheels])
    derivative = np.column_stack((np.ones(3), -centers[:, 0], centers[:, 1]))
    rows = np.arange(3)
    for iteration in range(12):
        body[:3, :3] = _rotation(yaw, pitch, roll)
        body[:3, 3] = (x, y, z)
        world = (probes @ body[:3, :3].T + body[:3, 3]).reshape(3, -1, 3)
        samples = query_support(world.reshape(-1, 3), surfaces)
        vertical = (samples.signed_distance_m / samples.normals_world[:, 2]).reshape(3, -1)
        pick = np.nanargmin(vertical, axis=1)
        errors = vertical[rows, pick]
        if np.max(abs(errors)) <= 4.e-5 or iteration == 11:
            points = world[rows, pick]
            return RigidSupport(body, points, query_support(points, surfaces))
        dz, dp, dr = np.linalg.solve(derivative, -errors)
        z, pitch, roll = z + dz, pitch + dp, roll + dr
