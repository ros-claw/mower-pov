"""Resolve the stage's planar layers and classify world-space grass and targets."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
import json
from math import cos, sin

import numpy as np

from .contracts_v2 import HeroSpec, Point, Pose, RegionKind, RegionShape

WORLD_SIZE_M = (12., 10.)
_REGION_KINDS = frozenset(("grass", "paving", "drivable", "solid", "cutter_forbidden", "target", "trigger"))
_EPS_M = 1e-11


@dataclass(frozen=True)
class RegionSet:
    regions: tuple[RegionShape, ...]
    geometry_id: str
    world_size: tuple[float, float]
    initial_pose: Pose


def _cross(left, right):
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def _crosses(a, b, c, d) -> bool:
    """Closed segment intersection, including collinear overlap and touching."""
    if np.any(np.maximum(np.minimum(a, b), np.minimum(c, d))
              > np.minimum(np.maximum(a, b), np.maximum(c, d)) + _EPS_M):
        return False
    for start, end, p, q in ((a, b, c, d), (c, d, a, b)):
        edge = end - start
        side1, side2 = _cross(edge, p - start), _cross(edge, q - start)
        tol = np.linalg.norm(edge) * _EPS_M
        if min(side1, side2) > tol or max(side1, side2) < -tol:
            return False
    return True


def validate_polygon(points) -> tuple[Point, ...]:
    """Return a simple polygon in counterclockwise order with a stable start."""
    try:
        vertices = np.asarray(points, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("polygon requires finite xy vertices") from exc
    if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3
            or not np.isfinite(vertices).all()):
        raise ValueError("polygon requires at least three finite xy vertices")
    if len(np.unique(vertices, axis=0)) != len(vertices):
        raise ValueError("polygon contains a repeated vertex")
    count = len(vertices)
    end = np.roll(vertices, -1, axis=0)
    edges = end - vertices
    lengths = np.linalg.norm(edges, axis=1)
    if np.min(lengths) <= _EPS_M:
        raise ValueError("polygon contains a zero-length edge")
    following = np.roll(edges, -1, axis=0)
    if np.any((abs(_cross(edges, following)) <= lengths * _EPS_M)
              & (np.sum(edges * following, axis=1) < 0)):
        raise ValueError("polygon retraces an adjacent edge")
    for index in range(count):
        for other in range(index + 2, count - (index == 0)):
            if _crosses(vertices[index], end[index], vertices[other], end[other]):
                raise ValueError("polygon self-intersects")
    relative = vertices - vertices[0]
    signed_twice_area = float(np.sum(_cross(relative, np.roll(relative, -1, axis=0))))
    if abs(signed_twice_area) <= max(lengths) * _EPS_M:
        raise ValueError("polygon has zero area")
    if signed_twice_area < 0:
        vertices = vertices[::-1]
    canonical = tuple((float(x) or 0., float(y) or 0.) for x, y in vertices)
    start = canonical.index(min(canonical))
    return canonical[start:] + canonical[:start]


def transform_point(point: Point, transform: Pose) -> Point:
    """Apply a planar translation and rotation to an XY point."""
    x, y = point
    tx, ty, angle = transform
    c, s = cos(angle), sin(angle)
    return tx + c * x - s * y, ty + s * x + c * y


def transform_pose(pose: Pose, transform: Pose) -> Pose:
    """Apply a planar transform while preserving the unwrapped heading."""
    return (*transform_point(pose[:2], transform), pose[2] + transform[2])


def world_to_local_transform(transform: Pose) -> Pose:
    """Invert the local-to-world transform registered on a scene."""
    x, y, angle = transform
    c, s = cos(angle), sin(angle)
    return -c * x - s * y, s * x - c * y, -angle


def resolve_regions(spec: HeroSpec) -> RegionSet:
    """Transform and freeze every stage layer together with the initial pose."""
    kinds = tuple(region.kind for region in spec.regions)
    if unknown := set(kinds) - _REGION_KINDS:
        raise ValueError(f"unknown region kind: {sorted(unknown)}")
    if kinds.count("drivable") != 1 or not {"grass", "target"} <= set(kinds):
        raise ValueError("expected one drivable polygon and at least one grass and target polygon")
    if len({region.id for region in spec.regions}) != len(spec.regions):
        raise ValueError("duplicate region id")
    if not np.isfinite((*spec.transform, *spec.initial_pose)).all():
        raise ValueError("region transform and initial pose must be finite")
    x0, y0, angle = spec.transform
    c, s = cos(angle), sin(angle)

    def world_point(x, y):
        return x0 + c * x - s * y, y0 + s * x + c * y

    regions = tuple(
        RegionShape(region.id, region.kind,
                    validate_polygon(tuple(world_point(x, y) for x, y in region.polygon_xy_m)))
        for region in sorted(spec.regions, key=lambda item: item.id)
    )
    half = np.array(WORLD_SIZE_M) / 2
    for region in regions:
        if np.any(abs(np.asarray(region.polygon_xy_m)) > half + _EPS_M):
            raise ValueError(f"region {region.id} polygon lies outside the 12 × 10 m world")
    x, y, yaw = spec.initial_pose
    initial_pose = (*world_point(x, y), yaw + angle)
    identity = json.dumps(
        [WORLD_SIZE_M, [(r.id, r.kind, r.polygon_xy_m) for r in regions]],
        allow_nan=False, separators=(",", ":"),
    )
    return RegionSet(regions, sha256(identity.encode()).hexdigest(), WORLD_SIZE_M, initial_pose)


def polygon_mask(points, polygon) -> np.ndarray:
    """Boundary-inclusive ray test on xy points with any leading shape."""
    points = np.asarray(points, dtype=float)
    x, y = points[..., 0], points[..., 1]
    vertices = np.asarray(polygon, dtype=float)
    inside = np.zeros(x.shape, dtype=bool)
    boundary = np.zeros(x.shape, dtype=bool)
    for (ax, ay), (bx, by) in zip(vertices, np.roll(vertices, -1, axis=0)):
        dx, dy = bx - ax, by - ay
        boundary |= ((abs(dx * (y - ay) - dy * (x - ax)) <= _EPS_M * np.hypot(dx, dy))
                     & (x >= min(ax, bx) - _EPS_M) & (x <= max(ax, bx) + _EPS_M)
                     & (y >= min(ay, by) - _EPS_M) & (y <= max(ay, by) + _EPS_M))
        if dy != 0:
            inside ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * (dx / dy))
    return inside | boundary


def region_mask(regions: RegionSet, points, kinds: RegionKind | Iterable[RegionKind]) -> np.ndarray:
    """Return the union of the requested region kinds on world-space xy points."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 0 or points.shape[-1] != 2:
        raise ValueError("region mask requires xy points")
    kinds = {kinds} if isinstance(kinds, str) else frozenset(kinds)
    mask = np.zeros(points.shape[:-1], dtype=bool)
    for region in regions.regions:
        if region.kind in kinds:
            mask |= polygon_mask(points, region.polygon_xy_m)
    return mask


def grass_mask(regions: RegionSet, points) -> np.ndarray:
    """Grass excludes paving and solids even when their polygons overlap."""
    return region_mask(regions, points, "grass") & ~region_mask(regions, points, ("paving", "solid"))


def target_mask(regions: RegionSet, points) -> np.ndarray:
    """Fixed nominal target on genuine grass, independent of the robot or route."""
    return grass_mask(regions, points) & region_mask(regions, points, "target")


def exterior_landmark(spec: HeroSpec) -> RegionShape:
    solids = tuple(region for region in spec.regions if region.kind == "solid")
    focal = next((region for region in solids if region.id == "raised-bed"), None)
    if focal is not None:
        return focal
    if len(solids) != 1:
        raise ValueError("an outside-turn scene needs a designated raised-bed or a single solid")
    return solids[0]
