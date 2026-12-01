"""Independent continuous clearance for a moving rectangle and a centered blade."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .contracts import RobotSpec
from .contracts_v2 import RegionShape
from .geometry import _box_distances, _local_points, _polyline_distance
from .regions import RegionSet, _cross, polygon_mask, validate_polygon as validate_polygon

# Report the unresolved distance between the lower bound and an observed pose.
# This is a refinement target, never a deduction from the physical clearance.
_REFINE_M = .0001
_NUMERIC_M = 1e-11
_MAX_DEPTH = 20


@dataclass(frozen=True)
class ClearanceResult:
    status: Literal["clear", "violation", "unresolved"]
    lower_bound_m: float
    time_s: float
    object_id: str
    conservatism_m: float
    observed_min_m: float
    kind: Literal["body", "cutter"]
    required_m: float

    @property
    def safe(self) -> bool:
        return self.status == "clear"

    @property
    def violated(self) -> bool:
        return self.status == "violation"


@dataclass(frozen=True)
class ParallelGapCertificate:
    width_m: float
    required_width_m: float


def parallel_gap_certificate(width_m: float, robot: RobotSpec,
                             clearance_m: float) -> ParallelGapCertificate | None:
    """Disprove fit inside a long parallel channel by its transverse width."""
    if not np.isfinite((width_m, clearance_m)).all() or width_m < 0 or clearance_m < 0:
        raise ValueError("channel width and clearance must be finite and nonnegative")
    # The minimum projected width of a rectangle over all orientations is its
    # shortest side. Each solid face requires its own clearance.
    required = min(robot.length_m, robot.width_m) + 2 * clearance_m
    if width_m < required - _NUMERIC_M:
        return ParallelGapCertificate(width_m, required)
    return None


def _closed(region: RegionShape):
    return np.asarray((*region.polygon_xy_m, region.polygon_xy_m[0]))


def _free_centres(positions, region):
    inside = polygon_mask(positions, region.polygon_xy_m)
    return inside if region.kind == "drivable" else ~inside


def _body_at(positions, yaw, size, region, perimeter):
    distance = _polyline_distance(positions, yaw, size, perimeter)
    # If a connected rectangle crosses the boundary, the edge distance is zero.
    # Testing its centre handles a rectangle wholly inside a solid or wholly
    # outside the drivable polygon, including concave drivable polygons.
    return np.where(_free_centres(positions, region), distance, 0.)


def body_clearance(positions, yaw, regions: RegionSet, robot: RobotSpec) -> np.ndarray:
    """Instantaneous minimum chassis clearance at each supplied xy/yaw pose."""
    positions, yaw = _poses(positions, yaw)
    size = (robot.length_m, robot.width_m)
    return np.min([_body_at(positions, yaw, size, region, _closed(region))
                   for region in regions.regions if region.kind in ("drivable", "solid")], axis=0)


def _rectangle_cover_distance(positions, yaw, half, region, perimeter):
    """Distance from per-interval enclosing rectangles to forbidden ground."""
    local = _local_points(perimeter, positions, yaw)
    nearest = _box_distances(local, half[:, None, :]).min(axis=1)
    corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * half[:, None, :]
    for a, b in zip(local[:, :-1].swapaxes(0, 1), local[:, 1:].swapaxes(0, 1)):
        edge = b - a
        normal = edge[:, ::-1] * [-1, 1]
        within = np.all((np.minimum(a, b) <= half) & (np.maximum(a, b) >= -half), axis=1)
        cross = abs(np.sum(normal * a, axis=1)) <= np.sum(abs(normal) * half, axis=1)
        delta = corners - a[:, None, :]
        fraction = (np.einsum("nki,ni->nk", delta, edge)
                    / np.einsum("ni,ni->n", edge, edge)[:, None])
        distance = np.linalg.norm(delta - np.clip(fraction, 0, 1)[..., None] * edge[:, None, :], axis=-1)
        nearest = np.minimum(nearest, np.where(within & cross, 0., distance.min(axis=1)))
    return np.where(_free_centres(positions, region), nearest, 0.)


def _midpoint_cover(start, end, yaw0, yaw1, half_size, region, perimeter):
    center = (start + end) / 2
    heading = (yaw0 + yaw1) / 2
    c, s = np.cos(heading), np.sin(heading)
    dx, dy = ((end - start) / 2).T
    local_translation = np.column_stack((c * dx + s * dy, c * dy - s * dx))
    # Maximize each projection of the yawing rectangle in the midpoint frame.
    # Adding the translation projection gives a rectangle enclosing all poses.
    limit = np.minimum(abs(yaw1 - yaw0)[:, None] / 2,
                       np.arctan2(half_size[::-1], half_size))
    rotation_extent = half_size * np.cos(limit) + half_size[::-1] * np.sin(limit)
    return _rectangle_cover_distance(center, heading, rotation_extent + abs(local_translation),
                                     region, perimeter)


def _body_minimum(positions, yaw, times, size, region):
    perimeter = _closed(region)
    samples = _body_at(positions, yaw, size, region, perimeter)
    index = int(np.argmin(samples))
    observed, time = float(samples[index]), float(times[index])
    if len(positions) == 1 or observed == 0:
        return observed, observed, time

    start, end = positions[:-1], positions[1:]
    yaw0, yaw1, t0, t1 = yaw[:-1], yaw[1:], times[:-1], times[1:]
    d0, d1 = samples[:-1], samples[1:]
    half_size = np.asarray(size) / 2
    radius = np.linalg.norm(half_size)
    lower = observed
    for depth in range(_MAX_DEPTH + 1):
        # The distance to the forbidden set is 1-Lipschitz under chassis Hausdorff motion.
        # Every point in the interval is within half the motion budget of an endpoint.
        change = np.linalg.norm(end - start, axis=1) + radius * abs(yaw1 - yaw0)
        bounds = np.maximum(0., np.minimum(d0, d1) - change / 2)
        check = bounds < observed - _REFINE_M
        if np.any(check):
            cover = _midpoint_cover(start[check], end[check], yaw0[check], yaw1[check],
                                    half_size, region, perimeter)
            bounds[check] = np.maximum(bounds[check], cover)

        refine = (bounds < observed - _REFINE_M) & (depth < _MAX_DEPTH)
        if np.any(~refine):
            lower = min(lower, float(bounds[~refine].min()))
        if not np.any(refine):
            break

        start, end = start[refine], end[refine]
        yaw0, yaw1 = yaw0[refine], yaw1[refine]
        t0, t1, d0, d1 = t0[refine], t1[refine], d0[refine], d1[refine]
        mid, heading, instant = (start + end) / 2, (yaw0 + yaw1) / 2, (t0 + t1) / 2
        distance = _body_at(mid, heading, size, region, perimeter)
        index = int(np.argmin(distance))
        if distance[index] < observed:
            observed, time = float(distance[index]), float(instant[index])
        if observed == 0:
            return 0., 0., time

        start, end = np.concatenate((start, mid)), np.concatenate((mid, end))
        yaw0, yaw1 = np.r_[yaw0, heading], np.r_[heading, yaw1]
        t0, t1 = np.r_[t0, instant], np.r_[instant, t1]
        d0, d1 = np.r_[d0, distance], np.r_[distance, d1]

    return min(lower, observed), observed, time


def _project_fraction(point, start, edge):
    squared = np.einsum("...i,...i->...", edge, edge)
    dot = np.einsum("...i,...i->...", point - start, edge)
    return np.clip(np.divide(dot, squared, out=np.zeros_like(dot), where=squared > 0), 0., 1.)


def _segment_polygon_distance(start, end, polygon):
    """Exact nearest distance and path fraction for each centreline segment."""
    travel = end - start
    best = np.where(polygon_mask(start, polygon), 0., np.inf)
    fraction = np.zeros(len(start))
    coordinates = np.asarray(polygon)
    for a, b in zip(coordinates, np.roll(coordinates, -1, axis=0)):
        edge = b - a
        along = _project_fraction(a, start, travel)
        vertex_distance = np.linalg.norm(start + along[:, None] * travel - a, axis=1)
        for distance, sample in (
            (vertex_distance, along),
            (np.linalg.norm(start - a - _project_fraction(start, a, edge)[:, None] * edge, axis=1), 0.),
            (np.linalg.norm(end - a - _project_fraction(end, a, edge)[:, None] * edge, axis=1), 1.),
        ):
            closer = distance < best
            fraction = np.where(closer, sample, fraction)
            best = np.minimum(best, distance)

        denominator = _cross(travel, edge)
        nonparallel = denominator != 0
        entrance = np.divide(_cross(a - start, edge), denominator,
                             out=np.zeros_like(fraction), where=nonparallel)
        edge_fraction = np.divide(_cross(a - start, travel), denominator,
                                  out=np.zeros_like(fraction), where=nonparallel)
        contact = (nonparallel & (entrance >= 0) & (entrance <= 1)
                   & (edge_fraction >= 0) & (edge_fraction <= 1) & (best > 0))
        fraction = np.where(contact, entrance, fraction)
        best = np.where(contact, 0., best)
    return best, fraction


def _poses(positions, yaw):
    positions, yaw = np.asarray(positions, dtype=float), np.asarray(yaw, dtype=float)
    if (yaw.ndim != 1 or len(yaw) == 0 or positions.shape != (len(yaw), 2)
            or not np.isfinite(positions).all() or not np.isfinite(yaw).all()):
        raise ValueError("expected nonempty finite xy positions and matching unwrapped yaw")
    return positions, yaw


def _active_segments(enabled, count):
    if enabled is None:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    enabled = np.asarray(enabled)
    if enabled.shape not in ((count,), (count - 1,)) or (enabled.size and enabled.dtype.kind != "b"):
        raise ValueError("expected one effective blade flag per sample or interval")
    starts = np.flatnonzero(enabled)
    return starts, np.minimum(starts + 1, count - 1)


def minimum_clearance(positions, yaw, times, regions: RegionSet, robot: RobotSpec,
                      clearance_m: float, enabled=None) -> ClearanceResult:
    """Certify a piecewise-linear xy and unwrapped-yaw trace against its regions.

    Body distances are zero for intersection or containment in forbidden
    ground. Blade distances are signed clearances from the disc to an explicit
    cutter keepout. A true sample flag applies until the next sample, with the
    terminal point included for a true terminal flag. The interval closure
    supplies the infimum for an active half-open interval. Reachability checks
    may omit blade activation. An unresolved status preserves an ambiguous bound.

    The result identifies the constraint with the highest severity, then the
    smallest lower bound relative to its requirement. For the body, the time
    identifies the closest evaluated pose and conservatism is its distance above
    the lower bound. For the cutter, time identifies the minimum on the closure.
    """
    positions, yaw = _poses(positions, yaw)
    times = np.asarray(times, dtype=float)
    if times.shape != yaw.shape or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("expected finite, strictly increasing clearance times")
    if not np.isfinite(clearance_m) or clearance_m <= 0:
        raise ValueError("expected a positive body clearance")
    starts, ends = _active_segments(enabled, len(times))
    results = []
    size = (robot.length_m, robot.width_m)
    for region in regions.regions:
        if region.kind in ("drivable", "solid"):
            bound, observed, time = _body_minimum(positions, yaw, times, size, region)
            status = ("violation" if observed < clearance_m - _NUMERIC_M else
                      "unresolved" if bound < clearance_m - _NUMERIC_M else "clear")
            results.append(ClearanceResult(status, bound, time, region.id, observed - bound,
                                           observed, "body", clearance_m))
        elif region.kind == "cutter_forbidden" and len(starts):
            distance, fraction = _segment_polygon_distance(positions[starts], positions[ends],
                                                           region.polygon_xy_m)
            index = int(np.argmin(distance))
            gap = float(distance[index] - robot.blade_radius_m)
            t0, t1 = times[starts[index]], times[ends[index]]
            time = float(t0 + fraction[index] * (t1 - t0))
            status = "violation" if gap < -_NUMERIC_M else "clear"
            results.append(ClearanceResult(status, gap, time, region.id, 0., gap, "cutter", 0.))
    rank = {"violation": 0, "unresolved": 1, "clear": 2}
    return min(results, key=lambda result: (rank[result.status],
                                            result.lower_bound_m - result.required_m,
                                            result.time_s, result.object_id))
