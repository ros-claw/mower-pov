"""Fixed target geometry and an independent raster of effective cutter contact."""

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..contracts import Trajectory
from .regions import RegionSet, target_mask
from .resolve import canonical_digest

if TYPE_CHECKING:
    from .contracts_v2 import HeroSpec
    from .reachability import CoverageReference


@dataclass(frozen=True)
class TargetGrid:
    resolution_m: float
    x_m: np.ndarray
    y_m: np.ndarray
    target_mask: np.ndarray
    target_id: str


@dataclass(frozen=True)
class CoverageResult:
    target_id: str
    reference_id: str
    resolution_m: float
    target_area_m2: float
    target_cut_area_m2: float
    target_fraction_cut: float
    reference_area_m2: float
    reference_cut_area_m2: float
    reference_fraction_cut: float
    proven_unreachable_area_m2: float
    unknown_area_m2: float
    repeat_area_m2: float
    largest_residual_m2: float


def _frozen_array(values):
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def build_target_grid(regions: RegionSet, resolution: float) -> TargetGrid:
    """Use canvas-aligned cell centers and allocate only the target bounding box."""
    if not np.isfinite(resolution) or not .002 <= resolution <= .1:
        raise ValueError("coverage resolution must be within 2 to 100 mm")
    material = [shape for shape in regions.regions if shape.kind in {"target", "grass", "paving", "solid"}]
    target_id = canonical_digest({"version": 1, "world_size": regions.world_size,
                                  "material": [asdict(shape) for shape in sorted(material, key=lambda s: s.id)]})
    vertices = np.array([xy for shape in material if shape.kind == "target" for xy in shape.polygon_xy_m])
    origin = -np.asarray(regions.world_size) / 2
    extent = np.ceil(np.asarray(regions.world_size) / resolution).astype(int)
    start = np.clip(np.floor((vertices.min(axis=0) - origin) / resolution).astype(int), 0, extent)
    stop = np.clip(np.ceil((vertices.max(axis=0) - origin) / resolution).astype(int), start, extent)
    if int(np.prod(stop - start)) > 8_000_000:
        raise ValueError("coverage crop exceeds eight million cells")
    x, y = (origin[axis] + (np.arange(start[axis], stop[axis]) + .5) * resolution for axis in range(2))
    xx, yy = np.meshgrid(x, y)
    mask = target_mask(regions, np.stack((xx, yy), axis=-1).reshape(-1, 2)).reshape(xx.shape)
    return TargetGrid(float(resolution), _frozen_array(x), _frozen_array(y), _frozen_array(mask), target_id)


def _active_segments(trajectory):
    """Collapse stationary and straight runs of the sampled center path."""
    xy, enabled = trajectory.position_m[:, :2], trajectory.blade_enabled
    begin = 0
    while begin < len(xy):
        if not enabled[begin]:
            begin += 1
            continue
        end = min(begin + 1, len(xy) - 1)
        direction = xy[end] - xy[begin]
        while end + 1 < len(xy) and enabled[end]:
            step = xy[end + 1] - xy[end]
            if np.any(step):
                if not np.any(direction):
                    direction = step
                else:
                    offset = xy[end + 1] - xy[begin]
                    cross = direction[0] * offset[1] - direction[1] * offset[0]
                    if direction @ step < 0 or abs(cross) > 1e-12 * np.linalg.norm(direction):
                        break
            end += 1
        yield begin, end
        # A final active sample is already part of a sweep ending there.
        if end == len(xy) - 1:
            break
        begin = end


def _sweep(trajectory, grid, radius, *, measure_repeat=False):
    xy, enabled = trajectory.position_m[:, :2], trajectory.blade_enabled
    cut = np.zeros_like(grid.target_mask)
    repeated = np.zeros_like(cut) if measure_repeat else None
    last_end = np.full(cut.shape, -1, dtype=np.int32) if measure_repeat else None
    radius2 = radius ** 2
    for begin, end in _active_segments(trajectory):
        start_xy, end_xy = xy[begin], xy[end]
        low, high = np.minimum(start_xy, end_xy) - radius, np.maximum(start_xy, end_xy) + radius
        col0, col1 = np.searchsorted(grid.x_m, low[0]), np.searchsorted(grid.x_m, high[0], side="right")
        row0, row1 = np.searchsorted(grid.y_m, low[1]), np.searchsorted(grid.y_m, high[1], side="right")
        local = np.s_[row0:row1, col0:col1]
        candidates = grid.target_mask[local]
        if not measure_repeat:
            candidates = candidates & ~cut[local]
        row, col = np.nonzero(candidates)
        if not len(row):
            continue
        row, col = row + row0, col + col0
        x, y = grid.x_m[col] - start_xy[0], grid.y_m[row] - start_xy[1]
        dx, dy = end_xy - start_xy
        length2 = dx * dx + dy * dy
        at_end = (x - dx) ** 2 + (y - dy) ** 2 <= radius2
        if length2:
            along = (x * dx + y * dy) / length2
            closest = np.clip(along, 0., 1.)
            distance2 = (x - closest * dx) ** 2 + (y - closest * dy) ** 2
            hit = distance2 <= radius2
            if not enabled[end]:
                hit &= (along < 1.) | (distance2 < radius2)
        else:
            hit = at_end
        hit_row, hit_col = row[hit], col[hit]
        if measure_repeat:
            repeated[hit_row, hit_col] |= cut[hit_row, hit_col] & (last_end[hit_row, hit_col] != begin)
            ongoing = at_end & hit
            last_end[row[ongoing], col[ongoing]] = end
        cut[hit_row, hit_col] = True
    return cut, repeated


def swept_target_mask(trajectory: Trajectory, grid: TargetGrid, radius: float) -> np.ndarray:
    """Return ROI cells touched by the actual, active centered cutter disc."""
    return _sweep(trajectory, grid, radius)[0]


def _largest_component(mask):
    """Count the largest group of cells joined by a shared edge."""
    residual = np.pad(mask, 1).ravel()
    width = mask.shape[1] + 2
    largest = 0
    for cell in np.flatnonzero(residual).tolist():
        if not residual[cell]:
            continue
        residual[cell] = False
        pending = [cell]
        count = 0
        while pending:
            current = pending.pop()
            count += 1
            for neighbor in (current - 1, current + 1, current - width, current + width):
                if residual[neighbor]:
                    residual[neighbor] = False
                    pending.append(neighbor)
        largest = max(largest, count)
    return largest


def evaluate_coverage(spec: "HeroSpec", trajectory: Trajectory, reference: "CoverageReference") -> CoverageResult:
    grid = reference.grid
    cut, repeat = _sweep(trajectory, grid, spec.robot.blade_radius_m, measure_repeat=True)
    total = int(np.count_nonzero(grid.target_mask))
    achieved = int(np.count_nonzero(reference.achievable_mask))
    cut_total = int(np.count_nonzero(cut))
    cut_achieved = int(np.count_nonzero(cut & reference.achievable_mask))
    area = grid.resolution_m ** 2
    return CoverageResult(grid.target_id, reference.reference_id, grid.resolution_m,
                          total * area, cut_total * area, cut_total / total if total else 0.,
                          achieved * area, cut_achieved * area, cut_achieved / achieved if achieved else 0.,
                          np.count_nonzero(reference.proven_unreachable_mask) * area,
                          np.count_nonzero(reference.unknown_mask) * area, np.count_nonzero(repeat) * area,
                          _largest_component(grid.target_mask & ~cut) * area)


def convergence_report(spec: "HeroSpec", trajectory: Trajectory, regions: RegionSet, witnesses,
                       resolutions_m=(.010, .005, .002), *, area_tolerance_m2=.01,
                       coverage_tolerance_pp=.5) -> dict:
    """Rebuild and compare ROI rasters at common, fixed physical resolutions."""
    from .reachability import build_reference

    levels = tuple(resolutions_m)
    if len(levels) < 2 or any(not a > b for a, b in zip(levels, levels[1:])):
        raise ValueError("coverage resolutions must decrease strictly from coarse to fine")
    if not np.isfinite(area_tolerance_m2) or area_tolerance_m2 <= 0:
        raise ValueError("area tolerance must be finite and positive")
    if not np.isfinite(coverage_tolerance_pp) or coverage_tolerance_pp <= 0:
        raise ValueError("coverage tolerance in percentage points must be finite and positive")
    witnesses = tuple(witnesses)
    reports = [asdict(evaluate_coverage(spec, trajectory, build_reference(spec, regions, witnesses, resolution)))
               for resolution in levels]
    fields = [name for name in reports[0] if name.endswith("_m2")]
    changes = {name: abs(reports[-1][name] - reports[-2][name]) for name in fields}
    coverage_changes = {name: 100 * abs(reports[-1][name] - reports[-2][name])
                        for name in ("target_fraction_cut", "reference_fraction_cut")}
    stable = max(changes.values()) <= area_tolerance_m2 and max(coverage_changes.values()) <= coverage_tolerance_pp
    return {"status": "STABLE" if stable else "UNSTABLE",
            "tolerance_m2": area_tolerance_m2, "coverage_tolerance_pp": coverage_tolerance_pp,
            "levels": reports, "last_step_area_change_m2": changes, "last_step_coverage_change_pp": coverage_changes}
