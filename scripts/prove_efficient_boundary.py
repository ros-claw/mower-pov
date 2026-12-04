"""Bound blade reach from the convex lawn and chassis clearance at every heading."""

import argparse
from itertools import combinations
from math import hypot, pi
from pathlib import Path

import numpy as np

from mower_pov.cases.coverage_v2 import swept_target_mask
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.irregular_routes import _boundary
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json


_ROUNDING_M = 1e-8


def _within_blade_reach(points, normals, limits, corners, radius):
    inside = np.all(np.einsum("ni,ki->nk", points, normals) >= limits - _ROUNDING_M, axis=1)
    for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        edge = end - start
        length_squared = edge @ edge
        if length_squared <= _ROUNDING_M ** 2:
            continue
        offset = points - start
        fraction = np.clip(np.einsum("ni,i->n", offset, edge) / length_squared, 0, 1)
        gap = offset - fraction[:, None] * edge
        inside |= np.sum(gap * gap, axis=1) <= (radius + _ROUNDING_M) ** 2
    return inside


def boundary_exclusion(spec, lawn, grid, heading_samples):
    """Return cells unreachable even if the mower could choose any static lawn pose."""
    _, _, normals, offsets = _boundary(lawn)
    half_length, half_width = spec.robot.length_m / 2, spec.robot.width_m / 2
    body_radius = hypot(half_length, half_width)
    angle_step = pi / heading_samples
    # The rectangle repeats every pi radians. Rotation to the nearest sample
    # moves each point of the body by at most radius times half a sample step.
    # Relaxing each supporting half-plane by this amount keeps every feasible
    # center. Expanding that polygon by the blade disc then bounds its cut.
    heading_allowance = body_radius * angle_step / 2
    possible_rotation_inset = body_radius + spec.clearance_m
    strict_inset = min(half_length, half_width) + spec.clearance_m - spec.robot.blade_radius_m
    excluded = np.zeros_like(grid.target_mask)
    near_boundary = np.zeros_like(grid.target_mask)
    for (nx, ny), offset in zip(normals, offsets, strict=True):
        distance = nx * grid.x_m + ny * grid.y_m[:, None] - offset
        near_boundary |= distance < possible_rotation_inset
        # The blade cannot reach beyond the minimum cross-section at any heading.
        excluded |= distance < strict_inset - _ROUNDING_M
    excluded &= grid.target_mask
    row, col = np.nonzero(grid.target_mask & near_boundary & ~excluded)
    cells = np.column_stack((grid.x_m[col], grid.y_m[row]))
    still_excluded = np.arange(len(cells))
    pairs = np.array(list(combinations(range(len(normals)), 2)))
    pairs = pairs[abs(np.linalg.det(normals[pairs])) > 1e-10]
    solve = np.linalg.inv(normals[pairs])

    for heading in np.arange(heading_samples) * angle_step:
        forward = np.array([np.cos(heading), np.sin(heading)])
        lateral = forward[::-1] * [-1, 1]
        support = half_length * abs(normals @ forward) + half_width * abs(normals @ lateral)
        limits = offsets + support + spec.clearance_m - heading_allowance - _ROUNDING_M
        intersections = np.einsum("nij,nj->ni", solve, limits[pairs])
        corners = intersections[np.all(intersections @ normals.T >= limits - _ROUNDING_M, axis=1)]
        if len(corners) < 3:
            raise ValueError("the relaxed heading domain must be a nondegenerate convex polygon")
        centered = corners - corners.mean(axis=0)
        corners = corners[np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))]
        reachable = _within_blade_reach(cells[still_excluded], normals, limits, corners,
                                       spec.robot.blade_radius_m)
        still_excluded = still_excluded[~reachable]
    excluded[row[still_excluded], col[still_excluded]] = True
    return excluded, heading_allowance


def prove(run, case_id, resolutions, heading_samples):
    spec, trace, verdict = load_episode(run, case_id)
    episode = run / "episodes" / case_id
    course = read_json(episode / "continuous-course.json")
    if not verdict["passed"] or not course["travelling_footprint_stayed_in_lawn_while_cutting"]:
        raise ValueError("expected a passing episode with a certified cutting footprint on its lawn")
    regions = resolve_regions(spec)
    lawn = resolve_regions(lawn_spec(spec))
    results = []
    for resolution in resolutions:
        reference = build_reference(spec, regions, [], resolution)
        grid = reference.grid
        if grid.target_id != verdict["metrics"]["target_id"]:
            raise ValueError("episode and proof target identities differ")
        observed = swept_target_mask(trace.trajectory, grid, spec.robot.blade_radius_m)
        boundary, allowance = boundary_exclusion(spec, lawn, grid, heading_samples)
        original = reference.proven_unreachable_mask
        excluded = original | boundary
        if np.any(observed & excluded):
            raise ValueError(f"executed blade sweep contradicts the exclusion at {resolution:g} m")
        total_count = int(grid.target_mask.sum())
        upper_count = total_count - int(excluded.sum())
        cut_count = int(observed.sum())
        area = resolution ** 2
        results.append({
            "resolution_m": resolution,
            "target_id": grid.target_id,
            "target_area_m2": total_count * area,
            "measured_sweep_area_m2": cut_count * area,
            "registered_exclusion_m2": np.count_nonzero(original) * area,
            "boundary_exclusion_m2": np.count_nonzero(boundary) * area,
            "additional_boundary_exclusion_m2": np.count_nonzero(boundary & ~original) * area,
            "combined_exclusion_m2": np.count_nonzero(excluded) * area,
            "combined_upper_bound_m2": upper_count * area,
            "combined_upper_bound_fraction_of_target": upper_count / total_count,
            "unclassified_uncut_m2": (upper_count - cut_count) * area,
            "sweep_exclusion_overlap_cells": 0,
        })
    return {
        "case_id": case_id,
        "state_id": trace.state_id,
        "episode_manifest_sha256": hash_file(episode / "manifest.json"),
        "body_clearance_m": spec.clearance_m,
        "heading_samples_over_half_turn": heading_samples,
        "heading_support_relaxation_m": allowance,
        "method": ("A target cell must be at least the shortest chassis half-width plus wall clearance "
                   "minus blade radius from each wall. For other boundary cells each sampled heading "
                   "erodes the convex lawn by the rectangle's directional support. "
                   "A body's corner radius times half the heading step bounds the error for all intervening "
                   "headings. Each support plane is relaxed by that amount before giving its feasible center "
                   "polygon a blade-radius buffer. Cells outside every buffer are excluded. Walls alone "
                   "constrain this proof, with any-heading static feasibility used as an upper bound on "
                   "actual motion and solids accounted for only by the registered exclusion."),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="suite directory containing sealed episodes")
    parser.add_argument("--case", default="U05-efficient-mission", help="episode case ID")
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    parser.add_argument("--resolution", type=float, action="append", help="grid spacing in metres (repeatable)")
    parser.add_argument("--heading-samples", type=int, default=1440)
    args = parser.parse_args()
    if args.heading_samples < 2:
        parser.error("at least two heading samples are required")
    resolutions = args.resolution or [.010, .005, .002]
    report = prove(args.run, args.case, resolutions, args.heading_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
