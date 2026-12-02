"""Routes for the enclosed lawn, including a reserved final perimeter pass."""

from dataclasses import replace
from math import pi

import numpy as np

from .contracts_v2 import HeroSpec, Pose
from .coverage_v2 import TargetGrid
from .hero_motion import RouteBuilder, Segment
from .regions import resolve_regions

DOG_ROW = "interior-dog-row"
RESERVED_BAND_M = .32
_NORTH_ROW_Y = .60
_INFIELD_END_X = 1.90
_OTHER_ROW_END_X = 1.94
_EDGE_INSET_M = .305
_CORNER_RADIUS_M = .35


def perimeter_band(spec: HeroSpec, grid: TargetGrid) -> np.ndarray:
    """Lock the perimeter band from geometry and the grid before executing any route."""
    boundary = next(region for region in resolve_regions(spec).regions if region.kind == "drivable")
    points = np.array(boundary.polygon_xy_m)
    if len(points) != 4 or len(np.unique(points[:, 0])) != 2 or len(np.unique(points[:, 1])) != 2:
        raise ValueError("the enclosed lawn requires an axis-aligned rectangular boundary")
    west, south = points.min(axis=0)
    east, north = points.max(axis=0)
    x_inset = np.minimum(grid.x_m - west, east - grid.x_m)
    y_inset = np.minimum(grid.y_m - south, north - grid.y_m)
    return grid.target_mask & (np.minimum(x_inset[None, :], y_inset[:, None]) < RESERVED_BAND_M)


def interior_legs(spec: HeroSpec) -> tuple[Segment, ...]:
    """Mow the interior, crossing between obstacle fragments with the cutter off."""
    route = RouteBuilder(resolve_regions(spec).initial_pose)
    route.go(_INFIELD_END_X, _NORTH_ROW_Y, .27, True, DOG_ROW)

    # The next row runs into the brick bed. Move round its north face
    # to reach the cut fragment on its west side.
    route.go(_OTHER_ROW_END_X, .35, .19, False, "planter-row-entry")
    route.go(-.36, .35, .25, True, "planter-east-cut")
    route.reverse(.09, "planter-east-back-out")
    route.go(-.27, _NORTH_ROW_Y, .18, False, "planter-bypass-east")
    route.go(-1.43, _NORTH_ROW_Y, .21, False, "planter-bypass-north")
    route.go(-1.43, .35, .18, False, "planter-bypass-west")
    route.go(-_OTHER_ROW_END_X, .35, .24, True, "planter-west-cut")
    route.go(-_OTHER_ROW_END_X, .11, .17, False, "planter-left-row-entry")
    route.go(-1.34, .11, .24, True, "planter-left-middle")
    route.reverse(.09, "planter-left-back-out")
    route.go(-1.43, -.15, .17, False, "planter-left-row-change")
    route.go(-_OTHER_ROW_END_X, -.15, .24, True, "planter-left-lower")

    # Below the bed, cut approaching the toy's west face and leave wide
    # enough staging points to pivot clear of both solids.
    route.go(-_OTHER_ROW_END_X, -.40, .17, False, "toy-row-entry")
    route.go(.34, -.40, .26, True, "toy-west-cut")
    route.reverse(.08, "toy-west-back-out")
    route.go(.26, -.15, .17, False, "toy-bypass-west")
    route.go(-.36, -.15, .22, True, "between-obstacles-cut")
    route.reverse(.09, "between-obstacles-back-out")
    route.go(-.27, .11, .17, False, "toy-bypass-centre")
    route.go(_OTHER_ROW_END_X, .11, .23, True, "toy-north-cut")

    route.go(_OTHER_ROW_END_X, -.15, .17, False, "toy-right-row-entry")
    route.go(1.25, -.15, .23, True, "toy-east-upper-cut")
    route.reverse(.09, "toy-east-back-out")
    route.go(1.34, -.40, .17, False, "toy-east-row-change")
    route.go(_OTHER_ROW_END_X, -.40, .23, True, "toy-east-lower-cut")
    route.go(_OTHER_ROW_END_X, -.625, .17, False, "lower-infield-entry")
    route.go(-_OTHER_ROW_END_X, -.625, .27, True, "lower-infield-cut")
    return tuple(route.segments)


def recovery_legs(spec: HeroSpec, pose: Pose, grid: TargetGrid, pending: np.ndarray) -> tuple[Segment, ...]:
    """Return to just the measured uncut interval on the interrupted row."""
    if pending.shape != grid.target_mask.shape or np.any(pending & ~grid.target_mask):
        raise ValueError("pending recovery must be a mask on the fixed grass target")
    _, columns = np.nonzero(pending)
    if not len(columns):
        return ()
    lower, upper = np.clip(grid.x_m[[columns.min(), columns.max()]], -_INFIELD_END_X, _INFIELD_END_X)
    if lower == upper:
        lower = max(-_INFIELD_END_X, lower - .01)
        upper = min(_INFIELD_END_X, upper + .01)
    route = RouteBuilder(pose)
    route.go(-_OTHER_ROW_END_X, _NORTH_ROW_Y, .25, False, "recovery-avoidance-west-transit")
    route.go(lower, _NORTH_ROW_Y, .25, False, "recovery-avoidance-entry")
    route.go(upper, _NORTH_ROW_Y, .23, True, "recovery-avoidance-cut")
    return tuple(route.segments)


def edge_legs(spec: HeroSpec, pose: Pose) -> tuple[Segment, ...]:
    """Join the inset contour tangentially and drive one closed cutting circuit."""
    half_x, half_y = 2.40, 1.10
    a, b = half_x - _EDGE_INSET_M, half_y - _EDGE_INSET_M
    r = _CORNER_RADIUS_M
    start_x = 1.60
    route = RouteBuilder(pose)
    if abs(route.y - _NORTH_ROW_Y) > 1e-9:
        # A fresh interior run ends at the southwest staging point. With
        # recovery it already ends on the northern cross-yard corridor.
        route.go(-_OTHER_ROW_END_X, _NORTH_ROW_Y, .25, False, "trim-entry-west-transit")
    route.go(start_x + r, b - r - .06, .21, False, "trim-entry-approach")
    route.go(start_x + r, b - r, .19, False, "trim-entry-tangent")
    route.arc(r, pi / 2, "trim-entry-arc")
    route.segments[-1] = replace(route.segments[-1], blade_command=False)

    route.go(-a + r, b, .24, True, "trim-north")
    route.arc(r, pi / 2, "trim-northwest")
    route.go(-a, -b + r, .24, True, "trim-west")
    route.arc(r, pi / 2, "trim-southwest")
    route.go(a - r, -b, .24, True, "trim-south")
    route.arc(r, pi / 2, "trim-southeast")
    route.go(a, b - r, .24, True, "trim-east")
    route.arc(r, pi / 2, "trim-northeast")
    route.go(start_x, b, .19, True, "trim-close")
    return tuple(route.segments)
