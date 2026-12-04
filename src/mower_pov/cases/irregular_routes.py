"""Coverage rows and a tangential closing pass for the convex irregular lawn."""

from dataclasses import replace
from functools import lru_cache
from heapq import heappop, heappush
from math import acos, atan2, hypot, pi, sin, sqrt

import numpy as np

from .hero_motion import RouteBuilder
from .regions import resolve_regions


RESERVED_BAND_M = .30
DOG_ROW = .88
HEDGEHOG_ROW = -.82
_EDGE_INSET_M = .283
_FILLET_RADIUS_M = .62
_FLOW_SPEED_MPS = .30


def _boundary(regions):
    shape, = (shape for shape in regions.regions if shape.kind == "drivable")
    points = np.asarray(shape.polygon_xy_m)
    edges = np.roll(points, -1, axis=0) - points
    tangents = edges / np.linalg.norm(edges, axis=1)[:, None]
    normals = tangents[:, ::-1] * (-1, 1)
    offset = np.sum(points * normals, axis=1)
    if np.any(points @ normals.T < offset - 1e-9):
        raise ValueError("the inset contour needs a convex driving boundary")
    return points, tangents, normals, offset


def boundary_edge_distances(regions, grid):
    """Signed inward distances from ground cell centers to each side."""
    _, _, normals, offsets = _boundary(regions)
    distances = np.empty((len(normals), *grid.target_mask.shape))
    for index, ((nx, ny), offset) in enumerate(zip(normals, offsets, strict=True)):
        distances[index] = nx * grid.x_m + ny * grid.y_m[:, None] - offset
    return distances


def _intersects_box(start, stop, lower, upper):
    near, far = 0., 1.
    for origin, delta, low, high in zip(start, stop - start, lower, upper, strict=True):
        if abs(delta) < 1e-11:
            if not low < origin < high:
                return False
        else:
            left, right = sorted(((low - origin) / delta, (high - origin) / delta))
            near, far = max(near, left), min(far, right)
            if near >= far - 1e-11:
                return False
    return True


class _Course:
    def __init__(self, spec):
        regions = resolve_regions(spec)
        self.points, self.tangents, self.normals, self.offset = _boundary(regions)
        self.initial = regions.initial_pose
        self.robot = spec.robot
        self.cut_inset = RESERVED_BAND_M + spec.robot.blade_radius_m + .003
        self.rotation_inset = hypot(spec.robot.length_m, spec.robot.width_m) / 2 + spec.clearance_m + .0014
        self.side_clearance = spec.robot.width_m / 2 + spec.clearance_m + .005
        self.obstacles = []
        for shape in regions.regions:
            if shape.kind == "solid":
                vertices = np.asarray(shape.polygon_xy_m)
                self.obstacles.append((vertices.min(axis=0), vertices.max(axis=0)))
        self.keepouts = [(lower - self.rotation_inset, upper + self.rotation_inset)
                         for lower, upper in self.obstacles]
        # Small event gates belong to their cutting row. An earlier transfer
        # does not get to enter the gate diagonally from the neighboring lane.
        for shape in regions.regions:
            if shape.kind == "trigger" and "hedgehog" in shape.id:
                vertices = np.asarray(shape.polygon_xy_m)
                self.keepouts.append((vertices.min(axis=0) - .001, vertices.max(axis=0) + .001))
        self.waypoints = tuple(corner for lower, upper in self.keepouts
                               for x in (lower[0] - .001, upper[0] + .001)
                               for y in (lower[1] - .001, upper[1] + .001)
                               if np.all((corner := np.array((x, y))) @ self.normals.T
                                         >= self.offset + self.rotation_inset))

    def limits(self, fixed, axis):
        """Sweep-axis bounds of the registered inset center domain."""
        component = self.normals[:, axis]
        projection = self.offset + self.cut_inset - self.normals[:, 1-axis] * fixed
        lower, upper = component > 1e-10, component < -1e-10
        if np.any(projection[~(lower | upper)] > 1e-9):
            raise ValueError("work row lies outside the infield")
        return max(projection[lower] / component[lower]), min(projection[upper] / component[upper])

    def rows(self, height):
        left, right = self.limits(height, 0)
        blocks = sorted((lower[0] - self.rotation_inset - .002, upper[0] + self.rotation_inset + .002)
                        for lower, upper in self.obstacles
                        if lower[1] - self.side_clearance < height < upper[1] + self.side_clearance)
        fragments = []
        for start, stop in blocks:
            if start > left + .04:
                fragments.append(((left, height), (min(start, right), height)))
            left = max(left, stop)
        if left < right - .04:
            fragments.append(((left, height), (right, height)))
        return fragments

    def path(self, start, stop):
        remaining = tuple(map(np.asarray, (start, stop, *self.waypoints)))
        distances = [(0., 0, ())]
        visited = set()
        while distances:
            length, index, via = heappop(distances)
            if index == 1:
                return tuple(remaining[item] for item in via)
            if index in visited:
                continue
            visited.add(index)
            start = remaining[index]
            for other, end in enumerate(remaining):
                if other in visited or any(_intersects_box(start, end, *box) for box in self.keepouts):
                    continue
                heappush(distances, (length + hypot(*(end - start)), other, (*via, other)))
        raise ValueError("no contained, blade-off connection exists")

    def connect(self, route, target, label, *, keep_cutting=False):
        path = self.path((route.x, route.y), target)
        for point in path:
            dx, dy = point - (route.x, route.y)
            if abs(dx) + abs(dy) <= 1e-9:
                continue
            if keep_cutting:
                route.pivot(atan2(dy, dx), label + "-align", True)
            route.go(*point, _FLOW_SPEED_MPS, keep_cutting, label)


def _axis_time(distance, speed, acceleration):
    return (distance / speed + speed / acceleration if distance >= speed**2 / acceleration
            else 2 * sqrt(distance / acceleration))


def _transfer_time(course, start_pose, finish_pose):
    robot = course.robot

    def turning(old, new):
        change = (new - old + pi) % (2 * pi) - pi
        return _axis_time(abs(change), robot.max_omega_radps, robot.max_alpha_radps2)

    distance = 0.
    origin, heading = np.asarray(start_pose[:2]), start_pose[2]
    for point in course.path(origin, finish_pose[:2]):
        dx, dy = point - origin
        if abs(dx) + abs(dy) <= 1e-9:
            continue
        new_heading = atan2(dy, dx)
        distance += turning(heading, new_heading)
        distance += _axis_time(hypot(dx, dy), _FLOW_SPEED_MPS, robot.max_accel_mps2)
        origin, heading = point, new_heading
    return distance + turning(heading, finish_pose[2])


def _row_order(course, route, fragments):
    """Minimize modeled drive-and-steer time between the split spans."""
    candidates = []
    for left, right in fragments:
        for start, stop in ((left, right), (right, left)):
            heading = 0. if stop[0] > start[0] else pi
            candidates.append(((*start, heading), (*stop, heading)))
    count = len(candidates)

    @lru_cache(maxsize=None)
    def transfer(previous, following):
        start = (route.x, route.y, route.yaw) if previous == -1 else candidates[previous][1]
        return _transfer_time(course, start, candidates[following][0])

    @lru_cache(maxsize=None)
    def search(pending, previous):
        if not pending:
            return 0., ()
        options = []
        for index in range(count):
            bit = 1 << (index // 2)
            if pending & bit:
                cost, remaining = search(pending ^ bit, index)
                options.append((transfer(previous, index) + cost, (index, *remaining)))
        return min(options)

    _, order = search((1 << len(fragments)) - 1, -1)
    return tuple((candidates[index][0][:2], candidates[index][1][:2]) for index in order)


def _cut_rows(course, route, fragments, label):
    for start, stop in _row_order(course, route, fragments):
        here = np.array((route.x, route.y))
        # Short, direct reversals in the inset infield can keep cutting.
        # Connections around obstacles and longer transfers switch it off.
        nearby = hypot(*(here - start)) < .40 and not any(
            _intersects_box(here, np.asarray(start), *box) for box in course.keepouts)
        course.connect(route, start, f"{label}-entry", keep_cutting=nearby)
        if nearby:
            route.pivot(atan2(stop[1] - route.y, stop[0] - route.x), label + "-align", True)
        route.go(*stop, _FLOW_SPEED_MPS, True, label)


def _infill_solids(course, route):
    """Follow the reachable strips along solids using the short chassis dimension."""
    # The strips have orthogonal headings relative to the preceding sweeps.
    # Stage outside the turning envelope, and keep the blade off when outside
    # the infield even on a staging line that approaches the reserve.
    # The eastern strip is near the last split row. From its northern end,
    # clean both faces of the central island in a compact U before crossing.
    island, toy = sorted(course.obstacles, key=lambda box: box[0][0])
    for (lower, upper), facing_north in ((toy, True), (island, False), (island, True)):
        staged_south = lower[1] - course.rotation_inset - .001
        staged_north = upper[1] + course.rotation_inset + .001
        x = upper[0] + course.side_clearance if facing_north else lower[0] - course.side_clearance
        bottom, top = course.limits(x, 1)
        stage = [staged_south, staged_north]
        work = [max(bottom, staged_south), min(top, staged_north)]
        if not facing_north:
            stage.reverse()
            work.reverse()
        course.connect(route, (x, stage[0]), "obstacle-infill-stage")
        route.go(x, work[0], .22, False, "obstacle-infill-approach")
        route.go(x, work[1], .25, True, "obstacle-infill")
        route.go(x, stage[1], .22, False, "obstacle-infill-exit")


def interior_legs(spec):
    course = _Course(spec)
    route = RouteBuilder(course.initial)
    dog_start, dog_finish = course.rows(DOG_ROW)[0]
    route.reverse(route.x - dog_start[0], "dog-row-stage")
    route.go(*dog_finish, _FLOW_SPEED_MPS, True, "interior-dog-row")

    for y in (.64, .410):
        _cut_rows(course, route, course.rows(y), "interior-full-row")
    interrupted = [fragment for y in (.164, -.088, -.352, -.586)
                   for fragment in course.rows(y)]
    _cut_rows(course, route, interrupted, "interior-obstacle-row")
    _infill_solids(course, route)

    (hedge_west, hedge_east), = course.rows(HEDGEHOG_ROW)
    # Enter from directly north of the east endpoint. This delays the
    # arrival inside the hedgehog gate until the westbound working row.
    course.connect(route, (hedge_east[0], -.724), "hedgehog-row-stage")
    route.go(*hedge_east, .23, False, "hedgehog-row-entry")
    route.go(*hedge_west, _FLOW_SPEED_MPS, True, "interior-hedgehog-row")
    return tuple(route.segments)


def recovery_legs(spec, pose, grid, pending_by_actor):
    course = _Course(spec)
    route = RouteBuilder(pose)
    for actor, y in (("hedgehog", HEDGEHOG_ROW), ("dog", DOG_ROW)):
        mask = pending_by_actor.get(actor)
        if mask is None:
            continue
        if mask.shape != grid.target_mask.shape or np.any(mask & ~grid.target_mask):
            raise ValueError("a recovery mask must be registered on the grass grid")
        _, columns = np.nonzero(mask)
        if not len(columns):
            continue
        (west, east), = course.rows(y)
        lower = float(np.clip(grid.x_m[columns.min()], west[0], east[0]))
        upper = float(np.clip(grid.x_m[columns.max()], west[0], east[0]))
        if upper - lower < .01:
            lower = max(west[0], lower - .01)
            upper = min(east[0], upper + .01)
        start, stop = sorted((lower, upper), key=lambda x: abs(x - route.x))
        # Extend to a turnable pose if a measured tip falls inside the
        # conservative full-turn envelope of an obstacle.
        if any(_intersects_box(np.array((stop,y)), np.array((stop,y)), *box)
               for box in course.keepouts):
            stop = east[0] if stop > start else west[0]
        course.connect(route, (start, y), f"recovery-{actor}-entry")
        route.go(stop, y, _FLOW_SPEED_MPS, True, f"recovery-{actor}-cut")
    return tuple(route.segments)


def edge_legs(spec, pose, *, inset_m=_EDGE_INSET_M, fillet_radius_m=_FILLET_RADIUS_M):
    """Join a tangent through two arcs and trace one complete eight-sided lap."""
    course = _Course(spec)
    route = RouteBuilder(pose)
    normals, tangents = course.normals, course.tangents
    face_offsets = course.offset + inset_m
    joints = np.array([np.linalg.solve(normals[[i - 1, i]], face_offsets[[i - 1, i]])
                       for i in range(len(normals))])
    angles = np.arctan2(tangents[:, 1], tangents[:, 0])
    turns = (angles - np.roll(angles, 1)) % (2 * pi)
    setbacks = fillet_radius_m * np.tan(.5 * turns)
    incoming = joints - setbacks[:, None] * np.roll(tangents, 1, axis=0)
    outgoing = joints + setbacks[:, None] * tangents
    if np.any(np.sum((np.roll(incoming, -1, axis=0) - outgoing) * tangents, axis=1) <= .005):
        raise ValueError("the yard's sides do not accommodate their turning fillets")

    # Join the north side from the east, then follow the boundary
    # counter-clockwise. The lightweight merge keeps steering continuous
    # near the stone instead of pivoting where a bumper could overhang.
    north = int(np.argmin(normals[:, 1]))
    merge_radius = _FILLET_RADIUS_M
    merge_offset = outgoing[north][1] - DOG_ROW
    angle = acos(1 - merge_offset / (2 * merge_radius))
    lead = 2 * merge_radius * sin(angle)
    length = np.linalg.norm(incoming[(north + 1) % len(normals)] - outgoing[north])
    nearest = np.dot(np.array(pose[:2]) - outgoing[north], tangents[north])
    position = np.clip(nearest + lead, lead + .08, length - .04)
    start = outgoing[north] + position * tangents[north]
    if length - lead <= .32:
        raise ValueError("the north side is too short for the tangent entry")
    approach = start - lead * tangents[north] + merge_offset * normals[north]
    displacement = approach - (route.x, route.y)
    backing = -float(displacement @ tangents[north])
    heading_matches = abs((route.yaw - angles[north] + pi) % (2*pi) - pi) < 1e-8
    if heading_matches and backing > .001 and abs(displacement @ normals[north]) < 1e-8:
        # The dog strip ends westbound. Back up a few centimeters along
        # the cleared strip if the merge needs more room before the bend.
        route.reverse(backing, "trim-entry-back-up")
    else:
        course.connect(route, approach, "trim-entry-transit")
    route.pivot(angles[north], "trim-entry-align")
    route.arc(merge_radius, -angle, "trim-entry-out")
    route.arc(merge_radius, angle, "trim-entry-in")
    route.segments[-2:] = [replace(segment, blade_command=False) for segment in route.segments[-2:]]

    for step in range(len(normals)):
        edge = (north + step) % len(normals)
        corner = (edge + 1) % len(normals)
        route.go(*incoming[corner], _FLOW_SPEED_MPS, True, f"trim-edge-{edge + 1:02}")
        route.arc(fillet_radius_m, turns[corner], f"trim-corner-{corner + 1:02}")
    route.go(*start, _FLOW_SPEED_MPS, True, "trim-close")
    return tuple(route.segments)
