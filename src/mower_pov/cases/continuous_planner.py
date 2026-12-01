"""Static coverage choices for a continuous episode and its measured residual."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from math import atan2, ceil, cos, dist, pi, sin

import numpy as np

from ..controller import SPIN_DOWN_S
from ..policies.edge_coverage import NoHeroPlan
from .boundary_geometry import _project_fraction, minimum_clearance
from .combined_course import _connect, _lane_ticks
from .contracts_v2 import HeroSpec, Point, Pose, WORLD_HZ
from .coverage_v2 import build_target_grid, swept_target_mask
from .hero_motion import RouteBuilder, Segment, _segment_motion, primitive_trace
from .reachability import _solid_proof
from .regions import polygon_mask, resolve_regions


_PRIMARY_MIN_NEW_FRACTION = .80


@dataclass(frozen=True)
class RoutePlan:
    segments: tuple[Segment, ...]
    lane_ids: tuple[str, ...]
    predicted_new_cells: tuple[int, ...]
    end_pose: Pose
    nominal_duration_s: float


@dataclass(frozen=True)
class _Lane:
    id: str
    axis: int
    cross: float
    start: float
    end: float
    cells: np.ndarray

    def endpoints(self, first, last):
        if self.axis == 0:
            return (first, self.cross), (last, self.cross)
        return (self.cross, first), (self.cross, last)


def _contains(point, rectangle):
    x, y = point
    left, bottom, right, top = rectangle
    return left <= x <= right and bottom <= y <= top


def _padded(bounds, x, y):
    left, bottom, right, top = bounds
    return left - x, bottom - y, right + x, top + y


def _pose(route):
    return route.x, route.y, route.yaw


def _heading(start, end):
    return atan2(end[1] - start[1], end[0] - start[0])


def _turn_distance(a, b):
    return abs((a - b + pi) % (2 * pi) - pi)


class ContinuousPlanner:
    """Generate axis passes from geometry and route positive-gain jobs from the current pose."""

    def __init__(self, spec: HeroSpec, *, resolution_m: float = .01):
        self.spec = spec
        self.regions = resolve_regions(spec)
        self.grid = build_target_grid(self.regions, resolution_m)
        self._angle = spec.transform[2]
        self._offset = np.asarray(spec.transform[:2])
        c, s = cos(self._angle), sin(self._angle)
        self._rotation = np.array(((c, s), (-s, c)))
        row, col = np.nonzero(self.grid.target_mask)
        world = np.column_stack((self.grid.x_m[col], self.grid.y_m[row]))
        self._target_xy = (world - self._offset) @ self._rotation.T
        self._flat_cells = np.flatnonzero(self.grid.target_mask)
        if not len(world):
            raise ValueError("coverage requires nonempty nominal grass")
        target_vertices = np.asarray([xy for shape in spec.regions if shape.kind == "target"
                                      for xy in shape.polygon_xy_m])
        self._target_min = target_vertices.min(axis=0)
        self._target_max = target_vertices.max(axis=0)
        self._long_axis = int(np.argmax(self._target_max - self._target_min))
        self._bounds = {}
        for kind in ("drivable", "solid", "cutter_forbidden"):
            polygons = [np.asarray(s.polygon_xy_m) for s in spec.regions if s.kind == kind]
            self._bounds[kind] = tuple((*p.min(axis=0), *p.max(axis=0)) for p in polygons)
        self._clearance_pad = spec.clearance_m + .002
        rotor_safe = float(np.hypot(spec.robot.length_m, spec.robot.width_m) / 2 + self._clearance_pad)
        self._pivot_drive = _padded(self._bounds["drivable"][0], -rotor_safe, -rotor_safe)
        self._pivot_boxes = tuple(_padded(box, rotor_safe, rotor_safe) for box in self._bounds["solid"])

    def _local_pose(self, pose):
        xy = (np.asarray(pose[:2]) - self._offset) @ self._rotation.T
        return float(xy[0]), float(xy[1]), float(pose[2] - self._angle)

    def _world_pose(self, pose):
        xy = np.asarray(pose[:2]) @ self._rotation + self._offset
        return float(xy[0]), float(xy[1]), float(pose[2] + self._angle)

    def _lane_ranges(self, axis, cross):
        robot = self.spec.robot
        half = np.array((robot.length_m, robot.width_m)) / 2 + self._clearance_pad
        if axis == 1:
            half = half[::-1]
        drive = _padded(self._bounds["drivable"][0], -half[0], -half[1])
        side = 1 - axis
        if not drive[side] <= cross <= drive[2 + side]:
            return
        fringe = min(.025, robot.blade_radius_m / 4)
        start = max(float(self._target_min[axis] - fringe), drive[axis])
        end = min(float(self._target_max[axis] + fringe), drive[2 + axis])
        if end - start < .025:
            return
        blockers = [_padded(box, *half) for box in self._bounds["solid"]]
        blade = robot.blade_radius_m + .002
        blockers.extend(_padded(box, blade, blade) for box in self._bounds["cutter_forbidden"])
        intervals = sorted((b[axis], b[2 + axis]) for b in blockers if b[side] < cross < b[2 + side])
        for left, right in intervals:
            if left >= end:
                break
            if min(left, end) - start >= .025:
                yield float(start), float(left)
            start = max(start, right)
        if end - start >= .025:
            yield float(start), float(end)

    def _lane_library(self, axes, pitch, edge_inset):
        radius = self.spec.robot.blade_radius_m
        for axis in axes:
            side = 1 - axis
            low, high = self._target_min[side], self._target_max[side]
            inset = min(edge_inset, (high - low) / 2)
            centers = np.linspace(low + inset, high - inset, 1 + ceil((high - low - 2 * inset) / pitch))
            if len(axes) > 1:
                # Tangent passes reclaim the straight sides of static keepouts.
                half = self.spec.robot.width_m / 2 + self._clearance_pad
                tangents = [edge for box in self._bounds["solid"]
                            for edge in (box[side] - half, box[2 + side] + half)]
                tangents += [edge for box in self._bounds["cutter_forbidden"]
                             for edge in (box[side] - radius - .002, box[2 + side] + radius + .002)]
                nearby = [value for value in tangents if low - radius < value < high + radius]
                centers = np.unique(np.r_[centers, nearby])
            label = ("horizontal", "vertical")[axis]
            for i, cross in enumerate(centers):
                for j, (start, end) in enumerate(self._lane_ranges(axis, cross)):
                    x = self._target_xy[:, axis]
                    y = self._target_xy[:, side]
                    outside = np.maximum(np.maximum(start - x, x - end), 0.)
                    cells = np.flatnonzero(outside ** 2 + (y - cross) ** 2 < (radius - 1e-8) ** 2)
                    if len(cells):
                        yield _Lane(f"{label}-{i + 1:02d}-{j + 1}", axis, float(cross), start, end, cells)

    @cached_property
    def _primary_lanes(self):
        radius = self.spec.robot.blade_radius_m
        return tuple(self._lane_library((self._long_axis,), 1.85 * radius, .72 * radius))

    @cached_property
    def _recovery_lanes(self):
        radius = self.spec.robot.blade_radius_m
        return tuple(self._lane_library((0, 1), .72 * radius, .4 * radius))

    @cached_property
    def _proven_unreachable(self):
        proven = _solid_proof(self.spec, self.regions, self.grid)
        row, col = np.nonzero(self.grid.target_mask)
        world = np.column_stack((self.grid.x_m[col], self.grid.y_m[row]))
        for shape in self.regions.regions:
            if shape.kind == "cutter_forbidden":
                polygon = np.asarray(shape.polygon_xy_m)
                inside = polygon_mask(world, polygon)
                # A cutter may touch the keepout boundary at tangency.
                for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
                    edge = end - start
                    projection = start + _project_fraction(world, start, edge)[:, None] * edge
                    inside &= np.linalg.norm(world - projection, axis=1) > 1e-10
                proven[row, col] |= inside
        return proven

    def _validate_cut(self, actual_cut):
        cut = np.asarray(actual_cut)
        if cut.shape != self.grid.target_mask.shape or cut.dtype != bool:
            raise ValueError("actual cut must be a boolean mask on the planner's fixed target grid")
        return cut

    def uncovered_areas(self, actual_cut: np.ndarray) -> dict[str, float]:
        """Measure the remaining nominal grass against static exclusion proofs."""
        residual = self.grid.target_mask & ~self._validate_cut(actual_cut)
        cell_area = self.grid.resolution_m ** 2
        return {
            "proven_unreachable_area_m2": np.count_nonzero(residual & self._proven_unreachable) * cell_area,
            "unknown_area_m2": np.count_nonzero(residual & ~self._proven_unreachable) * cell_area,
        }

    def _safe_step(self, pose, segments):
        # A straight primitive or pivot traces exactly one linear pose interval.
        # For arcs preserve the ordinary world-tick samples used by the replay.
        start = self._world_pose(pose)
        xy, yaw, active = [start[:2]], [start[2]], []
        for segment in segments:
            if segment.kind == "arc":
                points, turns, _, _ = _segment_motion((*xy[-1], yaw[-1]), segment, self.spec.robot)
                xy.extend(points[1:])
                yaw.extend(turns[1:])
                active.extend([segment.blade_command] * (len(points) - 1))
            else:
                direction = -1 if segment.kind == "reverse" else 1
                x, y = xy[-1]
                heading = yaw[-1]
                if segment.kind == "pivot":
                    heading += segment.amount
                else:
                    x += direction * segment.amount * cos(heading)
                    y += direction * segment.amount * sin(heading)
                xy.append((x, y))
                yaw.append(heading)
                active.append(segment.blade_command)
        result = minimum_clearance(xy, yaw, np.arange(len(xy), dtype=float), self.regions,
                                   self.spec.robot, self.spec.clearance_m, np.asarray(active, bool))
        return result.safe

    def _turn(self, pose, entry, exit_point, label):
        heading = _heading(entry, exit_point)
        if abs(_turn_distance(heading, pose[2]) - pi) > 1e-7:
            return None
        dx, dy = entry[0] - pose[0], entry[1] - pose[1]
        along = dx * cos(pose[2]) + dy * sin(pose[2])
        across = -dx * sin(pose[2]) + dy * cos(pose[2])
        if abs(along) > 1e-7 or abs(across) < .05:
            return None
        delta = pi if across > 0 else -pi
        route = RouteBuilder(pose)
        route.segments.append(Segment("arc", delta, .8, False, label, abs(across) / 2))
        route.x, route.y, route.yaw = *entry, pose[2] + delta
        return route

    def _staging(self, point: Point, heading: float, *, backward_only=False):
        for offset in (0., -.055, .055, -.11, .11, -.18, .18, -.28, .28, -.45, .45):
            if backward_only and offset > 0:
                continue
            shifted = (point[0] + offset * cos(heading), point[1] + offset * sin(heading))
            if (_contains(shifted, self._pivot_drive)
                    and not any(_contains(shifted, box) for box in self._pivot_boxes)):
                yield shifted, offset

    def _via(self, pose, entry, exit_point, label):
        heading = _heading(entry, exit_point)
        sources = list(self._staging(pose[:2], pose[2]))[:3]
        goals = list(self._staging(entry, heading, backward_only=True))[:3]
        for source, offset in sources:
            for goal, _ in goals:
                try:
                    waypoints = _connect(source, goal, self._pivot_boxes, self._pivot_drive)
                except NoHeroPlan:
                    continue
                route = RouteBuilder(pose)
                if offset < 0:
                    route.reverse(-offset, label)
                elif offset > 0:
                    route.go(*source, .30, False, label)
                for point in (*waypoints, entry):
                    route.go(*point, .30, False, label)
                yield route

    def _step_options(self, pose, entry, exit_point, name):
        label = name + "-transfer"
        if turn := self._turn(pose, entry, exit_point, label):
            turn.go(*exit_point, .30, True, name)
            yield turn
        route = RouteBuilder(pose)
        route.go(*entry, .30, False, label)
        route.go(*exit_point, .30, True, name)
        yield route
        for routed in self._via(pose, entry, exit_point, label):
            routed.go(*exit_point, .30, True, name)
            yield routed

    def _remaining_span(self, lane, cells):
        # Project still-uncut cells onto the candidate centerline, including the
        # cap cells whose projected centers lie beyond the admissible line.
        axis = self._target_xy[cells, lane.axis]
        low, high = np.clip((axis.min(), axis.max()), lane.start, lane.end)
        return max(lane.start, float(low) - .045), min(lane.end, float(high) + .045)

    def _ranked(self, pose, lanes, cut, *, recovery):
        moves = []
        for lane in lanes:
            cells = lane.cells[~cut[lane.cells]]
            if not len(cells):
                continue
            if not recovery and len(cells) < _PRIMARY_MIN_NEW_FRACTION * len(lane.cells):
                continue
            first, last = self._remaining_span(lane, cells) if recovery else (lane.start, lane.end)
            if last <= first + 1e-9:
                continue
            endpoints = lane.endpoints(first, last)
            for entry, exit_point in (endpoints, endpoints[::-1]):
                transit = dist(pose[:2], entry)
                angle = _turn_distance(_heading(entry, exit_point), pose[2])
                cost = 1.25 + (transit + last - first) / self.spec.robot.max_speed_mps
                cost += angle / self.spec.robot.max_omega_radps
                moves.append((-len(cells) / cost, transit, lane.id, entry, exit_point, cells))
        return sorted(moves, key=lambda option: option[:5])

    @staticmethod
    def _settle_ticks(ticks, active):
        ticks += ceil(SPIN_DOWN_S * WORLD_HZ) if active else 0
        return 8 + (-ticks % 8) + ticks

    def _extend(self, pose, initial_cut, lanes, time_left_s, *, recovery, opening=()):
        cut = self._validate_cut(initial_cut).ravel()[self._flat_cells]
        segments = list(opening)
        lane_ids, new_cells = [], []
        active = bool(segments and segments[-1].blade_command)
        ticks = _lane_ticks(segments, self.spec.robot, False)
        budget = max(0, int(time_left_s * WORLD_HZ))
        target_fraction = max(.997, self.spec.min_coverage) if recovery else 1.
        phase = "recovery" if recovery else "primary"
        while np.count_nonzero(cut) < target_fraction * len(cut) and ticks < budget:
            selected = None
            for _, _, lane_id, entry, exit_point, cells in self._ranked(pose, lanes, cut, recovery=recovery):
                label = f"{phase}-{lane_id}"
                for step in self._step_options(pose, entry, exit_point, label):
                    step_ticks = _lane_ticks(step.segments, self.spec.robot, active)
                    if (self._settle_ticks(ticks + step_ticks, True) <= budget
                            and self._safe_step(pose, step.segments)):
                        selected = step, lane_id, cells, step_ticks
                        break
                if selected is not None:
                    break
            if selected is None:
                break
            step, lane_id, cells, step_ticks = selected
            cut[cells] = True
            pose = _pose(step)
            active = True
            ticks += step_ticks
            segments.extend(step.segments)
            lane_ids.append(lane_id)
            new_cells.append(int(len(cells)))
        duration = self._settle_ticks(ticks, active) / WORLD_HZ if segments else 0.
        return RoutePlan(tuple(segments), tuple(lane_ids), tuple(new_cells), self._world_pose(pose), duration)

    def plan_primary(self, opening: Sequence[Segment]) -> RoutePlan:
        """Keep the ordered opening, then add long-axis swaths that mostly cut new grass."""
        opening = tuple(opening)
        motion = primitive_trace(self.regions.initial_pose, opening, self.spec.robot)
        cut = swept_target_mask(motion, self.grid, self.spec.robot.blade_radius_m)
        pose = self._local_pose((*motion.xy[-1], motion.yaw[-1]))
        return self._extend(pose, cut, self._primary_lanes, self.spec.duration_s, recovery=False, opening=opening)

    def plan_recovery(self, pose: Pose, actual_cut: np.ndarray, *, elapsed_s: float = 0.) -> RoutePlan:
        """Choose positive-gain refill passes from the measured swept mask and live pose."""
        if not np.isfinite((*pose, elapsed_s)).all() or elapsed_s < 0:
            raise ValueError("recovery requires a finite pose and nonnegative elapsed time")
        return self._extend(self._local_pose(pose), actual_cut, self._recovery_lanes,
                            self.spec.duration_s - elapsed_s - .1, recovery=True)
