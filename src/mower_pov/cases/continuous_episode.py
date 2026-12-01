"""Plan recovery from measured primary coverage and execute one causal timeline."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import ceil
from typing import TYPE_CHECKING

import numpy as np

from ..policies.edge_coverage import TaskPlan
from .contracts_v2 import HeroSpec, WORLD_HZ
from .coverage_v2 import _largest_component, swept_target_mask
from .dynamic import DynamicReplay, replay_dynamic
from .hero_motion import MotionTrace, Segment, SegmentRecord, primitive_trace
from .regions import resolve_regions
from .resolve import canonical_digest

if TYPE_CHECKING:
    from .continuous_planner import ContinuousPlanner


_PARKED = "primary-parked"
_MOTION_ARRAYS = ("time_s", "xy", "yaw", "v_mps", "omega_radps", "blade_command", "rotor_fraction")
_REPLAY_ARRAYS = ("mode", "task_mode", "blocked_by", "clearance_m", "protection_margin_m",
                  "actor_xy_m", "actor_yaw", "actor_distance_m")


@dataclass(frozen=True)
class ContinuousEpisodeResult:
    plan: TaskPlan
    replay: DynamicReplay
    primary_completed: bool
    primary_end_s: float | None
    primary_cut: np.ndarray
    final_cut: np.ndarray
    primary_fraction: float
    final_fraction: float
    primary_largest_residual_m2: float
    final_largest_residual_m2: float
    added_area_m2: float
    primary_lane_ids: tuple[str, ...]
    recovery_lane_ids: tuple[str, ...]
    primary_mask_digest: str
    prefix_identical: bool
    actor_ledger_continuous: bool


def _park_primary(nominal: MotionTrace, quiet_ticks: int) -> MotionTrace:
    """Keep the handoff blade-off, even at a policy sampling tick."""
    parked_ticks = quiet_ticks + 2
    time = np.arange(len(nominal.time_s) + parked_ticks) / WORLD_HZ
    arrays = {}
    for name in _MOTION_ARRAYS[1:]:
        values = getattr(nominal, name)
        arrays[name] = np.concatenate((values, np.repeat(values[-1:], parked_ticks, axis=0)))
    hold = SegmentRecord("hold", _PARKED, float(nominal.time_s[-1]), float(time[-1]))
    return replace(nominal, time_s=time, segments=(*nominal.segments, hold), **arrays)


def _append_recovery(primary: MotionTrace, suffix: MotionTrace) -> MotionTrace:
    # The last primary piece is stationary. Its last nominal sample becomes
    # the actual origin of recovery, without changing any primary route piece.
    time = np.arange(len(primary.time_s) + len(suffix.time_s) - 1) / WORLD_HZ
    offset = len(primary.time_s) - 1
    segments = tuple(
        replace(item, start_s=(offset + round(item.start_s * WORLD_HZ)) / WORLD_HZ,
                end_s=(offset + round(item.end_s * WORLD_HZ)) / WORLD_HZ)
        for item in suffix.segments
    )
    arrays = {name: np.concatenate((getattr(primary, name)[:-1], getattr(suffix, name)))
              for name in _MOTION_ARRAYS[1:]}
    return MotionTrace(time_s=time, **arrays, segments=(*primary.segments, *segments))


def _prefix_identical(primary: DynamicReplay, replay: DynamicReplay, seconds: float) -> bool:
    count = round(seconds * WORLD_HZ) + 1
    ticks = np.arange(count) / WORLD_HZ
    if not np.array_equal(primary.motion.time_s[:count], ticks):
        return False
    for before, after, names in ((primary.motion, replay.motion, _MOTION_ARRAYS),
                                (primary, replay, _REPLAY_ARRAYS)):
        if any(not np.array_equal(getattr(before, name)[:count], getattr(after, name)[:count]) for name in names):
            return False

    def ledger(run):
        return (run.actor_ids, run.actor_kinds,
                tuple(row for row in run.observations if row.delivered_time_s <= seconds),
                tuple(row for row in run.actions if row.time_s <= seconds),
                tuple(row for row in run.events if row.time_s <= seconds))

    return ledger(primary) == ledger(replay)


def _actor_ledger_continuous(primary: DynamicReplay, replay: DynamicReplay, seconds: float) -> bool:
    # Once the one-shot encounters finish, returning through a gate must
    # retain the actor state and append no event.
    tick = round(seconds * WORLD_HZ)
    if tick >= len(replay.motion.time_s):
        return False
    if replay.events != tuple(row for row in primary.events if row.time_s <= seconds):
        return False
    return all(np.all(getattr(replay, name)[tick:] == getattr(primary, name)[tick])
               for name in ("actor_xy_m", "actor_yaw", "actor_distance_m"))


def execute_continuous(spec: HeroSpec, planner: "ContinuousPlanner",
                       opening: Sequence[Segment]) -> ContinuousEpisodeResult:
    """Use a primary-only probe to choose recovery, then rerun the complete route.

    The exported replay runs from the original tick zero without a checkpoint
    transplant. The probe and exported replay must agree through the sampled
    handoff, including control, observations, actors and the effective cutter.
    """
    grid = planner.grid
    radius = spec.robot.blade_radius_m
    quiet_ticks = ceil(spec.rotor_stop_hold_s * WORLD_HZ)
    primary = planner.plan_primary(opening)
    world_pose = resolve_regions(spec).initial_pose
    primary_nominal = _park_primary(primitive_trace(world_pose, primary.segments, spec.robot), quiet_ticks)
    probe = replay_dynamic(spec, primary_nominal, stop_when_complete=True)
    park = next((item for item in probe.motion.segments if item.label == _PARKED), None)
    completed = probe.outcome == "COMPLETED" and park is not None
    # The last sample of the shared parked hold belongs to both causal prefixes.
    # At the next tick the task can see either its terminal state or recovery.
    handoff = round(park.end_s * WORLD_HZ) - 1 if completed else len(probe.motion.time_s) - 1
    primary_end = float(probe.motion.time_s[handoff])
    prefix = replace(probe.motion, **{name: getattr(probe.motion, name)[:handoff + 1] for name in _MOTION_ARRAYS})
    primary_cut = swept_target_mask(prefix, grid, radius)
    primary_cut.setflags(write=False)

    nominal, replay, segments = primary_nominal, probe, primary.segments
    recovery_lanes = ()
    if completed:
        pose = (*map(float, prefix.xy[-1]), float(prefix.yaw[-1]))
        if (prefix.v_mps[-1] != 0. or prefix.omega_radps[-1] != 0. or prefix.blade_command[-1]
                or np.any(prefix.rotor_fraction[-quiet_ticks - 1:] > spec.rotor_stop_fraction)):
            raise ValueError("primary handoff cannot occur before the drive and rotor settle")
        recovery = planner.plan_recovery(pose, primary_cut, elapsed_s=primary_end)
        if recovery.segments:
            nominal = _append_recovery(primary_nominal, primitive_trace(pose, recovery.segments, spec.robot))
            replay = replay_dynamic(spec, nominal, stop_when_complete=True)
            segments = (*primary.segments, *recovery.segments)
            recovery_lanes = recovery.lane_ids

    final_cut = swept_target_mask(replay.motion, grid, radius)
    identical = _prefix_identical(probe, replay, primary_end)
    actor_ledger = _actor_ledger_continuous(probe, replay, primary_end)
    mask_id = canonical_digest({"target": grid.target_id, "tick": handoff, "shape": primary_cut.shape,
                                "mask": sha256(primary_cut.tobytes()).hexdigest()})
    identity = canonical_digest({"task": "continuous", "primary_mask": mask_id,
                                 "primitives": [asdict(item) for item in segments],
                                 "records": [asdict(item) for item in nominal.segments]})
    total = np.count_nonzero(grid.target_mask)
    area = grid.resolution_m ** 2
    final_cut.setflags(write=False)
    return ContinuousEpisodeResult(
        plan=TaskPlan(tuple(segments), identity, 1, 1, nominal),
        replay=replay,
        primary_completed=completed,
        primary_end_s=primary_end if completed else None,
        primary_cut=primary_cut,
        final_cut=final_cut,
        primary_fraction=np.count_nonzero(primary_cut) / total,
        final_fraction=np.count_nonzero(final_cut) / total,
        primary_largest_residual_m2=_largest_component(grid.target_mask & ~primary_cut) * area,
        final_largest_residual_m2=_largest_component(grid.target_mask & ~final_cut) * area,
        added_area_m2=np.count_nonzero(final_cut & ~primary_cut) * area,
        primary_lane_ids=primary.lane_ids,
        recovery_lane_ids=recovery_lanes,
        primary_mask_digest=mask_id,
        prefix_identical=identical,
        actor_ledger_continuous=actor_ledger,
    )
