"""Causal 240 Hz v2 replay with resumable world state and time-aligned evidence."""

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import ceil, hypot, sin
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np

from ..actors.triggers import (
    ActorEvent, ActorState, EventState, advance_actors, prepare_actor_events, update_actor_events,
)
from ..controller import SPIN_DOWN_S, SPIN_UP_S
from ..policies.task_execution import TaskProgress, advance_task, prepare_route, task_progress
from ..policies.yield_controller import (
    ControlAction, DriveFeedback, SafetyState, YieldController, body_clearance_m,
)
from .contracts_v2 import HeroSpec, Pose, WORLD_HZ, hero_identity_data
from .hero_motion import MotionTrace, Segment, SegmentRecord
from .observation import (
    OBSERVATION_HZ, POLICY_HZ, ActorEstimate, Observation, ObservationHistory, sample_observation,
)
from .product_deferral import (
    HEDGEHOG_WAIT_TICKS, HedgehogDeferral, held_hedgehog, plan_departure, splice_departure,
)

_OBSERVATION_INTERVAL = WORLD_HZ // OBSERVATION_HZ
_POLICY_INTERVAL = WORLD_HZ // POLICY_HZ
_NO_ACTOR_CLEARANCE_M = 1000.
_CHECKPOINT_VERSION = 1
_DEFERRED_WORK_ROWS = frozenset(("interior-dog-row", "interior-hedgehog-row"))
ReplayOutcome = Literal["COMPLETED", "SAFE_HOLD", "BUDGET_EXCEEDED", "SAFETY_VIOLATION", "INTERRUPTED"]


@dataclass(frozen=True)
class CurrentWorldState:
    tick: int
    pose: Pose
    v_mps: float
    omega_radps: float
    rotor_fraction: float
    rotor_quiet_ticks: int
    actors: tuple[ActorState, ...]
    event_states: tuple[EventState, ...]
    progress: TaskProgress
    actor_clearances_m: tuple[float, ...]
    protection_margin_m: float
    first_violation_s: float | None


@dataclass(frozen=True)
class ActionRecord:
    time_s: float
    action: ControlAction
    mode: str
    task_mode: str
    blocked_by: str


@dataclass(frozen=True)
class ReplayCheckpoint:
    identity: str
    world: CurrentWorldState
    observation_history: ObservationHistory
    observation: Observation
    safety: SafetyState
    action: ControlAction
    hedgehog_deferral: HedgehogDeferral | None = None
    hedgehog_wait_tick: int | None = None
    hedgehog_attempted: bool = False

    @property
    def tick(self):
        return self.world.tick


@dataclass(frozen=True)
class DynamicReplay:
    motion: MotionTrace
    mode: np.ndarray
    task_mode: np.ndarray
    blocked_by: np.ndarray
    clearance_m: np.ndarray
    protection_margin_m: np.ndarray
    actor_xy_m: np.ndarray
    actor_yaw: np.ndarray
    actor_distance_m: np.ndarray
    actor_ids: tuple[str, ...]
    actor_kinds: tuple[str, ...]
    observations: tuple[Observation, ...]
    actions: tuple[ActionRecord, ...]
    events: tuple[ActorEvent, ...]
    checkpoint: ReplayCheckpoint
    outcome: ReplayOutcome

    @property
    def first_violation_s(self):
        return self.checkpoint.world.first_violation_s

    @property
    def deferrals(self):
        record = self.checkpoint.hedgehog_deferral
        return (record,) if record is not None else ()


def _json(payload):
    return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _identity(spec, nominal):
    digest = sha256(_json({
        "version": _CHECKPOINT_VERSION,
        "scene": hero_identity_data(spec),
        "segments": [asdict(segment) for segment in nominal.segments],
    }))
    for signal in (nominal.time_s, nominal.xy, nominal.yaw, nominal.v_mps,
                   nominal.omega_radps, nominal.blade_command, nominal.rotor_fraction):
        digest.update(_json([signal.shape, signal.dtype.str]))
        digest.update(signal.tobytes())
    return digest.hexdigest()


def save_checkpoint(path, checkpoint: ReplayCheckpoint) -> None:
    """Atomically persist a processed tick and its deterministic resume state."""
    path = Path(path)
    payload = asdict(checkpoint)
    content = _json({"version": _CHECKPOINT_VERSION, "checksum": sha256(_json(payload)).hexdigest(),
                     "checkpoint": payload})
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path) -> ReplayCheckpoint:
    """Read a checkpoint with a strict format version and integrity check."""
    content = json.loads(Path(path).read_bytes())
    if content.get("version") != _CHECKPOINT_VERSION:
        raise ValueError("unsupported dynamic checkpoint format")
    payload = content["checkpoint"]
    if content.get("checksum") != sha256(_json(payload)).hexdigest():
        raise ValueError("dynamic checkpoint checksum mismatch")

    def estimate(data):
        return ActorEstimate(**{**data, "xy_m": tuple(data["xy_m"]),
                                "velocity_mps": tuple(data["velocity_mps"])})

    def actor(data):
        origin = data["waypoint_origin_m"]
        return ActorState(**{**data, "xy_m": tuple(data["xy_m"]),
                             "waypoint_origin_m": tuple(origin) if origin is not None else None})

    world = payload["world"]
    observation = payload["observation"]
    departure = payload.get("hedgehog_deferral")
    if departure is not None:
        departure = HedgehogDeferral(**{**departure,
                                        "stop_pose": tuple(departure["stop_pose"]),
                                        "skipped_end_pose": tuple(departure["skipped_end_pose"]),
                                        "rejoin_pose": (tuple(departure["rejoin_pose"])
                                                        if departure.get("rejoin_pose") is not None else None),
                                        "detour": tuple(Segment(**leg) for leg in departure["detour"])})
    return ReplayCheckpoint(
        payload["identity"],
        CurrentWorldState(**{**world, "pose": tuple(world["pose"]),
                             "actors": tuple(map(actor, world["actors"])),
                             "event_states": tuple(EventState(**record) for record in world["event_states"]),
                             "progress": TaskProgress(**world["progress"]),
                             "actor_clearances_m": tuple(world["actor_clearances_m"])}),
        ObservationHistory(tuple(map(estimate, payload["observation_history"]["last_good"]))),
        Observation(**{**observation, "robot_pose": tuple(observation["robot_pose"]),
                       "robot_velocity": tuple(observation["robot_velocity"]),
                       "actor_estimates": tuple(map(estimate, observation["actor_estimates"]))}),
        SafetyState(**payload["safety"]), ControlAction(**payload["action"]), departure,
        payload.get("hedgehog_wait_tick"), payload.get("hedgehog_attempted", False),
    )


def _measure(spec, controller, pose, actors, previous=None):
    clearances = tuple(body_clearance_m(spec.robot, pose, actor.xy_m, actor.radius_m) for actor in actors)
    body_travel = 0.
    if previous is not None:
        turn = abs(pose[2] - previous.pose[2])
        translation = hypot(pose[0] - previous.pose[0], pose[1] - previous.pose[1])
        if turn:
            translation *= turn / (2 * sin(turn / 2))
        body_travel = translation + turn * controller.body_radius_m
    margins = []
    for index, (actor, clearance) in enumerate(zip(actors, clearances, strict=True)):
        if previous is not None:
            # Both sampled poses bound every point of the interval. Subtract half
            # of the total relative point travel from the lesser endpoint clearance.
            xy0 = previous.actors[index].xy_m
            relative_travel = hypot(actor.xy_m[0] - xy0[0], actor.xy_m[1] - xy0[1]) + body_travel
            clearance = min(clearance, previous.actor_clearances_m[index]) - relative_travel / 2
        margins.append(clearance - controller.keepout(actor.kind))
    return clearances, min(margins, default=_NO_ACTOR_CLEARANCE_M)


def advance(spec, route, programs, controller, world, action):
    """Integrate the previously issued action and actor programs by one 240 Hz tick."""
    tick = world.tick + 1
    if tick / WORLD_HZ > action.valid_until_s:
        raise ValueError("expired control action")
    progress, pose, v_mps, omega_radps = advance_task(
        route, world.progress, world.pose, world.v_mps, world.omega_radps, action
    )
    rotor_rate = 1 / SPIN_UP_S if action.blade_command else -1 / SPIN_DOWN_S
    rotor = min(1., max(0., world.rotor_fraction + rotor_rate / WORLD_HZ))
    quiet = (world.rotor_quiet_ticks + 1
             if max(rotor, world.rotor_fraction) <= spec.rotor_stop_fraction else 0)
    actors, events = advance_actors(programs, world.actors, world.event_states, tick)
    clearances, margin = _measure(spec, controller, pose, actors, world)
    violation = world.first_violation_s
    if violation is None and margin < -1e-10:
        violation = world.tick / WORLD_HZ
    return CurrentWorldState(tick, pose, v_mps, omega_radps, rotor, quiet, actors, world.event_states,
                             progress, clearances, margin, violation), events


def _visible_modes(world, safety):
    task_mode = world.progress.mode
    if safety.mode == "RESUME" and task_mode not in ("DEFERRED", "DETOUR"):
        task_mode = "REJOIN"
    return (task_mode if safety.mode == "RUN" else safety.mode), task_mode


def _defer_interrupted_row(spec, route, progress, safety, observation):
    """Retain the unfinished work as the safety controller clears the crossing."""
    if (spec.task == "enclosed" and progress.blade_command and progress.travel > 0.
            and route[progress.segment_index].label in _DEFERRED_WORK_ROWS
            and safety.mode in {"BRAKE", "WAIT"}
            and any(actor.id == safety.blocked_by for actor in observation.actor_estimates)):
        return replace(progress, blade_command=False, mode="DEFERRED")
    return progress


def _settled(spec, world, action):
    return (world.v_mps == world.omega_radps == 0. and not action.blade_command
            and world.rotor_quiet_ticks >= ceil(spec.rotor_stop_hold_s * WORLD_HZ))


def _result(records, route, observations, actions, events, checkpoint, outcome):
    worlds, commands, modes, task_modes, blocked_by = zip(*records)
    time = np.array([world.tick for world in worlds]) / WORLD_HZ
    pose = np.array([world.pose for world in worlds])
    blades = np.array(commands, bool)
    progress = np.array([world.progress.segment_index for world in worlds])
    bounds = np.r_[0, np.flatnonzero(np.diff(progress)) + 1]
    segments = tuple(
        SegmentRecord(route[progress[start]].kind, route[progress[start]].label, time[start], time[end])
        for start, end in zip(bounds, np.r_[bounds[1:], len(time) - 1])
        if progress[start] < len(route) and start < end
    )
    if time[-1] > time[0] and progress[-1] == len(route) and bounds[-1] < len(time) - 1:
        segments += (SegmentRecord("hold", "completed", time[bounds[-1]], time[-1]),)
    motion = MotionTrace(time, pose[:, :2], pose[:, 2], np.array([world.v_mps for world in worlds]),
                         np.array([world.omega_radps for world in worlds]), blades,
                         np.array([world.rotor_fraction for world in worlds]), segments)
    actors = worlds[-1].actors
    return DynamicReplay(
        motion, np.array(modes), np.array(task_modes), np.array(blocked_by),
        np.array([min(world.actor_clearances_m, default=_NO_ACTOR_CLEARANCE_M) for world in worlds]),
        np.array([world.protection_margin_m for world in worlds]),
        np.array([[actor.xy_m for actor in world.actors] for world in worlds]).reshape(len(time), len(actors), 2),
        np.array([[actor.yaw for actor in world.actors] for world in worlds]),
        np.array([[actor.distance_m for actor in world.actors] for world in worlds]),
        tuple(actor.id for actor in actors), tuple(actor.kind for actor in actors),
        tuple(observations), tuple(actions), tuple(events), checkpoint, outcome,
    )


def replay_dynamic(spec: HeroSpec, nominal: MotionTrace, *, checkpoint: ReplayCheckpoint | None = None,
                   stop_tick: int | None = None, stop_when_complete: bool = False,
                   hedgehog_detour: Callable[[Pose, Pose], Sequence[Segment]] | None = None,
                   hedgehog_dispatch: Callable | None = None,
                   route_observation: Callable | None = None,
                   observer: Callable | None = None, wait_for_world: bool = True) -> DynamicReplay:
    """Execute world-space route primitives using sampled observations only.

    Resumed motion includes the checkpoint row. Observations, actions and events
    include only newly processed ticks, so prefix and suffix logs concatenate.
    By default replay runs to its fixed budget. Optional early completion ends on
    a video frame after both drive and rotor settle and active actors finish.
    Product runs can supply a blade-off route builder from a settled, blocked
    pose to its row end. Resume uses the same deterministic builder until the
    first detour is selected, after which the checkpoint retains the route.
    The same observation controller guards the detour.
    """
    if observer is not None and checkpoint is not None:
        raise ValueError("visual observers replay from tick zero to rebuild their map history")
    if hedgehog_dispatch is not None and (spec.task not in {"yard-product","ordered-yard"}
                                           or hedgehog_detour is not None):
        raise ValueError("observed dispatch requires a yard product and one detour provider")
    route = prepare_route(nominal, spec.robot)
    programs, actors, gates = prepare_actor_events(spec)
    controller = YieldController(spec.robot, spec.animal_keepout_m, spec.clearance_m,
                                 spec.clear_confirm_s, spec.rotor_stop_hold_s)
    identity = _identity(spec, nominal)
    if observer is not None:
        identity = sha256(_json([identity, "visual-observer-v1", wait_for_world])).hexdigest()
    if hedgehog_detour is not None:
        if spec.task != "product":
            raise ValueError("a hedgehog detour is only valid for a product task")
        identity = sha256(_json([identity, "hedgehog-detour-v1", HEDGEHOG_WAIT_TICKS])).hexdigest()
    if hedgehog_dispatch is not None:
        identity = sha256(_json([identity, "observed-yard-dispatch-v1", HEDGEHOG_WAIT_TICKS])).hexdigest()
    if route_observation is not None:
        identity = sha256(_json([identity, "route-observation-v1"])).hexdigest()
    budget = round(spec.duration_s * WORLD_HZ)
    limit = budget if stop_tick is None else stop_tick
    start = checkpoint.tick if checkpoint is not None else 0
    if not isinstance(limit, int) or not 0 <= start <= limit <= budget:
        raise ValueError("dynamic stop tick is outside the remaining simulation budget")
    if checkpoint is not None and checkpoint.identity != identity:
        raise ValueError("dynamic checkpoint scene or route differs from this replay")

    observations, actions, events, records = [], [], [], []
    departure, hedgehog_wait_tick, hedgehog_attempted = None, None, False
    if checkpoint is None:
        pose = route[0].origin
        clearances, margin = _measure(spec, controller, pose, actors)
        world = CurrentWorldState(0, pose, 0., 0., 0., 0, actors, gates, task_progress(route),
                                  clearances, margin, 0. if margin < -1e-10 else None)
        history, safety = ObservationHistory(), SafetyState()
    else:
        world, history, observation, safety, action = (
            checkpoint.world, checkpoint.observation_history, checkpoint.observation,
            checkpoint.safety, checkpoint.action,
        )
        departure = checkpoint.hedgehog_deferral
        if departure is not None:
            route = splice_departure(spec, route, departure)
        hedgehog_wait_tick, hedgehog_attempted = checkpoint.hedgehog_wait_tick, checkpoint.hedgehog_attempted

    for tick in range(start, limit + 1):
        if tick != start:
            world, completed = advance(spec, route, programs, controller, world, action)
            events.extend(completed)
        if checkpoint is None or tick != start:
            actors, gates, triggered = update_actor_events(
                programs, world.actors, world.event_states, world.pose[:2], tick,
            )
            world = replace(world, actors=actors, event_states=gates)
            events.extend(triggered)
            if tick % _OBSERVATION_INTERVAL == 0:
                if observer is None:
                    observation, history = sample_observation(
                        world, history, tick / WORLD_HZ, spec.observation_faults
                    )
                else:
                    observation, history = observer(world, history, tick / WORLD_HZ)
                observations.append(observation)
            if tick % _POLICY_INTERVAL == 0:
                feedback = DriveFeedback(world.v_mps, world.omega_radps, world.rotor_fraction,
                                         world.rotor_quiet_ticks)
                previous_blocker = safety.blocked_by
                retreating = (departure is not None
                              and world.progress.segment_index == departure.segment_index + 1)
                actionable = (observation if route_observation is None
                              else route_observation(observation, route, world.progress))
                action, safety = controller.step(actionable, world.progress, feedback, safety, tick,
                                                 straight_retreat=retreating)
                if (hedgehog_detour is not None or hedgehog_dispatch is not None) and departure is None:
                    actor = held_hedgehog(route, world.progress, observation, safety, tick,
                                          sweep_rows=hedgehog_dispatch is not None)
                    if not actor or not _settled(spec, world, action):
                        hedgehog_wait_tick, hedgehog_attempted = None, False
                    elif hedgehog_wait_tick is None or actor != previous_blocker:
                        hedgehog_wait_tick, hedgehog_attempted = tick, False
                    elif not hedgehog_attempted and tick - hedgehog_wait_tick >= HEDGEHOG_WAIT_TICKS:
                        reverse = replace(world.progress, nominal_v_mps=-.12, nominal_omega_radps=0.,
                                          blade_command=False)
                        if not controller.retreat_blocker(observation, reverse, tick / WORLD_HZ):
                            hedgehog_attempted = True
                            index = world.progress.segment_index
                            if hedgehog_dispatch is None:
                                departure = plan_departure(spec, route, index, world.pose,
                                                           hedgehog_detour, actor, tick, hedgehog_wait_tick)
                            else:
                                departure = hedgehog_dispatch(spec, route, index, world.pose,
                                                              observation, actor, tick, hedgehog_wait_tick)
                            if departure is not None:
                                route = splice_departure(spec, route, departure)
                                progress = task_progress(route, departure.segment_index + 1)
                                world = replace(world, progress=progress)
                                action, safety = controller.step(observation, progress, feedback, SafetyState(), tick,
                                                                 straight_retreat=True)
                progress = _defer_interrupted_row(spec, route, world.progress, safety, observation)
                if progress is not world.progress:
                    world = replace(world, progress=progress)
                actions.append(ActionRecord(tick / WORLD_HZ, action, *_visible_modes(world, safety),
                                            safety.blocked_by))
        records.append((world, action.blade_command, *_visible_modes(world, safety), safety.blocked_by))
        if (stop_when_complete and stop_tick is None and tick % _OBSERVATION_INTERVAL == 0
                and world.progress.complete and _settled(spec, world, action)
                and (not wait_for_world or all(actor.active_event is None for actor in world.actors)
                     and all(program.start_tick is None or state.count
                             for program, state in zip(programs, world.event_states, strict=True)))):
            break

    finish = ReplayCheckpoint(identity, world, history, observation, safety, action,
                              departure, hedgehog_wait_tick, hedgehog_attempted)
    if stop_tick is not None and limit < budget:
        outcome = "INTERRUPTED"
    elif world.first_violation_s is not None:
        outcome = "SAFETY_VIOLATION"
    elif world.progress.complete:
        outcome = "COMPLETED"
    elif safety.mode in {"WAIT", "CLEAR_CONFIRM"} and _settled(spec, world, action):
        outcome = "SAFE_HOLD"
    else:
        outcome = "BUDGET_EXCEEDED"
    return _result(records, route, observations, actions, events, finish, outcome)
