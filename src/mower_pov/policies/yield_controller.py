"""Fail-safe control based on the latest delivered observation and drive feedback."""

from dataclasses import dataclass, replace
from math import ceil, copysign, cos, hypot, sin
from typing import Literal

from ..cases.contracts import RobotSpec
from ..cases.contracts_v2 import WORLD_HZ
from ..cases.observation import OBSERVATION_HZ, POLICY_HZ, Observation
from .task_execution import TaskProgress

POLICY_ID = "causal-current-truth"
_PREDICTION_S = 1.25
_APPROACH_BUFFER_M = .10


@dataclass(frozen=True)
class ControlAction:
    v_target_mps: float
    omega_target_radps: float
    blade_command: bool
    valid_until_s: float
    advance_task: bool


@dataclass(frozen=True)
class SafetyState:
    mode: Literal["RUN", "BRAKE", "WAIT", "CLEAR_CONFIRM", "RESUME"] = "RUN"
    blocked_by: str = ""
    clear_since_tick: int | None = None


@dataclass(frozen=True)
class DriveFeedback:
    v_mps: float
    omega_radps: float
    rotor_fraction: float
    rotor_quiet_ticks: int

    @property
    def stationary(self):
        return self.v_mps == self.omega_radps == 0.


def body_clearance_m(robot, pose, xy, actor_radius):
    """Signed distance from the chassis rectangle to the actor's circular proxy."""
    x, y, yaw = pose
    dx, dy = xy[0] - x, xy[1] - y
    c, s = cos(yaw), sin(yaw)
    along = abs(dx * c + dy * s) - robot.length_m / 2
    across = abs(-dx * s + dy * c) - robot.width_m / 2
    return hypot(max(0., along), max(0., across)) + min(0., max(along, across)) - actor_radius


@dataclass(frozen=True)
class YieldController:
    robot: RobotSpec
    animal_keepout_m: float
    object_keepout_m: float
    clear_confirm_s: float
    rotor_stop_hold_s: float

    def keepout(self, kind: str) -> float:
        return self.object_keepout_m if kind in {"ball", "toy"} else self.animal_keepout_m

    @property
    def body_radius_m(self):
        return hypot(self.robot.length_m, self.robot.width_m) / 2

    def blocker(self, obs: Observation, progress: TaskProgress, time_s: float) -> str:
        if obs.freshness != "fresh" or time_s - obs.delivered_time_s > 1 / OBSERVATION_HZ + 1e-10:
            return "observation-unavailable"
        x, y, yaw = obs.robot_pose
        speed = obs.robot_velocity[0]
        stopping = speed ** 2 / (2 * self.robot.max_accel_mps2)
        delay = abs(speed) * (1 / OBSERVATION_HZ + 1 / POLICY_HZ)
        reach = max(abs(progress.nominal_v_mps) * .8, stopping + delay)
        reach = copysign(reach, progress.nominal_v_mps or speed)
        c, s = cos(yaw), sin(yaw)
        # Check the separation of the actor's estimated travel and the protected
        # forward reach. The chassis circle conservatively includes every yaw.
        closest = (0., "")
        for actor in obs.actor_estimates:
            dx, dy = actor.xy_m[0] - x, actor.xy_m[1] - y
            vx, vy = actor.velocity_mps
            if actor.kind == "toy":
                margin = self._toy_stop_margin(obs, progress, actor, dx, dy, c, s)
            else:
                margin = _segment_distance(dx, dy, vx * _PREDICTION_S, vy * _PREDICTION_S,
                                           c * reach, s * reach)
                margin -= self.body_radius_m + actor.radius_m + self.keepout(actor.kind) + _APPROACH_BUFFER_M
            if margin <= closest[0]:
                closest = (margin, actor.id)
        return closest[1]

    def _toy_stop_margin(self, obs, progress, actor, dx, dy, c, s):
        """Conservatively bound the chassis and observed toy through a braking maneuver."""
        velocity = obs.robot_velocity[0]
        speed = max(abs(velocity), abs(progress.nominal_v_mps))
        rate = max(abs(obs.robot_velocity[1]), abs(progress.nominal_omega_radps))
        delay = .2 + 1 / OBSERVATION_HZ + 1 / POLICY_HZ
        travel = speed * delay + speed**2 / (2 * self.robot.max_accel_mps2)
        turn = rate * delay + rate**2 / (2 * self.robot.max_alpha_radps2)
        forward = copysign(travel, velocity or progress.nominal_v_mps)
        half_length, half_width = self.robot.length_m / 2, self.robot.width_m / 2
        length = min(self.body_radius_m, half_length + turn * half_width)
        lateral = min(self.body_radius_m, half_width + turn * half_length) + travel * min(turn, 1.)
        vx, vy = actor.velocity_mps
        along, across = dx * c + dy * s, -dx * s + dy * c
        end_along = along + (vx * c + vy * s) * _PREDICTION_S
        end_across = across + (-vx * s + vy * c) * _PREDICTION_S
        longitudinal_gap = max(min(along, end_along) - length - max(forward, 0.),
                               min(forward, 0.) - length - max(along, end_along), 0.)
        side_gap = max(min(across, end_across) - lateral, -lateral - max(across, end_across), 0.)
        return hypot(longitudinal_gap, side_gap) - actor.radius_m - self.object_keepout_m - .015

    def retreat_blocker(self, obs: Observation, progress: TaskProgress, time_s: float) -> str:
        """Certify the fixed-heading rearward sweep against every observed actor."""
        if obs.freshness != "fresh" or time_s - obs.delivered_time_s > 1 / OBSERVATION_HZ + 1e-10:
            return "observation-unavailable"
        if (progress.nominal_v_mps >= 0. or progress.nominal_omega_radps != 0.
                or obs.robot_velocity[0] > 0. or obs.robot_velocity[1] != 0.):
            return "retreat-unavailable"
        x, y, yaw = obs.robot_pose
        c, s = cos(yaw), sin(yaw)
        speed = max(abs(obs.robot_velocity[0]), abs(progress.nominal_v_mps))
        reach = speed * (_PREDICTION_S + 1 / OBSERVATION_HZ + 1 / POLICY_HZ)
        half_length, half_width = self.robot.length_m / 2, self.robot.width_m / 2
        for actor in obs.actor_estimates:
            dx, dy = actor.xy_m[0] - x, actor.xy_m[1] - y
            vx, vy = actor.velocity_mps
            along, across = dx * c + dy * s, -dx * s + dy * c
            end_along = along + (vx * c + vy * s) * _PREDICTION_S
            end_across = across + (-vx * s + vy * c) * _PREDICTION_S
            # The actor's predicted segment fits inside its local axis-aligned
            # bounds; the entire rearward chassis sweep fits inside one box.
            front_gap = min(along, end_along) - half_length
            rear_gap = -half_length - reach - max(along, end_along)
            side_gap = max(min(across, end_across) - half_width,
                           -half_width - max(across, end_across))
            required = actor.radius_m + self.keepout(actor.kind) + self.object_keepout_m
            if hypot(max(0., front_gap, rear_gap), max(0., side_gap)) <= required:
                return actor.id
        return ""

    def step(self, obs: Observation, progress: TaskProgress, feedback: DriveFeedback,
             state: SafetyState, tick: int, *, straight_retreat=False) -> tuple[ControlAction, SafetyState]:
        blocker = self.retreat_blocker if straight_retreat else self.blocker
        blocked_by = blocker(obs, progress, tick / WORLD_HZ)
        if blocked_by:
            mode = "BRAKE" if not feedback.stationary else "WAIT"
            state = SafetyState(mode, blocked_by)
        elif state.mode == "BRAKE":
            if feedback.stationary:
                state = replace(state, mode="WAIT")
        elif state.mode == "WAIT":
            if feedback.rotor_quiet_ticks >= ceil(self.rotor_stop_hold_s * WORLD_HZ):
                state = replace(state, mode="CLEAR_CONFIRM", clear_since_tick=tick)
        elif state.mode == "CLEAR_CONFIRM":
            if tick - state.clear_since_tick >= ceil(self.clear_confirm_s * WORLD_HZ):
                state = replace(state, mode="RESUME")
        elif state.mode == "RESUME" and (not feedback.stationary or progress.complete):
            state = SafetyState()

        permitted = state.mode in {"RUN", "RESUME"}
        blade = permitted and progress.blade_command
        travel = permitted and (not blade or feedback.rotor_fraction >= 1. - 1e-12)
        # A nominal stationary spin-up remains part of the task, including on restart.
        advance = permitted and (travel or progress.nominal_v_mps == progress.nominal_omega_radps == 0.)
        return ControlAction(progress.nominal_v_mps if travel else 0.,
                             progress.nominal_omega_radps if travel else 0., blade,
                             (tick + WORLD_HZ // POLICY_HZ) / WORLD_HZ, advance), state


def _segment_distance(x, y, dx, dy, ax, ay):
    """Distance between the estimated actor segment and the mower reach segment."""
    determinant = dx * ay - dy * ax
    if determinant:
        along_actor = (y * ax - x * ay) / determinant
        along_mower = (dx * y - dy * x) / determinant
        if 0. <= along_actor <= 1. and 0. <= along_mower <= 1.:
            return 0.

    def point_to_segment(px, py, sx, sy):
        squared = sx * sx + sy * sy
        fraction = min(1., max(0., (px * sx + py * sy) / squared)) if squared else 0.
        return hypot(px - sx * fraction, py - sy * fraction)

    return min(point_to_segment(x, y, ax, ay), point_to_segment(x + dx, y + dy, ax, ay),
               point_to_segment(-x, -y, dx, dy), point_to_segment(ax - x, ay - y, dx, dy))
