"""Dock lane, blade-off transit, and contact checks for U04's west apron."""

from dataclasses import replace
from math import acos, cos, pi, sin

import numpy as np

from .hero_motion import RouteBuilder


WORK_START = (-2., .88, 0.)
LATCH_OFFSET_M = .42
FULL_STOP_REVEAL_DELAY_S = 1.6
REVEAL_S = 12.


def departure_legs(spec):
    route = RouteBuilder(spec.initial_pose)
    route.hold(1.5, "docked")
    route.hold(.85, "wake")
    route.reverse(.40, "undock-reverse")
    route.pivot(0., "undock-turn")
    route.go(-2.33, -.78, .23, False, "transit-to-lawn")
    route.go(*WORK_START[:2], .28, False, "transit-to-work")
    route.pivot(WORK_START[2], "mow-heading")
    return tuple(route.segments)


def return_legs(spec, pose):
    dock_x, dock_y, dock_yaw = spec.initial_pose
    route = RouteBuilder(pose)
    # The perimeter closes on its northern tangent. Stay tangent until there
    # is room for a true two-arc merge into the lawn.
    if abs(np.arctan2(sin(route.yaw - pi), cos(route.yaw - pi))) > 1e-7 or route.y < .9:
        raise ValueError("the product return expects the northern westbound trim tangent")
    merge_x = .92
    if route.x < merge_x - 1e-7:
        route.reverse(merge_x - route.x, "return-along-edge")
    else:
        route.go(merge_x, route.y, .24, False, "return-along-edge")
    radius = .72
    angle = acos(1 - (route.y - .87) / (2 * radius))
    route.arc(radius, angle, "return-merge-in")
    route.arc(radius, -angle, "return-merge-align")
    route.segments[-2:] = [replace(segment, blade_command=False) for segment in route.segments[-2:]]
    route.go(-2.25, .87, .27, False, "return-across-lawn")
    route.go(-2.25, dock_y, .24, False, "return-west-headland")
    route.pivot(dock_yaw, "dock-align")
    route.go(dock_x - LATCH_OFFSET_M*cos(dock_yaw), dock_y - LATCH_OFFSET_M*sin(dock_yaw),
             .20, False, "dock-approach")
    route.go(dock_x, dock_y, .085, False, "dock-forward")
    route.hold(FULL_STOP_REVEAL_DELAY_S + REVEAL_S + .35, "charging-idle")
    return tuple(route.segments)


def dock_measurement(spec, motion):
    dock_x, dock_y, heading = spec.initial_pose
    phases = {piece.label:piece for piece in motion.segments}
    corridor = phases.get("dock-forward")
    alignment = phases.get("dock-align")
    charging = phases.get("charging-idle")
    t = motion.time_s
    offsets = motion.xy - (dock_x,dock_y)
    longitudinal = offsets @ np.array([cos(heading),sin(heading)])
    lateral = offsets @ np.array([-sin(heading),cos(heading)])
    yaw = np.arctan2(np.sin(motion.yaw-heading),np.cos(motion.yaw-heading))
    final_error = float(np.linalg.norm(offsets[-1]))
    heading_error = abs(float(np.degrees(yaw[-1])))
    if corridor is None or charging is None:
        return {"contact":False,"blade_fully_stopped_before_dock":False,
                "pose_error_m":final_error,"heading_error_deg":heading_error}
    entry = (t >= corridor.start_s-1e-9) & (t <= corridor.end_s+1e-9)
    idle = t >= charging.start_s-1e-9
    quiet = t >= (alignment or corridor).start_s-1e-9
    blade_stopped = bool(np.all(motion.rotor_fraction[quiet] <= 1e-9)
                         and not np.any(motion.blade_command[quiet]))
    aligned = bool(np.all(abs(lateral[entry]) <= .025)
                   and np.all(abs(np.degrees(yaw[entry])) <= 3.)
                   and np.all(longitudinal[entry] >= -LATCH_OFFSET_M-.012)
                   and np.all(longitudinal[entry] <= .012)
                   and np.all((motion.v_mps[entry] >= -1e-9) & (motion.v_mps[entry] <= .10)))
    settled = np.all(abs(motion.v_mps[idle]) < 1e-9) and np.all(abs(motion.omega_radps[idle]) < 1e-9)
    return {"contact":bool(aligned and settled and blade_stopped and final_error <= .015 and heading_error <= 3.),
            "approach_success":aligned, "blade_fully_stopped_before_dock":blade_stopped,
            "pose_error_m":final_error,"heading_error_deg":heading_error,
            "corridor_start_s":corridor.start_s,"charging_start_s":charging.start_s,
            "reveal_start_s":charging.start_s+FULL_STOP_REVEAL_DELAY_S,
            "reveal_end_s":charging.start_s+FULL_STOP_REVEAL_DELAY_S+REVEAL_S,
            "approach_duration_s":corridor.end_s-corridor.start_s}
