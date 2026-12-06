"""Measure actual travel, stationary turns and time by work phase in a sealed mowing run."""

import argparse
from pathlib import Path

import numpy as np

from mower_pov.cases.evidence import load_episode, write_json
from mower_pov.cases.schema import read_json


def audit_interval(trajectory, start_s, stop_s):
    """Measure the executed interval, including fractional ticks at its ends."""
    times = trajectory.time_s
    yaw = trajectory.yaw if hasattr(trajectory, "yaw") else trajectory.unwrapped_yaw
    start, stop = times[:-1], times[1:]
    duration = np.maximum(0., np.minimum(stop, stop_s) - np.maximum(start, start_s))
    weight = duration / (stop - start)
    distance = np.linalg.norm(np.diff(trajectory.position_m[:, :2], axis=0), axis=1)
    heading = np.abs(np.diff(yaw))
    translating = distance > 1e-8
    turning = (~translating) & (heading > 1e-7)
    blade_off = ~trajectory.blade_enabled[:-1]
    return {
        "start_s":start_s, "stop_s":stop_s, "elapsed_s":float(duration.sum()),
        "travel_m":float(distance @ weight),
        "blade_off_travel_m":float(distance[blade_off] @ weight[blade_off]),
        "in_place_turn_s":float(duration[turning].sum()),
        "in_place_turn_deg":float(np.rad2deg(heading[turning] @ weight[turning])),
        "still_s":float(duration[~translating & ~turning].sum()),
    }


def inspect_run(run, case_id):
    spec, trace, verdict = load_episode(run,case_id)
    episode = run/"episodes"/case_id
    course = read_json(episode/"continuous-course.json")
    duration = float(trace.trajectory.time_s[-1])
    times = (
        ("dock-entry",0.,course["work_start_s"]),
        ("main-rows",course["work_start_s"],course["primary_stop_s"]),
        ("recovery",course["primary_stop_s"],course["obstacle_trim_start_s"]),
        ("planter",course["obstacle_trim_start_s"],course["obstacle_trim_done_s"]),
        ("edge-approach",course["obstacle_trim_done_s"],course["trim_start_s"]),
        ("outer-lap",course["trim_start_s"],course["trim_done_s"]),
        ("return-and-charge",course["trim_done_s"],duration),
    )
    info = read_json(episode/"hero-stage.json")
    transfers = [piece for piece in info["primitives"] if piece["kind"]=="line" and not piece["blade_command"]]
    target = verdict["metrics"]
    return {
        "case_id":case_id, "state_id":trace.state_id, "target_m2":target["target_area_m2"],
        "coverage_fraction":target["target_fraction_cut"],
        "blade_radius_m":spec.robot.blade_radius_m,
        "geometric_coverage_ceiling":1.-target["proven_unreachable_area_m2"]/target["target_area_m2"],
        "whole_mission":audit_interval(trace.trajectory,0.,duration),
        "phases":{name:audit_interval(trace.trajectory,start,stop) for name,start,stop in times},
        "longest_planned_blade_off_lines":sorted(transfers,key=lambda piece:piece["amount"],reverse=True)[:8],
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--run",type=Path,required=True)
    args.add_argument("--case-id",required=True)
    args.add_argument("--output",type=Path,required=True)
    params = args.parse_args()
    write_json(params.output,inspect_run(params.run,params.case_id))


if __name__ == "__main__":
    main()
