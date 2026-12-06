"""Compare both primary planners at each cutter size on the same observed map."""

import argparse
from dataclasses import replace
from pathlib import Path

from audit_mowing_path import audit_interval
from mower_pov.cases.contracts_v2 import RegionShape
from mower_pov.cases.coverage_v2 import _sweep, build_target_grid
from mower_pov.cases.efficient_product import static_inputs
from mower_pov.cases.evidence import load_episode, write_json
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.ordered_mowing import plan_ordered_mowing
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.cases.structured_sweep import plan_structured_sweep


CASE = "U08-ordered-mowing"


def measure(run, output):
    spec, trace, _ = load_episode(run,CASE)
    data = read_json(run/"episodes"/CASE/"continuous-course.json")
    estimate = RegionShape("vision-estimated-toy","solid",
                           tuple(map(tuple,data["perception"]["map_polygon_xy_m"])))
    grid = build_target_grid(resolve_regions(spec),.01)
    static = static_inputs(spec)
    known = replace(static,regions=(*static.regions,estimate))
    results = []
    for radius in (.14,spec.robot.blade_radius_m):
        setting = replace(known,robot=replace(known.robot,blade_radius_m=radius))
        result = {"cutter_radius_m":radius}
        for name,planner in (("u07",plan_structured_sweep),("u08",plan_ordered_mowing)):
            legs, _ = planner(setting)
            motion = primitive_trace(setting.initial_pose,legs,setting.robot)
            measurement = audit_interval(motion,0.,float(motion.time_s[-1]))
            cut,repeat = _sweep(motion,grid,radius,measure_repeat=True)
            result[name] = {**measurement,"first_cut_m2":int(cut.sum())*.0001,
                            "repeat_cut_m2":int(repeat.sum())*.0001}
        results.append(result)
    write_json(output,{"state_id":trace.state_id,"target_id":grid.target_id,
                       "scope":"primary only, both use the same obstacle estimate, no animal events",
                       "results":results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    measure(args.run,args.output)


if __name__ == "__main__":
    main()
