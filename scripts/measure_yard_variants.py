"""Compare the old and new planners with the same measured stationary obstacle."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from mower_pov.cases.adaptive_perimeter import plan_adaptive_perimeter, plan_crossyard_repair
from mower_pov.cases.boundary_geometry import minimum_clearance
from mower_pov.cases.contracts_v2 import RegionShape
from mower_pov.cases.coverage_v2 import _sweep, build_target_grid, swept_target_mask
from mower_pov.cases.efficient_product import _return_to_dock, static_inputs
from mower_pov.cases.efficient_routes import plan_sweep
from mower_pov.cases.enclosed_course import _pose, boundary_distances
from mower_pov.cases.evidence import load_episode, write_json
from mower_pov.cases.hero_motion import primitive_trace
from mower_pov.cases.perception_product import MAP_ID
from mower_pov.cases.precision_perimeter import plan_infield_repair, plan_precision_work
from mower_pov.cases.product_routes import lawn_spec
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.cases.structured_sweep import plan_structured_sweep


CASE = "U07-yard-autonomy"


def _trial(spec, grid, edge_band, new):
    robot = spec.robot
    radius = robot.blade_radius_m
    sweep, planning = (plan_structured_sweep if new else plan_sweep)(spec)
    primary = primitive_trace(spec.initial_pose,sweep,robot)
    covered = swept_target_mask(primary,grid,radius)
    end = _pose(primary)
    cross = plan_crossyard_repair(spec,end,grid,covered) if new else ()
    crossed = primitive_trace(end,cross,robot)
    cut = covered | swept_target_mask(crossed,grid,radius)
    repairs = (*cross,*plan_infield_repair(spec,_pose(crossed),grid,cut))
    after_repairs = primitive_trace(end,repairs,robot)
    cut |= swept_target_mask(after_repairs,grid,radius)
    trim = (plan_adaptive_perimeter if new else plan_precision_work)(
        spec,_pose(after_repairs),grid,cut)
    finished = primitive_trace(end,(*repairs,*trim[0],*trim[1],*trim[2]),robot)
    dock = _return_to_dock(spec,_pose(finished))
    trace = primitive_trace(spec.initial_pose,(*sweep,*repairs,*trim[0],*trim[1],*trim[2],*dock),robot)
    clearance = minimum_clearance(trace.xy,trace.yaw,trace.time_s,resolve_regions(spec),robot,
                                  spec.clearance_m,trace.blade_enabled)
    if not clearance.safe:
        raise ValueError(f"benchmark route violated clearance at {clearance.time_s:.3f} s")
    swept, repeats = _sweep(trace,grid,radius,measure_repeat=True)
    length = np.linalg.norm(np.diff(trace.xy,axis=0),axis=1)
    return {"first_cut_m2":int(swept.sum())*.0001,
            "coverage_fraction":int(swept.sum())/int(grid.target_mask.sum()),
            "repeat_cut_m2":int(repeats.sum())*.0001,
            "edge_band_first_cut_m2":int((swept & edge_band).sum())*.0001,
            "distance_m":float(length.sum()),"moving_blade_off_m":float(length[~trace.blade_enabled[:-1]].sum()),
            "duration_s":float(trace.time_s[-1]),"continuous_clearance_m":clearance.lower_bound_m,
            "primary_blade_off_transfer_m":planning["sweep_blade_off_transfer_distance_m"]}


def measure(run, output):
    spec, trace, _ = load_episode(run,CASE)
    course = read_json(run/"episodes"/CASE/"continuous-course.json")
    map_shape = RegionShape(MAP_ID,"solid",tuple(map(tuple,course["perception"]["map_polygon_xy_m"])))
    regions = resolve_regions(spec)
    grid = build_target_grid(regions,.01)
    edges = boundary_distances(grid,resolve_regions(lawn_spec(spec)))
    static = static_inputs(spec)
    known = replace(static,regions=(*static.regions,map_shape))
    prior, candidate = (_trial(known,grid,edges.min(axis=0)<.25,new) for new in (False,True))
    write_json(output,{"state_id":trace.state_id,"target_id":grid.target_id,"target_m2":int(grid.target_mask.sum())*.0001,
                       "configured_actor_motion":False, "previous_planner":prior,"structured_planner":candidate,
                       "delta":{name:candidate[name]-prior[name] for name in candidate}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    measure(args.run,args.output)


if __name__ == "__main__":
    main()
