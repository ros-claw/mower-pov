"""Audit edge cutting and the measured refill in a sealed continuous lawn episode."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Polygon
import numpy as np

from mower_pov.cases.coverage_v2 import build_target_grid, swept_target_mask
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.hero import _truncate
from mower_pov.cases.regions import resolve_regions, target_mask
from mower_pov.cases.schema import read_json


_CASE_ID = "U01-continuous-lawn"
_COLORS = ("#eacb93", "#4b7951", "#218b94")


def measure(run, output):
    spec, trace, verdict = load_episode(run, _CASE_ID)
    episode = run/"episodes"/_CASE_ID
    record = read_json(episode/"continuous-course.json")
    if not verdict["passed"] or not record["prefix_identical"]:
        raise ValueError("the requested state lacks a passing continuous verdict")
    regions = resolve_regions(spec)
    trajectory = trace.trajectory
    edge = _truncate(trajectory, record["first_edge_pass_s"][1])
    primary = _truncate(trajectory, record["primary_end_s"])
    radius = spec.robot.blade_radius_m
    reports = []
    for spacing in (.01,.005,.002):
        grid = build_target_grid(regions,spacing)
        before = swept_target_mask(primary, grid, radius)
        after = swept_target_mask(trajectory, grid, radius)
        reports.append({"grid_m":spacing, "target_area_m2":np.count_nonzero(grid.target_mask)*spacing**2,
                        "first_route_fraction":np.count_nonzero(before)/np.count_nonzero(grid.target_mask),
                        "final_fraction":np.count_nonzero(after)/np.count_nonzero(grid.target_mask),
                        "recovered_area_m2":np.count_nonzero(after & ~before)*spacing**2,
                        "residual_area_m2":np.count_nonzero(grid.target_mask & ~after)*spacing**2})

    grid = build_target_grid(regions,.01)
    first = swept_target_mask(edge,grid,radius)
    before = swept_target_mask(primary,grid,radius)
    after = swept_target_mask(trajectory,grid,radius)
    published = read_json(episode/"hero-stage.json")
    output.mkdir(parents=True,exist_ok=True)
    geometry = output/"lawn-coverage.png"
    fig, axes = plt.subplots(1,3,figsize=(15.5,5),facecolor="#f6f8ef",layout="constrained")
    fig.suptitle("One lawn  /  First edge cut, measured gap, completed recovery",
                 fontsize=17,fontweight="bold",color="#183521")
    bounds = (grid.x_m[0]-.005,grid.x_m[-1]+.005,grid.y_m[0]-.005,grid.y_m[-1]+.005)
    panels = (
        (first, np.zeros_like(first), edge, f"Edge pass at {edge.time_s[-1]:.1f} s"),
        (before, np.zeros_like(first), primary, f"Coverage check at {primary.time_s[-1]:.1f} s"),
        (before, after & ~before, trajectory, f"End of the same run at {trajectory.time_s[-1]:.1f} s"),
    )
    for ax,(cut,recovered,route,title) in zip(axes,panels,strict=True):
        for layer in regions.regions:
            color = {"paving":"#deddd2","solid":"#986b54"}.get(layer.kind)
            if color:
                ax.add_patch(Polygon(layer.polygon_xy_m,facecolor=color,edgecolor="#3d382d",
                                     linewidth=.40,zorder=2 if layer.kind == "solid" else 0))
        image = cut.astype(int) + recovered.astype(int)*2
        ax.imshow(np.ma.masked_array(image,mask=~grid.target_mask),extent=bounds,origin="lower",
                  cmap=ListedColormap(_COLORS),vmin=0,vmax=2,interpolation="nearest",zorder=1)
        ax.plot(*route.position_m[:, :2].T,color="#233823",linewidth=.8,alpha=.75,zorder=3)
        if recovered.any():
            trail = route.position_m[len(primary.time_s)-1:, :2]
            ax.plot(*trail.T,color="#0b4f51",linewidth=1.55,zorder=4)
        ax.set(title=title,xlabel="x (m)",aspect="equal")
        ax.autoscale_view()
        ax.margins(.08)
    fig.legend(handles=[Patch(color=color,label=label) for color,label in
                        zip(_COLORS,("Uncut target grass","Cut earlier","New cut during recovery"),strict=True)],
               loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(geometry,dpi=145,facecolor=fig.get_facecolor())
    plt.close(fig)

    actions = read_json(episode/"observation-action-log.json")["actions"]
    key_modes = {"BRAKE","WAIT","CLEAR_CONFIRM","RESUME"}
    changes = [{"time_s":row["time_s"],"mode":row["mode"],"actor_id":row["blocked_by"]}
               for index,row in enumerate(actions) if row["mode"] in key_modes
               and (index == 0 or row["mode"] != actions[index-1]["mode"])]
    roots_in_target = target_mask(regions, trace.roots.root_xyz_m[:, :2])
    initially_cut_roots = np.isfinite(trace.cut_state.root_first_cut_s) & roots_in_target
    measurement = output/"measurement.json"
    write_json(measurement, {
        "episode_state_id":trace.state_id,"scene_id":regions.geometry_id,
        "episode_manifest_sha256":hash_file(episode/"manifest.json"),
        "geometry_sha256":hash_file(geometry),"duration_s":float(trajectory.time_s[-1]),
        "edge_and_recovery":record,"stability":reports,
        "segments":[segment for segment in published["segments"] if segment["kind"] in ("line","arc")],
        "actor_events":read_json(episode/"actor-events.json"),"safety_mode_changes":changes,
        "static_clearance":verdict["clearance"],"revisited_area_m2":verdict["metrics"]["repeat_area_m2"],
        "target_grass_roots":int(roots_in_target.sum()),
        "uncut_target_grass_roots":int((roots_in_target & ~initially_cut_roots).sum()),
    })
    return measurement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    print(measure(args.run,args.output))


if __name__ == "__main__":
    main()
