"""Plot fixed, certified and actual coverage from sealed static hero evidence."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Polygon
import numpy as np

from mower_pov.cases.coverage_v2 import convergence_report, swept_target_mask
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.hero import _truncate, hero_reference
from mower_pov.cases.reachability import build_reference
from mower_pov.cases.regions import region_mask, resolve_regions
from mower_pov.cases.schema import read_json

_COLORS = ("#436c3b", "#e3c389", "#d67864", "#b9cfd9")
_LAYERS = (("grass","#e4ead4"), ("paving","#d7d7ce"), ("solid","#8d513f"))


def _draw(ax, regions, reference, covered, trajectory, title, *, zoom=False):
    grid = reference.grid
    for kind, color in _LAYERS:
        for layer in regions.regions:
            if layer.kind == kind:
                ax.add_patch(Polygon(layer.polygon_xy_m, facecolor=color, edgecolor="white",
                                     linewidth=1.2, zorder=1))
    extent = (grid.x_m[0] - grid.resolution_m/2, grid.x_m[-1] + grid.resolution_m/2,
              grid.y_m[0] - grid.resolution_m/2, grid.y_m[-1] + grid.resolution_m/2)
    bins = np.full(grid.target_mask.shape, 3)
    bins[reference.achievable_mask] = 1
    bins[reference.proven_unreachable_mask] = 2
    bins[covered] = 0
    ax.imshow(np.ma.masked_array(bins, mask=~grid.target_mask), extent=extent, origin="lower",
              cmap=ListedColormap(_COLORS), vmin=0, vmax=3, interpolation="nearest", zorder=2)
    for shape in regions.regions:
        if shape.kind in {"drivable", "target"}:
            ax.add_patch(Polygon(shape.polygon_xy_m, fill=False,
                                 linestyle="--" if shape.kind == "drivable" else "-",
                                 edgecolor="#647261", linewidth=1, zorder=3))
    tr = trajectory
    xy = tr.position_m[:, :2]
    ax.plot(*xy.T, color="#243c3a", linewidth=1.7, zorder=4)
    ax.scatter(*xy[0], s=19, marker="o", color="#243c3a", zorder=5)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    poses = np.searchsorted(distance, np.linspace(0, distance[-1], 7))
    for idx in np.unique(np.minimum(poses, len(xy)-1)):
        turn = tr.unwrapped_yaw[idx]
        c, s = np.cos(turn), np.sin(turn)
        corners = np.array([[-.25,-.21],[.25,-.21],[.25,.21],[-.25,.21]])
        body = corners @ np.array([[c,s],[-s,c]]) + xy[idx]
        ax.add_patch(Polygon(body, fill=False, edgecolor="#243c3a", alpha=.45, linewidth=.8, zorder=4))
    ax.set(title=title, xlabel="x / m", ylabel="y / m", aspect="equal")
    if zoom:
        ax.set(xlim=(extent[0]-.22,extent[1]+.22), ylim=(extent[2]-.22,extent[3]+.22))
    else:
        ax.autoscale_view()
        ax.margins(.06)
    ax.grid(alpha=.13, zorder=0)


def measure(run, identifier, output):
    spec, trace, verdict = load_episode(run, identifier)
    if trace.trajectory is None:
        raise ValueError("a successful state recording is required for the coverage figure")
    trajectory = trace.trajectory
    regions = resolve_regions(spec)
    reference, witnesses = hero_reference(spec, regions, trace.terrain)
    if reference.reference_id != verdict["metrics"]["reference_id"]:
        raise ValueError("reconstructed reference differs from the sealed verdict")
    covered = swept_target_mask(trajectory, reference.grid, spec.robot.blade_radius_m)
    output.mkdir(parents=True, exist_ok=True)
    stage = read_json(Path(run)/"episodes"/identifier/"hero-stage.json")
    panels = [(regions, reference, covered, trajectory, "Executed route", False)]
    phase_evidence = {"case_id": identifier, "state_id": trace.state_id,
                      "target_id": reference.target_id, "reference_id": reference.reference_id}
    if spec.task == "corner":
        first = next(row["end_s"] for row in stage["segments"] if row["label"] == "first-pass")
        partial = _truncate(trajectory, first)
        before = swept_target_mask(partial, reference.grid, spec.robot.blade_radius_m)
        phase_evidence.update(first_pass_cut_m2=float(before.sum() * reference.grid.resolution_m**2),
                              second_pass_added_m2=float((covered & ~before).sum()
                                                         * reference.grid.resolution_m**2))
        panels += [(regions, reference, before, partial, "After first pass", True),
                   (regions, reference, covered, trajectory, "After second pass", True)]
    elif spec.task == "edge":
        wall_case = replace(spec, regions=tuple(replace(shape, kind="solid") if shape.kind=="paving" else shape
                                                for shape in spec.regions))
        wall_regions = resolve_regions(wall_case)
        wall_grid = build_reference(wall_case, wall_regions, [])
        contact_xy = trace.cut_state.wheel_contact_xy_m.reshape(-1, 2)
        phase_evidence.update(wheel_samples_on_paving=int(region_mask(regions, contact_xy, "paving").sum()),
                              wall_counterfactual_proven_unreachable_m2=float(
                                  wall_grid.proven_unreachable_mask.sum() * wall_grid.grid.resolution_m**2))
        panels.append((wall_regions, wall_grid, np.zeros_like(wall_grid.grid.target_mask), trajectory,
                       "Same path with a solid wall (invalid)", False))
    elif spec.task == "outside":
        panels.append((regions, reference, covered, trajectory, "Outside corner and wall strip", True))
        phase_evidence.update(cut_before_turn_m2=verdict["outside_before_turn_m2"],
                              added_after_turn_m2=verdict["outside_after_turn_m2"])
    elif spec.task == "combined":
        panels.append((regions, reference, covered, trajectory, "Final cut state in the fixed target", True))
        phase_evidence.update(coverage=verdict["metrics"],
                              actor_events=read_json(Path(run)/"episodes"/identifier/"actor-events.json"))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.1 * len(panels), 5.5), facecolor="#f8f8f1")
    for ax, panel in zip(np.atleast_1d(axes), panels, strict=True):
        _draw(ax, *panel[:-1], zoom=panel[-1])
    fig.suptitle(identifier + "  |  fixed target and continuous chassis path", fontsize=16, fontweight="bold")
    labels = ("Actual cut", "Witnessed reachable, uncut", "Proven unreachable", "Reachability uncertain")
    fig.legend(handles=[Patch(color=color, label=label) for color, label in zip(_COLORS, labels, strict=True)],
               loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0,.10,1,.9))
    fig.savefig(output/"geometry.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    phase_evidence["geometry_sha256"] = hash_file(output/"geometry.png")
    convergence = convergence_report(spec, trajectory, regions, witnesses)
    write_json(output/"convergence.json", convergence)
    write_json(output/"phases.json", phase_evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("case_id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.run, args.case_id, args.output)


if __name__ == "__main__":
    main()
