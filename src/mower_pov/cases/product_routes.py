"""U04 mowing routes. The apron belongs to docking, while the blade stays on turf."""

from dataclasses import replace
from math import acos, sin

import numpy as np

from . import irregular_routes
from .boundary_geometry import minimum_clearance
from .coverage_v2 import swept_target_mask
from .hero_motion import RouteBuilder, Segment, primitive_trace
from .regions import resolve_regions


WORK_START = (-2., .88, 0.)
INNER_PERIMETER_INSET_M = .420


def lawn_spec(spec):
    grass, = (shape for shape in spec.regions if shape.kind == "grass")
    regions = tuple(replace(shape, polygon_xy_m=grass.polygon_xy_m) if shape.kind == "drivable" else shape
                    for shape in spec.regions if shape.id != "u04-dock-back")
    return replace(spec, regions=regions, initial_pose=WORK_START)


def interior_legs(spec):
    course = irregular_routes._Course(lawn_spec(spec))
    route = RouteBuilder(course.initial)
    dog_start, dog_finish = course.rows(irregular_routes.DOG_ROW)[0]
    route.reverse(route.x - dog_start[0], "dog-row-stage")
    route.go(*dog_finish,.30,True,"interior-dog-row")
    (hedge_west, hedge_east), = course.rows(irregular_routes.HEDGEHOG_ROW)
    course.connect(route,(hedge_east[0],-.724),"hedgehog-row-stage")
    route.go(*hedge_east,.23,False,"hedgehog-row-entry")
    route.go(*hedge_west,.30,True,"interior-hedgehog-row")
    # The next planned job is on the west side, beyond the animal's buffer.
    for y in (-.586,-.352):
        row = course.rows(y)
        irregular_routes._cut_rows(course,route,row[:1],"interior-west-row")
    work = [span for y in (.64,.410,.164,-.088,-.352,-.586)
            for span in course.rows(y)[int(y in (-.586,-.352)):]]
    irregular_routes._cut_rows(course,route,work,"interior-main")
    return tuple(route.segments)


def alternate_legs(spec, pose, interrupted_row_end_pose):
    """Retreat then rejoin on the other side via the cleared north corridor."""
    course = irregular_routes._Course(lawn_spec(spec))
    route = RouteBuilder(pose)
    distance = (1.86 - route.x) / -np.cos(route.yaw)
    if distance < .05 or abs(np.sin(route.yaw)) > .001:
        raise ValueError("the interrupted westbound row has no suitable reverse refuge")
    route.reverse(distance,"hedgehog-retreat")
    route.go(1.86,.55,.26,False,"hedgehog-detour-away")
    route.go(-1.30,.55,.30,False,"hedgehog-detour-north")
    course.connect(route,interrupted_row_end_pose[:2],"hedgehog-detour-rejoin")
    route.pivot(interrupted_row_end_pose[2],"hedgehog-detour-heading")
    return tuple(route.segments)


def recovery_legs(spec, pose, grid, pending):
    """Return only to the measured swept-ground deficit of the hedgehog row."""
    if pending.shape != grid.target_mask.shape or np.any(pending & ~grid.target_mask):
        raise ValueError("hedgehog recovery requires a residual mask on the locked turf grid")
    _, columns = np.nonzero(pending)
    if not len(columns):
        return ()
    course = irregular_routes._Course(lawn_spec(spec))
    y = irregular_routes.HEDGEHOG_ROW
    (west, east), = course.rows(y)
    lower, upper = np.clip(grid.x_m[[columns.min(),columns.max()]],west[0],east[0])
    lower = min(lower,east[0]-.005)
    # Enter and leave along the tangent. This row clears the toy with the
    # short side of the chassis, and working endpoints beside it cannot turn.
    route = RouteBuilder(pose)
    course.connect(route,(west[0],y+.10),"recovery-hedgehog-west-stage")
    route.go(*west,.24,False,"recovery-hedgehog-row-entry")
    route.go(lower,y,.24,False,"recovery-hedgehog-align")
    route.go(max(upper,lower+.005),y,.27,True,"recovery-hedgehog-cut")
    route.go(east[0],y,.25,False,"recovery-hedgehog-exit")
    return tuple(route.segments)


def _trim_faces(course):
    offsets = course.side_clearance - .003
    for index,(lower,upper) in enumerate(sorted(course.obstacles,key=lambda box: box[0][0])):
        for axis in (0,1):
            other = 1-axis
            for side, face in enumerate((lower[other] - offsets, upper[other] + offsets)):
                staged = (lower[axis]-course.rotation_inset-.003,
                          upper[axis]+course.rotation_inset+.003)
                bounds = course.limits(face,axis)
                work = max(bounds[0]+.001,staged[0]),min(bounds[1]-.001,staged[1])
                if work[1] <= work[0]+.025:
                    continue

                def xy(value):
                    return (value,face) if axis==0 else (face,value)

                yield (f"inner-trim-{index+1}-{axis}-{side}",tuple(map(xy,staged)),
                       tuple(map(xy,work)))


def _face_route(course,pose,label,staged,work):
    route = RouteBuilder(pose)
    course.connect(route,staged[0],label+"-transfer")
    route.go(*work[0],.22,False,label+"-align")
    route.go(*work[1],.21,True,label+"-cut")
    route.go(*staged[1],.22,False,label+"-exit")
    return tuple(route.segments)


def inner_trim_legs(spec, pose, grid, cut):
    """Select collision-certified face passes for their newly cut cells per second."""
    if cut.shape != grid.target_mask.shape or np.any(cut & ~grid.target_mask):
        raise ValueError("inner trim requires a covered mask on the locked turf grid")
    spec = lawn_spec(spec)
    regions = resolve_regions(spec)
    course = irregular_routes._Course(spec)
    reserve = irregular_routes.boundary_edge_distances(regions,grid).min(axis=0) < irregular_routes.RESERVED_BAND_M
    remainder = grid.target_mask & ~reserve & ~cut
    pending = list(_trim_faces(course))
    selected = []
    while pending:
        candidates = []
        for index,(name,staged,work) in enumerate(pending):
            for side in (1,-1):
                try:
                    legs = _face_route(course,pose,name,staged[::side],work[::side])
                except ValueError:
                    continue
                motion = primitive_trace(pose,legs,spec.robot)
                cells = swept_target_mask(motion,grid,spec.robot.blade_radius_m)
                gain = np.count_nonzero(cells & remainder)*grid.resolution_m**2
                if gain < .008 or np.any(cells & reserve):
                    continue
                result = minimum_clearance(motion.xy,motion.yaw,motion.time_s,regions,
                                           spec.robot,spec.clearance_m,motion.cut_enabled)
                if result.safe:
                    candidates.append((gain/motion.time_s[-1],index,side,legs,motion,cells))
        if not candidates:
            break
        _,index,_,legs,motion,cells = max(candidates,key=lambda row:row[:3])
        selected.extend(legs)
        pending.pop(index)
        pose = (*motion.xy[-1],motion.yaw[-1])
        remainder &= ~cells
    return tuple(selected)


def inner_perimeter_legs(spec, pose):
    """Mow the inner side of the same lawn boundary before the outside lap."""
    legs = irregular_routes.edge_legs(lawn_spec(spec), pose, inset_m=INNER_PERIMETER_INSET_M,
                                     fillet_radius_m=.47)
    return tuple(replace(leg, label=leg.label.replace("trim-", "inner-perimeter-", 1)) for leg in legs)


def edge_legs(spec, pose):
    spec = lawn_spec(spec)
    regions = resolve_regions(spec)
    regular = irregular_routes.edge_legs(spec,pose)
    radius, lateral = 4.5,.030
    angle = acos(1 - lateral/(2*radius))
    length = 4*radius*sin(angle)
    ends = .12
    proposed = []
    for leg in regular:
        if (leg.kind != "line" or not leg.blade_command or not leg.label.startswith("trim-")
                or leg.amount <= length+2*ends+.24):
            proposed.append(leg)
            continue
        proposed += [
            replace(leg,amount=ends),
            Segment("arc",-angle,.63,True,leg.label+"-out-a",radius),
            Segment("arc",angle,.63,True,leg.label+"-out-b",radius),
            replace(leg,amount=leg.amount-length-2*ends,label=leg.label+"-tight"),
            Segment("arc",angle,.63,True,leg.label+"-in-a",radius),
            Segment("arc",-angle,.63,True,leg.label+"-in-b",radius),
            replace(leg,amount=ends,label=leg.label+"-exit"),
        ]
    motion = primitive_trace(pose,proposed,spec.robot)
    clearance = minimum_clearance(motion.xy,motion.yaw,motion.time_s,regions,
                                  spec.robot,spec.clearance_m,motion.cut_enabled)
    return tuple(proposed) if clearance.safe else regular
