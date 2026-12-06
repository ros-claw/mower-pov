"""Observation-constrained departure to another productive mowing row."""

from dataclasses import replace
from math import ceil, cos, hypot, pi, sin

from .contracts_v2 import RegionShape, WORLD_HZ
from .hero_motion import RouteBuilder, primitive_trace
from .irregular_routes import _Course
from .product_deferral import plan_departure
from .product_routes import lawn_spec
from .regions import transform_point, transform_pose, world_to_local_transform
from .yard_perception import classify_toy_route


def occupied_disc(identifier, center, radius, *, sides=16):
    """Circumscribe a circular safety envelope, including between vertices."""
    scale = radius / cos(pi / sides)
    return RegionShape(identifier, "solid", tuple(
        (center[0]+scale*cos((2*i+1)*pi/sides), center[1]+scale*sin((2*i+1)*pi/sides))
        for i in range(sides)
    ))


def clear_registered_toy(anchor, robot, clearance_m, observation, route, progress):
    """Use a conservative swept-path check for a registered stationary prop."""
    toy = next((item for item in observation.actor_estimates if item.kind=="toy"), None)
    if toy is None or observation.freshness != "fresh" or progress.complete:
        return observation
    if hypot(anchor.x-toy.xy_m[0], anchor.y-toy.xy_m[1]) > anchor.uncertainty+.045:
        # Changed measurements must still reach the reactive controller.
        return observation
    if hypot(anchor.x-observation.robot_pose[0], anchor.y-observation.robot_pose[1]) > 1.45:
        return observation
    samples = [observation.robot_pose]
    corner = hypot(robot.length_m,robot.width_m)/2
    horizon = .52
    for i, piece in enumerate(route[progress.segment_index:], start=progress.segment_index):
        travel = progress.travel if i == progress.segment_index else 0.
        metric = abs(piece.v_scale)+abs(piece.omega_scale)*corner
        advance = min((piece.distance-travel)*metric, horizon)
        if advance <= 1e-9:
            continue
        count = ceil(advance/.018)
        samples.extend(piece.pose_at(travel + advance*slot/(metric*count)) for slot in range(1,count+1))
        horizon -= advance
        if horizon <= 1e-9:
            break
    certificate = classify_toy_route(anchor,samples,robot,clearance_m)
    if certificate.status != "clear":
        return observation
    return replace(observation,actor_estimates=tuple(item for item in observation.actor_estimates if item is not toy))


def _departures(course, pose, destination):
    for reverse in (.23, .34, .48, .62):
        route = RouteBuilder(pose)
        route.reverse(reverse, "animal-retreat")
        try:
            course.connect(route, destination[:2], "animal-next-row")
        except ValueError:
            continue
        route.pivot(destination[2], "animal-rejoin-align")
        yield tuple(route.segments)


def observed_departure(mapped_spec, route, index, pose, observation, actor_id, tick, wait_tick):
    """Use the delivered animal estimate and the known map to switch rows."""
    animal = next((row for row in observation.actor_estimates if row.id == actor_id), None)
    if animal is None or tick / WORLD_HZ - animal.sample_time_s > .15:
        return None
    inverse = None
    center, velocity, local_pose = animal.xy_m, animal.velocity_mps, pose
    if mapped_spec.task == "ordered-yard" and mapped_spec.transform != (0., 0., 0.):
        inverse = world_to_local_transform(mapped_spec.transform)
        center = transform_point(center, inverse)
        velocity = transform_point(velocity, (0., 0., inverse[2]))
        local_pose = transform_pose(pose, inverse)
    if max(abs(v) for v in velocity) > .08:
        return None
    fixed = lawn_spec(mapped_spec)
    risk_radius = animal.radius_m + mapped_spec.animal_keepout_m - mapped_spec.clearance_m
    zone = occupied_disc("observed-hedgehog", center, risk_radius + .017)
    verified = replace(fixed, regions=(*fixed.regions, zone))
    graph_zone = occupied_disc("observed-hedgehog-route", center, risk_radius + .09)
    local = replace(fixed, transform=(0., 0., 0.)) if inverse is not None else fixed
    course = _Course(replace(local, regions=(*local.regions, graph_zone)))
    targets = [i for i, step in enumerate(route) if i > index and step.kind == "line"
               and step.label.startswith("sweep-row-")][:4]
    candidates = []
    for order, next_row in enumerate(targets):
        destination = route[next_row].origin
        if inverse is not None:
            destination = transform_pose(destination, inverse)
        for pieces in _departures(course, local_pose, destination):
            preview = primitive_trace(local_pose, pieces, fixed.robot)
            # Charge for moving a work row to the deferred queue. A closer
            # productive start can still be preferable to crossing the yard.
            candidates.append((preview.time_s[-1] + 1.6*order, next_row, pieces))
    for _, next_row, pieces in sorted(candidates, key=lambda item: item[0]):
        # Relative primitives transport rigidly, while certification and the
        # recorded stop and rejoin poses use the actual world coordinates.
        decision = plan_departure(verified, route, index, pose, lambda *_: pieces,
                                  actor_id, tick, wait_tick, rejoin_index=next_row)
        if decision is not None:
            return decision
    return None
