from dataclasses import replace
from math import cos, pi, sin

import numpy as np

from mower_pov.cases.contracts_v2 import ActorSpec, WORLD_HZ
from mower_pov.cases.hero_motion import RouteBuilder, map_motion
from mower_pov.cases.observation import ActorEstimate, Observation
from mower_pov.cases.yard_navigation import observed_departure
from mower_pov.policies.task_execution import prepare_route

from test_yield_states import make_case, rectangle


def test_ordered_yard_inverse_preserves_unwrapped_heading():
    from mower_pov.cases.regions import transform_pose, world_to_local_transform

    transform = (1.1, .6, pi / 3)
    local = (.2, -.7, 3 * pi)
    turned = transform_pose(local, transform)
    np.testing.assert_allclose(turned, (1.806217782649107, .4232050807568878, 10 * pi / 3))
    np.testing.assert_allclose(transform_pose(turned, world_to_local_transform(transform)), local)


def test_ordered_hedgehog_detour_is_rigid_transform_invariant():
    actor = ActorSpec("hedgehog", "hedgehog", .16, (1.7, 0.))
    route = RouteBuilder((0., 0., 0.))
    route.go(2.8, 0., .30, True, "sweep-row-01")
    route.go(2.8, -1.65, .23, False, "headland")
    route.go(.1, -1.65, .30, True, "sweep-row-02")
    base, nominal = make_case(actor, segments=route.segments, duration=55)
    grass = rectangle("grass", -1., -2.5, 3.8, 1.1, "grass")
    drive = replace(grass, id="yard", kind="drivable")
    spec = replace(base, task="ordered-yard", regions=(grass, drive, base.regions[2]))

    def depart(transform):
        dx, dy, yaw = transform
        c, s = cos(yaw), sin(yaw)
        stop = (dx + .45 * c, dy + .45 * s, yaw)
        seen_animal = (dx + 1.7 * c, dy + 1.7 * s)
        rotated = map_motion(nominal, transform)
        steps = prepare_route(rotated, spec.robot)
        index = next(i for i, piece in enumerate(steps) if piece.label == "sweep-row-01")
        estimate = ActorEstimate(actor.id, actor.kind, seen_animal, (0., 0.), .188, 10.)
        observation = Observation(10., 10., stop, (0., 0.), (estimate,), "fresh")
        return observed_departure(replace(spec, transform=transform), steps, index, stop,
                                  observation, actor.id, 10 * WORLD_HZ, 6 * WORLD_HZ)

    local = depart((0., 0., 0.))
    transform = (1.1, .6, pi / 3)
    turned = depart(transform)
    assert local is not None and turned is not None
    assert local.rejoin_index == turned.rejoin_index
    assert local.static_clearance_m > .035 and turned.static_clearance_m > .035
    assert tuple((p.kind, p.label) for p in local.detour) == tuple((p.kind, p.label) for p in turned.detour)
    np.testing.assert_allclose([p.amount for p in local.detour], [p.amount for p in turned.detour])
    c, s = cos(transform[2]), sin(transform[2])
    x, y, yaw = local.rejoin_pose
    np.testing.assert_allclose(turned.rejoin_pose,
                               (transform[0] + c*x - s*y, transform[1] + s*x + c*y, yaw + transform[2]))
