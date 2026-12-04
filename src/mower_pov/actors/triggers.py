"""Independent clock and position triggers for the causal replay world."""

from dataclasses import dataclass, replace
from math import atan2, ceil, cos, hypot, sin

import numpy as np

from ..cases.contracts_v2 import EventSpec, HeroSpec, Point, WORLD_HZ
from ..cases.regions import polygon_mask


@dataclass(frozen=True)
class ActorState:
    id: str
    kind: str
    radius_m: float
    xy_m: Point
    yaw: float = 0.
    distance_m: float = 0.
    active_event: int | None = None
    waypoint_index: int = 0
    elapsed_ticks: int = 0
    waypoint_origin_m: Point | None = None


@dataclass(frozen=True)
class EventState:
    inside: bool = False
    count: int = 0


@dataclass(frozen=True)
class ActorEvent:
    time_s: float
    event_id: str
    actor_id: str
    kind: str
    count: int
    xy_m: Point


@dataclass(frozen=True)
class ActorProgram:
    event: EventSpec
    actor_index: int
    gate: tuple[Point, ...]
    bounds: tuple[float, float, float, float]
    waypoints: tuple[tuple[Point, int], ...]
    start_tick: int | None

    def contains(self, xy):
        x, y = xy
        x0, y0, x1, y1 = self.bounds
        return (x0 <= x <= x1 and y0 <= y <= y1
                and bool(polygon_mask(np.array([xy]), self.gate)[0]))

    def record(self, tick, actor, state, kind):
        return ActorEvent(tick / WORLD_HZ, self.event.id, actor.id, kind, state.count, actor.xy_m)


def prepare_actor_events(spec: HeroSpec):
    x0, y0, angle = spec.transform
    c, s = cos(angle), sin(angle)

    def world(xy):
        x, y = xy
        return x0 + c * x - s * y, y0 + s * x + c * y

    actors = tuple(ActorState(a.id, a.kind, a.radius_m, world(a.initial_xy_m))
                   for a in spec.actors)
    actor_index = {actor.id: index for index, actor in enumerate(actors)}
    regions = {region.id: region for region in spec.regions}
    programs = []
    for index, event in enumerate(spec.events):
        gate = (tuple(map(world, regions[event.trigger_region_id].polygon_xy_m))
                if event.trigger_region_id is not None else ())
        x, y = zip(*gate) if gate else ((0.,), (0.,))
        event = replace(event, id=event.id or f"{event.actor_id}:{event.trigger_region_id or 'clock'}:{index}")
        points = tuple((world(point.xy_m), ceil(point.travel_s * WORLD_HZ))
                       for point in event.waypoints)
        start_tick = ceil(event.start_s * WORLD_HZ) if event.start_s is not None else None
        programs.append(ActorProgram(event, actor_index[event.actor_id], gate,
                                     (min(x), min(y), max(x), max(y)), points, start_tick))
    return tuple(programs), actors, tuple(EventState() for _ in programs)


def update_actor_events(programs, actors, event_states, mower_xy, tick):
    """Launch scheduled events at their world tick and gates on position entry."""
    actors = list(actors)
    next_states, events = [], []
    for index, (program, state) in enumerate(zip(programs, event_states, strict=True)):
        inside = program.contains(mower_xy) if program.start_tick is None else tick >= program.start_tick
        actor = actors[program.actor_index]
        if (inside and not state.inside and (not state.count or program.event.repeat)
                and actor.active_event is None):
            state = EventState(inside, state.count + 1)
            events.append(program.record(tick, actor, state, "triggered"))
            if program.waypoints:
                actors[program.actor_index] = replace(
                    actor, active_event=index, waypoint_index=0, elapsed_ticks=0,
                    waypoint_origin_m=actor.xy_m,
                )
            else:
                events.append(program.record(tick, actor, state, "completed"))
        elif state.inside != inside:
            state = replace(state, inside=inside)
        next_states.append(state)
    return tuple(actors), tuple(next_states), tuple(events)


def advance_actors(programs, actors, event_states, tick):
    """Advance each existing actor one world tick and retain it at its endpoint."""
    next_actors, events = [], []
    for actor in actors:
        if actor.active_event is not None:
            program = programs[actor.active_event]
            goal, ticks = program.waypoints[actor.waypoint_index]
            elapsed = actor.elapsed_ticks + 1
            x0, y0 = actor.waypoint_origin_m
            dx, dy = goal[0] - x0, goal[1] - y0
            length = hypot(dx, dy)
            ratio = elapsed / ticks
            at_goal = elapsed == ticks
            actor = replace(actor, xy_m=goal if at_goal else (x0 + ratio * dx, y0 + ratio * dy),
                            distance_m=actor.distance_m + length / ticks, elapsed_ticks=elapsed,
                            yaw=atan2(dy, dx) if length else actor.yaw)
            if at_goal:
                next_index = actor.waypoint_index + 1
                if next_index < len(program.waypoints):
                    actor = replace(actor, elapsed_ticks=0, waypoint_index=next_index,
                                    waypoint_origin_m=goal)
                else:
                    events.append(program.record(tick, actor, event_states[actor.active_event], "completed"))
                    actor = replace(actor, active_event=None, waypoint_origin_m=None)
        next_actors.append(actor)
    return tuple(next_actors), tuple(events)
