"""Opening route through the continuous backyard in scenario-local coordinates."""

from .contracts_v2 import HeroSpec
from .hero_motion import RouteBuilder, Segment


def opening_legs(spec: HeroSpec) -> tuple[Segment, ...]:
    """Cut the edge and adjacent row before working through the garden encounters."""
    route = RouteBuilder(spec.initial_pose)
    route.go(1.86, .05, .28, True, "flush-edge-pass")
    route.go(1.86, .28, .16, False, "east-apron-turn")
    route.go(-.97, .28, .27, True, "adjacent-return-pass")

    # The hose blocks a continued approach onto the west apron. Slow down
    # along the edge row and shift laterally just inside its curled end.
    route.go(-1.58, .28, .16, True, "hose-approach")
    route.go(-1.58, .54, .12, False, "hose-bypass-tip")
    route.go(1.62, .54, .27, True, "hose-resume-cutting")

    # Follow the outside corner of the raised bed and straighten before the
    # parallel brick faces, where the blade stays off on the paving.
    route.go(2.64, .54, .17, False, "planter-outer-edge")
    route.go(2.64, 1.95, .15, False, "planter-aisle")
    route.go(1.58, 1.95, .20, False, "north-apron-turn")
    route.go(1.58, 1.28, .18, False, "north-apron-lawn-entry")

    # Actual mower poses trigger the animal paths. The causal safety policy
    # decides when the mower brakes, waits and resumes along the same rows.
    route.go(-1.57, 1.28, .24, True, "dog-crossing-pass")
    route.go(-1.57, .79, .16, False, "hedgehog-row-turn")
    route.go(1.57, .79, .24, True, "hedgehog-hold-pass")
    return tuple(route.segments)
