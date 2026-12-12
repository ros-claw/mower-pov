"""Canonical scenario identity, independent of the file's checkout path."""

from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .contracts import ResolvedCase, ScenarioSpec


def resolve_case(spec: ScenarioSpec, seed: int) -> ResolvedCase:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an unsigned 63-bit integer")
    return replace(spec.case, seed=seed)


def scenario_digest(case: ResolvedCase) -> str:
    if case.version == 2:
        from .contracts_v2 import hero_identity_data

        return canonical_digest(hero_identity_data(case))
    return canonical_digest(asdict(case))


def canonical_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


_KERNEL_FILES = (
    "actors/behavior.py", "cache.py", "contracts.py", "controller.py", "course.py",
    "course_coverage.py", "course_layout.py", "cutting.py", "events.py", "motion.py",
    "obstacles.py", "terrain.py", "policies/base.py", "policies/legacy.py",
    "cases/contracts.py", "cases/legacy.py", "cases/resolve.py",
)
_JUDGE_FILES = ("cases/evaluation.py", "cases/geometry.py", "cases/metrics.py")
_RUNNER_FILES = ("cases/evidence.py", "cases/runner.py", "cases/schema.py", "cases/scenario-v1.schema.json")


_HERO_FILES = (
    "cases/contracts_v2.py", "cases/schema_v2.py", "cases/scenario-v2.schema.json",
    "cases/hero.py", "cases/hero_motion.py", "cases/regions.py", "cases/boundary_geometry.py",
    "cases/coverage_v2.py", "cases/reachability.py", "policies/edge_coverage.py",
    "cases/obstacle_heroes.py", "cases/combined_course.py", "cases/observation.py", "cases/dynamic.py",
    "actors/triggers.py", "policies/task_execution.py", "policies/yield_controller.py",
    "cases/continuous_episode.py", "cases/continuous_layout.py", "cases/continuous_planner.py",
    "cases/enclosed_course.py", "cases/enclosed_routes.py", "cases/irregular_routes.py",
    "cases/product_course.py", "cases/product_routes.py", "cases/product_dock.py", "cases/product_deferral.py",
    "cases/efficient_product.py", "cases/efficient_routes.py", "cases/efficient_edges.py",
    "cases/perception_product.py", "cases/precision_perimeter.py", "cases/toy_vision.py",
    "cases/yard_mission.py", "cases/yard_navigation.py", "cases/yard_perception.py",
    "cases/structured_sweep.py", "cases/adaptive_perimeter.py",
    "cases/ordered_mowing.py", "cases/ordered_finish.py", "cases/ordered_corners.py",
    "cases/tangent_sweep.py",
)


@lru_cache(maxsize=4)
def source_digest(component):
    """Hash numeric and adjudication sources independently of Blender assets."""
    selected = {"kernel": _KERNEL_FILES, "judge": _JUDGE_FILES, "runner": _RUNNER_FILES,
                "hero": _KERNEL_FILES + _JUDGE_FILES + _HERO_FILES}[component]
    root = Path(__file__).resolve().parents[1]
    return canonical_digest({name: sha256((root / name).read_bytes()).hexdigest()
                             for name in selected})
