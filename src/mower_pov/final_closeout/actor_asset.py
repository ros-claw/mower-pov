"""Verify the U09 dog's source, texture dependencies and measured rest contract."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np


_REQUIRED_BONES = {
    "pelvis", "spine", "chest", "neck", "head", "tail", "tail_tip", "ear-1", "ear+1",
    *(f"{limb}_{side}.{joint}" for limb in ("front", "hind") for side in ("left", "right")
      for joint in ("upper", "lower", "paw")),
}
_REAR_HOCKS = {"hind_left.hock", "hind_right.hock"}
_ACTIONS = {"stand", "walk", "decelerate", "stop", "sniff", "turn_head", "resume"}
_LICENSES = {"GPL-3.0-or-later", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}
_ENVELOPE_M = np.array([[-.535, -.159, -.004], [.489, .159, .608]])


@dataclass(frozen=True)
class AuditResult:
    passed: bool
    issues: tuple[str, ...]


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _files(directory, records, label, issues):
    if not isinstance(records, list):
        issues.append(f"{label}: file records must be a list")
        return
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("file"), str):
            issues.append(f"{label}: missing local file path")
            continue
        relative = Path(record["file"])
        target = (directory / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(directory) or not target.is_file():
            issues.append(f"{label}: missing or out-of-package file {relative}")
        elif _hash(target) != record.get("sha256"):
            issues.append(f"{label}: sha256 differs for {relative}")


def validate_actor_asset(asset_path: Path, actor_contract: dict) -> AuditResult:
    """Check the primary source and audit data before sending the dog to motion review."""
    asset = Path(asset_path).resolve()
    issues = []
    files = actor_contract.get("sources", [])
    if not isinstance(files, list) or not any(
        isinstance(record, dict) and record.get("file") == asset.name for record in files
    ):
        issues.append("source: locked generator path is missing")
    _files(asset.parent, files, "source", issues)
    _files(asset.parent, actor_contract.get("textures"), "texture", issues)
    provenance = actor_contract.get("source")
    authors = actor_contract.get("authors")
    if (not isinstance(provenance, str) or not provenance.strip()
            or not isinstance(authors, list) or not authors
            or any(not isinstance(name, str) or not name.strip() for name in authors)):
        issues.append("provenance: original work or upstream origin and authors must be declared")
    license_name = actor_contract.get("license")
    if (not isinstance(license_name, str) or license_name not in _LICENSES
            or actor_contract.get("modifiable") is not True
            or actor_contract.get("redistributable") is not True):
        issues.append("license: modification and redistribution must be permitted")
    if actor_contract.get("units") != "m" or actor_contract.get("meters_per_unit") != 1.:
        issues.append("scale: dog coordinates must be authored in meters")
    bones = actor_contract.get("bones")
    if (not isinstance(bones, dict) or set(bones) not in (_REQUIRED_BONES, _REQUIRED_BONES | _REAR_HOCKS)
            or any(not isinstance(name, str) or not name for name in bones.values())
            or len(set(bones.values())) != len(bones)):
        issues.append("skeleton: missing or nonunique semantic bone mapping")
    actions = actor_contract.get("required_actions")
    if not isinstance(actions, list) or not all(action in actions for action in _ACTIONS):
        issues.append("actions: the declared review needs stand, walk, stops, sniff, turn and resume")
    try:
        bounds = np.asarray(actor_contract.get("bounds_m"), dtype=float)
        valid_bounds = (bounds.shape == (2, 3) and np.isfinite(bounds).all()
                        and np.all(bounds[1] > bounds[0])
                        and np.all(bounds[0] >= _ENVELOPE_M[0])
                        and np.all(bounds[1] <= _ENVELOPE_M[1])
                        and np.all(bounds[1] - bounds[0] >= (.85, .20, .50)))
    except (TypeError, ValueError):
        valid_bounds = False
    radius = actor_contract.get("rest_horizontal_radius_m")
    if (not valid_bounds or type(radius) not in (int, float) or not .42 <= radius <= .46):
        issues.append("envelope: rest geometry is outside the established small dog dimensions")
    return AuditResult(not issues, tuple(issues))
