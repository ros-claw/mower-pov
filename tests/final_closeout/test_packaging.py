from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from mower_pov.final_closeout.geometry_audit import (
    audit_packaging, presentation_280_profile, research_408_profile, resolved_profile,
)


def test_historical_sweep_intersects_the_original_drive_tires():
    audit = audit_packaging(research_408_profile(), ((0., 0., 0.), (1., 0., 0.)))
    assert audit.status == "research_geometry_only"
    assert {finding.component for finding in audit.findings if finding.code == "sweep_intersection"} >= {
        "left", "right", "rear-caster", "front-roller",
    }


def test_new_wheels_fit_the_original_track_and_clear_the_small_deck():
    profile = presentation_280_profile()
    audit = audit_packaging(profile, ((0., 0., 0.),))
    assert audit.status == "geometry_verified"
    assert profile.track_m == .32
    assert profile.blade_radius_m == .14 and profile.guard_radius_m == .144
    assert profile.wheels[0].center_m[1] == .16
    assert .002 <= audit.minimum_guard_clearance_m <= .003


def test_presentation_cutter_plane_matches_the_sealed_grass_height():
    profile = presentation_280_profile()
    assert sum(profile.blade_z_m) / 2 == pytest.approx(.045)
    assert profile.guard_z_m[0] - profile.blade_z_m[1] >= .006
    assert resolved_profile(profile.id, profile, cut_height_m=.045) == profile
    with pytest.raises(ValueError, match="cut height"):
        resolved_profile(profile.id, profile, cut_height_m=.030)


@pytest.mark.parametrize(("change", "code"), (
    (lambda wheel: replace(wheel, half_width_m=.056), "outside_collision_envelope"),
    (lambda wheel: replace(wheel, axis=(0., -1., 0.)), "axle_sign"),
    (lambda wheel: replace(wheel, scale=(1., -1., 1.)), "axle_sign"),
))
def test_bad_wheel_geometry_cannot_pass_packaging(change, code):
    profile = presentation_280_profile()
    broken = replace(profile, wheels=(change(profile.wheels[0]), *profile.wheels[1:]))
    assert code in {finding.code for finding in audit_packaging(broken, ()).findings}


def test_charger_mates_the_forward_contact_end():
    profile = replace(presentation_280_profile(), contact_x_m=-.175)
    audit = audit_packaging(profile, ())
    assert "contact_direction" in {finding.code for finding in audit.findings}


@pytest.mark.parametrize("profile", (research_408_profile(), presentation_280_profile()))
def test_versioned_profile_snapshot_matches_runtime(profile):
    root = Path(__file__).resolve().parents[2]
    snapshot = json.loads((root / "configs" / "robot-profiles" / f"{profile.id}.json").read_text())
    assert snapshot.pop("status") == audit_packaging(profile, ()).status
    assert snapshot.pop("numeric_change")
    assert snapshot == json.loads(json.dumps(asdict(profile)))
