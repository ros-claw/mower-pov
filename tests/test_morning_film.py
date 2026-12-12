"""Mission, camera and sound must share one real clock, including across shards."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

DOCK = dict(undock_s=2.35, corridor_start_s=370., charging_start_s=375.,
            reveal_start_s=376.6, reveal_end_s=388.6, dock_pose=(-3.52, -.78, np.pi))


def test_film_pins_a_coherent_version_and_preserves_older_editions():
    from render_product_raw import film_edition

    current = film_edition("U10-morning-yard")
    assert current.preset == "continuous-hd"
    assert current.profile == "u09-presentation-280"
    assert current.art == "morning-yard"
    assert current.hud_size == (468, 276)
    assert current.filename == "U10-晨光里的后院-完整原速.mp4"
    old = film_edition("U09-280-u08-planner")
    assert old.hud_size == (312, 184)
    assert old.art is None
    assert old.filename == "U09-家庭庭院割草-完整原速.mp4"


def test_morning_rejects_legacy_hud_even_when_state_and_duration_match(tmp_path):
    from render_product_raw import _hud_artifact, film_edition, write_json

    hud = tmp_path / "map.mkv"
    write_json(hud.with_suffix(".json"), dict(state_id="run", frame_count=10, fps=30,
                                             width=312, height=184, first_frame=0, last_frame=9))
    with pytest.raises(ValueError, match="HUD"):
        _hud_artifact(hud, "run", 10, film_edition("U10-morning-yard"))


def test_morning_camera_is_rigid_throughout_work_and_has_no_edit_at_mount():
    from mower_pov.rendering.blender_product_camera import morning_shot

    anchor = np.array([-3.63, -.78, .22])
    for time in (7., 20., 99., 345., 370.):
        assert morning_shot(DOCK, anchor, time) is None
    samples = np.arange(0, 390, 1 / 30)
    poses = [morning_shot(DOCK, anchor, t) for t in samples]
    path = np.array([anchor if p is None else p.position for p in poses])
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) < .06
    assert np.min(path[:, 2]) >= .2199
    assert np.linalg.norm(path[0] - path[-1]) > 4.
    assert np.allclose(path[-1], path[-85])
    assert np.allclose(path[375*30], path[376*30])


def test_morning_garden_has_late_phrases_and_actual_dock_cues():
    from mower_pov.morning_sound import add_cues

    rate = 8000
    left = np.zeros((rate * 390, 2), dtype="f")
    right = left.copy()
    add_cues(left, rate, 99, DOCK)
    add_cues(right, rate, 99, {**DOCK, "charging_start_s": 380.})
    assert np.array_equal(left[:375*rate], right[:375*rate])
    assert np.any(left[240*rate:350*rate])
    assert (np.abs(left - right)[375*rate:376*rate]).max() > .005
    assert np.array_equal(left[382*rate:], right[382*rate:])
    assert np.max(abs(left)) < .18


def test_collar_has_thickness_closed_sides_and_stays_inside_actor_envelope():
    from mower_pov.rendering.blender_hero_life import collar_mesh

    from collections import Counter
    points, faces = collar_mesh()
    assert np.linalg.norm(points[:, :2], axis=1).max() < .46
    incidence = Counter(tuple(sorted((i, j))) for face in faces
                        for i, j in zip(face, face[1:] + face[:1]))
    assert set(incidence.values()) == {2}
    assert np.ptp(points[:, 1]) > .13


def test_contact_audio_never_leads_landing_and_places_sound_on_correct_side():
    from mower_pov.morning_sound import add_footfall
    samples = np.zeros((4800, 2), dtype="f")
    add_footfall(samples, 48000, .04, .85, 1.5, np.random.default_rng(203))
    assert not samples[:1920].any()
    power = np.sum(samples**2, axis=0)
    assert power[1] > power[0] > 0
    assert np.isfinite(samples).all()


def test_one_entry_point_keeps_offline_mission_independent_of_blender(tmp_path):
    from produce_morning import production_steps

    steps = production_steps(tmp_path, tmp_path/"out", "0,1", None)
    assert list(steps) == ["simulate", "measure", "baseline", "compare", "map", "render", "encode", "review"]
    assert "scripts/morning_review.py" in steps["review"]
    assert steps["compare"][steps["compare"].index("--old-run")+1] == str(tmp_path/"baseline")
    assert "cases" in steps["simulate"] and "run" in steps["simulate"]
    assert "blender" not in " ".join(steps["simulate"])
    assert steps["encode"][steps["encode"].index("--hud") + 1] == steps["map"][-1]
    assert "U10-morning-yard" in steps["render"] and "U10-morning-yard" in steps["encode"]
    assert steps["render"][steps["render"].index("--gpus")+1] == "0,1"
    with pytest.raises(ValueError, match="scratch"):
        production_steps(tmp_path/"out", tmp_path/"out", "0", None)
