"""Behavioral checks for the live U10 inset."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mower_pov.cases.schema import read_json
from mower_pov.cases.schema_v2 import parse_hero_spec


@pytest.fixture
def course():
    return dict(
        strategy="ordered-yard-coverage", undock_s=.1, work_start_s=.3, route_intents=[],
        dock_pose=[-3.52, -.78, np.pi], perception=dict(handoff_s=1., map_updates=[
            dict(time_s=.5, x_m=1., y_m=.5, radius_m=.16, uncertainty_m=.1)
        ], animal_map_updates=[dict(time_s=2., kind="dog", x_m=-1., y_m=.2)]),
        deferral=dict(time_s=3., skipped_end_pose=[-1.4, -.2, 0.]),
        recovery_start_s=5., recovery_done_s=6., obstacle_trim_start_s=6.,
        inner_start_s=7., inner_done_s=7., trim_start_s=7., return_start_s=8.,
        docking=dict(corridor_start_s=8.5, charging_start_s=9., reveal_start_s=10.),
    )


@pytest.fixture
def mission(course):
    spec = parse_hero_spec(read_json(
        Path(__file__).resolve().parents[1] / "scenarios/hero-video-v1/U08-ordered-mowing.json"))
    cut = np.full((100, 120), np.inf)
    cut[48:52, 68:72] = 4.
    trace = SimpleNamespace(
        config=SimpleNamespace(render=SimpleNamespace(fps=30), frame_count=481),
        trajectory=SimpleNamespace(time_s=np.array([0., 16.]),
                                   position_m=np.array([[-3.52, -.78, 0.], [-3.52, -.78, 0.]]),
                                   unwrapped_yaw=np.array([np.pi, np.pi])),
        terrain=SimpleNamespace(cell_size_m=.1, origin_xy_m=np.array([-6., -5.])),
        cut_state=SimpleNamespace(t_first_cut_s=cut),
    )
    return spec, trace, course, []


def test_observed_objects_appear_only_on_measurement_and_animals_expire(mission):
    from product_minimap import make_minimap

    observed = make_minimap(*mission, style="morning-yard")
    mission[2]["perception"].update(animal_map_updates=[], map_updates=[])
    empty = make_minimap(*mission, style="morning-yard")
    for frame in (0, 14):
        assert observed.frame(frame).tobytes() == empty.frame(frame).tobytes()
    assert observed.frame(15).tobytes() != empty.frame(15).tobytes()

    # Compare against the toy-only view to isolate animal expiry.
    mission[2]["perception"]["map_updates"] = [dict(
        time_s=.5, x_m=1., y_m=.5, radius_m=.16, uncertainty_m=.1)]
    toy = make_minimap(*mission, style="morning-yard")
    for frame, appears in ((59, False), (60, True), (69, True), (70, False)):
        assert (observed.frame(frame).tobytes() != toy.frame(frame).tobytes()) == appears


def test_action_precedence_and_revisit_boundaries(course):
    from morning_yard_map import decisions

    course["route_intents"] = [dict(start_s=3., end_s=4., label="避让后换行")]
    actions = [dict(time_s=2., mode="WAIT", blocked_by="hedgehog"),
               dict(time_s=3., mode="DETOUR", blocked_by=""),
               dict(time_s=4., mode="MOW", blocked_by="")]
    phases = decisions(course, actions, np.array([1.9, 2., 2.99, 3., 4., 5., 6.]))
    assert [x.kind for x in phases] == ["observe", "wait", "wait", "defer", "work", "revisit", "work"]
    assert "刺猬" in phases[1].label


def test_frame_size_fade_and_first_cut_boundary(mission):
    from product_minimap import make_minimap

    hud = make_minimap(*mission, style="morning-yard")
    early = hud.frame(119)
    assert early.size == (468, 276)
    assert early.mode == "RGBA" and early.getpixel((0, 0))[3] == 0
    assert hud.cut_fraction == 0
    hud.frame(120)
    assert hud.cut_fraction > 0
    assert 0 < hud.frame(420).getchannel("A").getextrema()[1] < 255
    assert hud.frame(450).getbbox() is None
    with pytest.raises(ValueError):
        hud.frame(119)
    assert make_minimap(*mission).frame_count == 481


def test_fully_cut_pixels_never_overflow_at_fractional_projection(mission):
    """A 1 cm cell centered exactly on a screen boundary belongs to one pixel."""
    from product_minimap import make_minimap

    mission[1].cut_state.t_first_cut_s[:] = 0.
    hud = make_minimap(*mission, style="morning-yard")
    fraction, _, strength = hud.coverage.advance(0.)
    assert fraction == 1
    assert 0 < strength.min() <= strength.max() <= 1


def test_reverse_travel_flips_direction_arrow_while_preserving_body_heading(mission):
    from product_minimap import make_minimap

    mission[1].trajectory.position_m[1, 0] += 1.
    mission[1].trajectory.time_s[1] = .5
    hud = make_minimap(*mission, style="morning-yard")
    assert hud.travel[0] == 0
    assert hud.travel[15] == -1
    assert abs(hud.yaw[15]) == 180


def test_cinematic_opening_stays_clear_until_undock(mission):
    from product_minimap import make_minimap

    mission[2]["undock_s"] = 2.35
    hud = make_minimap(*mission, style="morning-yard")
    assert hud.frame(39).getbbox() is None
    assert 0 < hud.frame(54).getchannel("A").getextrema()[1] < 255
    assert hud.frame(71).getchannel("A").getextrema()[1] == 255


def test_lossless_stream_has_matching_prefade_png_and_manifest(mission, tmp_path):
    import shutil
    import subprocess
    from PIL import Image
    from product_minimap import encode_minimap, make_minimap
    from mower_pov.cases.evidence import hash_file

    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg unavailable")
    mission[1].config.frame_count = 7
    mission[2]["docking"]["reveal_start_s"] = -2.84
    hud = make_minimap(*mission, style="morning-yard")
    movie = tmp_path/"map.mkv"
    encode_minimap(hud, movie, "test-state")
    meta = read_json(movie.with_suffix(".json"))
    assert meta["state_id"] == "test-state"
    assert meta["sha256"] == hash_file(movie)
    assert meta["style"] == "morning-yard"
    assert meta["still_frame"] == 4
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(movie), "-pix_fmt", "rgba", "-f", "rawvideo", "-"
    ])
    frame_size = 468*276*4
    assert len(pixels) == 7*frame_size
    assert pixels[4*frame_size:5*frame_size] == Image.open(movie.with_suffix(".png")).tobytes()


def test_connectors_do_not_flash_stale_dock_or_planter_labels(course):
    from morning_yard_map import decisions

    course.update(work_start_s=5., obstacle_trim_done_s=6.1)
    times = np.array([4.7, 5.1, 6.05, 6.8])
    assert [c.label for c in decisions(course, [], times)] == [
        "驶向草坪", "回访补割", "花坛修边", "驶向外圈"]
