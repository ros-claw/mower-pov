"""Replay chart uses the same discrete clock as the released pictures."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_cut_grid_uses_first_visible_frame_without_rounding_into_future():
    from morning_review import cut_frames

    actual = cut_frames(np.array([[0., .1, .100001], [np.inf, .12, 2.]]),
                        np.array([[1, 1, 1], [1, 0, 1]], dtype=bool), 30, 60)
    assert actual.dtype == np.dtype("<u2")
    assert actual.tolist() == [[0, 3, 4], [65534, 65535, 65534]]
    with pytest.raises(ValueError):
        cut_frames(np.array([.1]), np.ones(1, bool), 30, 65535)


def test_review_rejects_a_stale_video(tmp_path):
    from morning_review import check_film

    video = tmp_path / "stale.mp4"
    video.write_bytes(b"film")
    film = dict(state_id="another", source_frames=21, fps=30,
                media={"sha256": "a"*64, "file":video.name})
    with pytest.raises(ValueError, match="state"):
        check_film(tmp_path, film, "sealed", 21)
    with pytest.raises(ValueError, match="checksum"):
        check_film(tmp_path, film, "another", 21)


def test_chapter_seek_is_clamped_and_uses_actual_mission_time():
    from morning_review import excerpts

    chapters = [{"frame":f, "title":t} for f,t in [
        (0,"待命"),(540,"小狗横穿，停车等待"),(1950,"检测到刺猬，停车等待"),
        (2090,"撤离并暂缓受阻区域"),(5400,"回访并补割"),(6100,"标注花坛修边"),
        (7300,"全程贴外缘收边"),(9900,"低速对接"),(10100,"庭院全景")]]
    ranges = excerpts(chapters, 10477, 128.)
    assert all(0 <= a < b <= 10477 for _, a,b in ranges)
    assert all(left[2] <= right[1] for left,right in zip(ranges,ranges[1:]))
    assert any(a <= 540 < b for _,a,b in ranges)
    assert any(a <= 1950 < 2090 < b for _,a,b in ranges)
    assert sum(b-a for _,a,b in ranges) == 60*30
