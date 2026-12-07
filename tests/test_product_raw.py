import json
import sys
from pathlib import Path
import shutil
import subprocess
import wave

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_render_shards_advance_review_windows_before_the_body():
    from render_product_raw import _shards

    shards = _shards(12, (0, 1, 0), ((4, 7), (10, 12)))
    assert [(shard.device, shard.frames) for shard in shards] == [
        (0, (4, 10, 0, 1)), (1, (5, 11, 2, 3)), (0, (6, 7, 8, 9)),
    ]
    assert len({shard.name for shard in shards}) == 3


def test_render_shards_reject_invalid_review_window():
    from render_product_raw import _shards

    with pytest.raises(ValueError, match="review window"):
        _shards(60, (0, 1), ((20, 61),))


def test_render_ledgers_reject_two_workers_claiming_one_frame(tmp_path):
    from mower_pov.cache import compute_run_id
    from mower_pov.cases.evidence import write_json
    from render_product_raw import _source_frames

    for name, frames in (("shard-00-gpu-0", [0, 1]), ("shard-01-gpu-1", [1, 2])):
        folder = tmp_path / name
        folder.mkdir()
        identity = {"frames": frames, "gpu_index": int(name[-1]), "run_id": "bundle",
                    "fps": 30, "preset": "continuous", "device": "OPTIX",
                    "deep_focus": True, "format": "PNG", "linear": False}
        write_json(folder / "request.json", {"fingerprint": compute_run_id(identity), "identity": identity})

    plan = {"shards": ["shard-00-gpu-0", "shard-01-gpu-1"], "bundle_id": "bundle", "frame_count": 3}
    with pytest.raises(ValueError, match="duplicate source frame 1"):
        _source_frames(tmp_path, plan, 0, 3)


def test_encode_uses_absolute_hud_and_audio_with_one_picture_per_frame(tmp_path):
    from render_product_raw import _encode_window

    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("requires ffmpeg and ffprobe")
    dimensions = (400, 240)
    sources = {}
    for frame, color in ((4, "red"), (2, "blue"), (3, "blue")):
        source = tmp_path / f"{frame}.png"
        Image.new("RGB", dimensions, color).save(source)
        sources[frame] = source
    audio = tmp_path / "source.wav"
    with wave.open(str(audio), "wb") as snd:
        snd.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        snd.writeframes(b"\0\0\0\0" * (5 * 1600 - 23))
    hud = tmp_path / "hud.mkv"
    overlays = ((0, 0, 255, 255), (0, 0, 255, 255), (0, 255, 0, 255),
                (0, 255, 0, 0), (0, 255, 0, 0))
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                    "-s", "312x184", "-framerate", "30", "-i", "-", "-c:v", "ffv1",
                    "-pix_fmt", "bgra", str(hud)],
                   input=b"".join(bytes(rgba) * (312 * 184) for rgba in overlays), check=True)

    output = tmp_path / "film.mp4"
    report = _encode_window(output, sources, 2, 5, audio, hud=hud,
                            cues=((2, "第一圈修边"), (4, "第二圈修边")), dimensions=dimensions)
    assert report["picture"]["frames"] == 3
    assert report["picture"]["first_s"] == 0
    assert report["audio"]["first_sample"] == 3200
    assert report["audio"]["stop_sample"] == 8000
    assert report["audio"]["tail_padding_samples"] == 23
    assert report["audio"]["muxed_samples"] == 4800
    probe = json.loads(output.with_suffix(".ffprobe.json").read_text())
    assert all(stream["codec_type"] != "subtitle" for stream in probe["streams"])
    assert [chapter["tags"]["title"] for chapter in probe["chapters"]] == ["第一圈修边", "第二圈修边"]
    assert output.with_suffix(".srt").is_file()
    pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-an",
                                      "-vf", "crop=2:2:100:50", "-threads", "1", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-"])
    assert pixels[1] > 245 and pixels[0] < 15 and pixels[2] < 15
    assert pixels[14] > 245 and pixels[13] < 15
    assert pixels[24] > 245 and pixels[26] < 15


def test_encode_rejects_a_nonconsecutive_source_window(tmp_path):
    from render_product_raw import _encode_window

    sources = {0: tmp_path / "0.png", 2: tmp_path / "2.png"}
    with pytest.raises(ValueError, match="consecutive source frame"):
        _encode_window(tmp_path / "film.mp4", sources, 0, 3, tmp_path / "source.wav")


def test_hud_must_be_bound_to_the_rendered_episode(tmp_path):
    from mower_pov.cases.evidence import write_json
    from render_product_raw import _hud_artifact

    hud = tmp_path / "hud.mkv"
    write_json(hud.with_suffix(".json"), {"state_id": "different-state"})
    with pytest.raises(ValueError, match="HUD does not match"):
        _hud_artifact(hud, "rendered-state", 60)


def test_chapter_times_come_from_simulation_frame_numbers(tmp_path):
    from render_product_raw import _chapter_files

    subtitles, chapters = _chapter_files(tmp_path, 30, 240, ((30, "阶段一"), (151, "阶段二")))
    assert subtitles.read_text() == (
        "1\n00:00:00,000 --> 00:00:04,000\n阶段一\n\n"
        "2\n00:00:04,033 --> 00:00:07,000\n阶段二\n"
    )
    assert "TIMEBASE=1/30\nSTART=121\nEND=210\ntitle=阶段二" in chapters.read_text()


def test_render_ledgers_use_the_registered_hd_preset(tmp_path):
    from mower_pov.cache import compute_run_id
    from mower_pov.cases.evidence import write_json
    from render_product_raw import _source_frames

    for name, frames in (("shard-00-gpu-0", [0, 1]), ("shard-01-gpu-1", [1, 2])):
        folder = tmp_path / name
        folder.mkdir()
        identity = {"frames": frames, "gpu_index": int(name[-1]), "run_id": "bundle",
                    "fps": 30, "preset": "continuous-hd", "device": "OPTIX",
                    "deep_focus": True, "format": "PNG", "linear": False}
        write_json(folder / "request.json", {"fingerprint": compute_run_id(identity), "identity": identity})

    plan = {"shards": ["shard-00-gpu-0", "shard-01-gpu-1"], "bundle_id": "bundle",
            "frame_count": 3, "preset": "continuous-hd"}
    with pytest.raises(ValueError, match="duplicate source frame 1"):
        _source_frames(tmp_path, plan, 0, 3)


def test_hd_hud_maintains_the_same_proportions_as_the_standard_film(tmp_path):
    from render_product_raw import _encode_window

    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("requires ffmpeg and ffprobe")
    picture = tmp_path / "frame.png"
    Image.new("RGB", (1920, 1080), "blue").save(picture)
    audio = tmp_path / "source.wav"
    with wave.open(str(audio), "wb") as snd:
        snd.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        snd.writeframes(b"\0\0\0\0" * 1600)
    hud = tmp_path / "hud.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                    "-s", "312x184", "-framerate", "30", "-i", "-", "-c:v", "ffv1",
                    "-pix_fmt", "bgra", str(hud)],
                   input=bytes((0, 255, 0, 255)) * (312 * 184), check=True)

    output = tmp_path / "film.mp4"
    _encode_window(output, {0: picture}, 0, 1, audio, hud=hud, dimensions=(1920, 1080))
    pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-an",
                                      "-vf", "crop=2:2:1430:70", "-threads", "1", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-"])
    assert pixels[1] > 245 and pixels[2] < 15
