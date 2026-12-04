"""Verify and archive the local Challenge-v3 product mission delivery."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image, ImageDraw, ImageFont

from mower_pov.cache import _code_identity, load_bundle
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.schema import read_json
from package_continuous import _match, _picture_timing
from render_product import CASE_ID, FPS, Section
from review_challenge import _play

NOTES = Path("docs/challenge-v1/product-mission.zh-CN.md")


def _check_ledgers(root, film, scratch, files):
    by_edition = {"cinematic": {}, "onboard": {}}
    source_digest = _code_identity()
    for name, expected in film["ledgers"].items():
        _match(root/name, expected)
    for ledger_file in sorted(root.glob("render-ledgers/*/frames.jsonl")):
        folder = ledger_file.parent
        request = read_json(folder/"request.json")["identity"]
        if request["source_sha256"] != source_digest or request["fps"] != FPS:
            raise ValueError(f"stale picture fingerprint in {folder}")
        bundle = load_bundle(root/"state"/request["run_id"])
        if bundle.manifest["identity"]["state_id"] != film["state_id"]:
            raise ValueError(f"rendered another mission state in {folder}")
        camera = bundle.manifest["identity"]["hero_product"]["camera_edition"]
        cards = [json.loads(line) for line in ledger_file.read_text().splitlines()]
        rows = [card for card in cards if "frame" in card]
        if [row["frame"] for row in rows] != request["frames"]:
            raise ValueError(f"frame ledger does not match request in {folder}")
        for row in rows:
            frame = row["frame"]
            filename = f"frame-{frame:06d}.png"
            digest = row["files"][filename]
            if frame in by_edition[camera]:
                raise ValueError(f"duplicate frame {frame} in {camera}")
            by_edition[camera][frame] = (scratch/folder.name/filename, digest)
    selected = {}
    for name, edition in film["variants"].items():
        sections = tuple(Section(**section) for section in edition["sections"])
        if sections[0].source_first != 0 or any(
                former.source_stop != latter.source_first for former,latter in zip(sections,sections[1:])):
            raise ValueError(f"broken source timeline in {name}")
        frames = tuple(frame for section in sections for frame in section.images())
        ledger = by_edition["cinematic"] | by_edition[name]
        if len(frames) != edition["frames"] or not all(frame in ledger for frame in frames):
            raise ValueError(f"unverified edition frames in {name}")
        selected[name] = sections
    if (selected["cinematic"][:-1] != selected["onboard"] or
            selected["cinematic"][-1].source_stop != film["source_frames"]):
        raise ValueError("the camera editions do not share the same task timeline")
    keys = root/"keyframes"
    keys.mkdir(exist_ok=True)
    for row in read_json(root/"U04-keyframes.json"):
        path, digest = by_edition["cinematic"][row["frame"]]
        if row["sha256"] != digest:
            raise ValueError(f"keyframe {path} does not match the ledger")
        png = keys/path.name
        png.write_bytes(_match(path, digest).read_bytes())
        files.append(png)


def _comparison_sheet(root, state_id):
    comparison = root/"comparison"
    provenance = read_json(comparison/"tripod-views.json")
    if provenance["state_id"] != state_id:
        raise ValueError("the fixed-tripod comparison belongs to another mission state")
    canvas = Image.new("RGB", (1632, 1000), "#17231d")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 25)
    titles = {"outer":"外圈修边", "deferred":"延期缺口补割"}
    names = {"before":"前", "after":"后"}
    for i, row in enumerate(provenance["frames"]):
        xy = (11 + i%2*811, 7 + i//2*494)
        with Image.open(_match(comparison/row["file"], row["sha256"])) as image:
            canvas.paste(image.convert("RGB").resize((800, 450), Image.Resampling.LANCZOS), xy)
        caption = f"{titles[row['case']]}{names[row['status']]} · 同一机位"
        draw.text((xy[0], xy[1]+450), caption, font=font, fill="#f3f8ed")
    canvas.save(comparison/"U04-草坪前后对照.jpg", quality=94)


def _check_media(video, edition, root):
    expected = edition["sha256"]
    _match(video, expected)
    timing = _picture_timing(video, edition["frames"])
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video)]))
    sound = next(row for row in streams["streams"] if row["codec_type"] == "audio")
    picture = next(row for row in streams["streams"] if row["codec_type"] == "video")
    if (sound["sample_rate"] != "48000" or sound["channels"] != 2 or
            (picture["width"], picture["height"]) != (1280, 720) or picture["color_space"] != "bt709" or
            abs(float(sound["duration"])-edition["duration_s"]) > 1024/48000+1e-6):
        raise ValueError(f"unexpected audio/visual properties {video}")
    level = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(video),
                            "-vn", "-af", "volumedetect", "-f", "null", "-"],
                           capture_output=True, check=True, text=True).stderr
    volume = next(float(line.split()[-2]) for line in level.splitlines() if " max_volume: " in line)
    if volume >= -.1:
        raise ValueError(f"decoded audio may clip in {video}")
    return {"streams":streams, "timing":timing, "audio_max_dbfs":volume,
            "playback":_play(video, expected, edition["duration_s"], root/f"{video.stem}.playback.log")}


def _archive(root, files, manifest):
    zip_path = root/"U04-Challenge-v3-交付包.zip"
    with NamedTemporaryFile(prefix=".u04-", suffix=".zip", dir=root, delete=False) as staged:
        temp = Path(staged.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            for name, path in sorted(files.items()):
                mode = ZIP_STORED if path.suffix in {".mp4", ".blend", ".npz", ".png", ".jpg", ".zip"} else ZIP_DEFLATED
                archive.write(path, name, compress_type=mode)
        with ZipFile(temp) as archive:
            for name, checksum in manifest["files"].items():
                with archive.open(name) as member:
                    if hashlib.file_digest(member, "sha256").hexdigest() != checksum:
                        raise ValueError(f"archive member corrupt: {name}")
        temp.replace(zip_path)
    finally:
        temp.unlink(missing_ok=True)
    (root/"U04-delivery.sha256").write_text(f"{hash_file(zip_path)}  {zip_path.name}\n", encoding="utf-8")
    return zip_path


def package(root, scratch):
    root, scratch = root.resolve(), scratch.resolve()
    verification = root/"verification"
    if (verification/"regression.exit").read_text().strip() != "0":
        raise ValueError("the full regression has not passed")
    _, trace, verdict = load_episode(root/"numeric", CASE_ID)
    film = read_json(root/"film-manifest.json")
    measured = read_json(root/"measurement/U04-measurement.json")
    if not verdict["passed"] or measured["state_id"] != trace.state_id or film["state_id"] != trace.state_id:
        raise ValueError("mixed U04 state identities")
    if not 150. <= film["variants"]["cinematic"]["duration_s"] <= 190.:
        raise ValueError("cinematic edition outside the requested time budget")
    _match(root/"measurement/U04-coverage-stages.png", measured["geometry_sha256"])
    _comparison_sheet(root, trace.state_id)
    sources = []
    _check_ledgers(root, film, scratch, sources)
    jobs = tuple(film["variants"].items())
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        checks = list(pool.map(lambda row: _check_media(root/"film"/row[1]["file"], row[1], verification), jobs))
    write_json(verification/"media-review.json", {
        "program_playback": "PASS",
        "editions": {name:check for (name, _),check in zip(jobs,checks,strict=True)},
        "visual_inspection": "keyframes_and_contiguous_samples",
        "human_continuous_view": "pending",
        "human_audition": "pending",
    })
    notes = root/"U04-实施、分镜与验收.zh-CN.md"
    notes.write_bytes(NOTES.read_bytes())
    source_id = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("source snapshot must come from the tested clean commit")
    snapshot = root/"mower-pov-u04-source.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=mower-pov/", "--output", str(snapshot),
                    source_id], check=True)
    sources.extend((notes,snapshot,root/"film-manifest.json",root/"U04-contact-sheet.jpg",
                    root/"U04-keyframes.json",root/"numeric/request.json",root/"numeric/summary.json",
                    root/"timeline.wav"))
    for directory in ("assets", "comparison", "film", "measurement", "numeric/episodes", "preview",
                      "render-ledgers", "state", "verification"):
        sources.extend(path for path in (root/directory).rglob("*") if path.is_file())
    files = {path.relative_to(root).as_posix():path for path in sources}
    manifest = {
        "source_commit":source_id,
        "source_tree_sha256":_code_identity(),
        "episode_state_id":trace.state_id,
        "target_id":verdict["metrics"]["target_id"],
        "files":{name:hash_file(path) for name,path in sorted(files.items())},
    }
    statement = root/"delivery-manifest.json"
    write_json(statement,manifest)
    files[statement.name] = statement
    return _archive(root, files, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    print(package(args.root, args.scratch))


if __name__ == "__main__":
    main()
