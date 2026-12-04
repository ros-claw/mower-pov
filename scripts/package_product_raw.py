"""Collect the original-speed U04 film, measured scene and reproducible source."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image, ImageDraw, ImageFont

from mower_pov.cache import _code_identity
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.schema import read_json
from package_continuous import _match
from render_product import CASE_ID

NOTES = Path("docs/challenge-v1/product-mission-realtime.zh-CN.md")
ARCHIVE = "U04-原速双圈修边-完整交付.zip"


def comparison_sheet(root, state_id):
    folder = root/"comparison"
    provenance = read_json(folder/"tripod-views.json")
    if provenance["state_id"] != state_id:
        raise ValueError("the tripod stills belong to another U04 episode")
    recorded = {row["status"]:row for row in provenance["frames"] if row["case"] == "outer"}
    captions = (("before", "两圈开始前"), ("after-inner", "第一圈靠内修边后"), ("after", "第二圈靠外修边后"))
    card = Image.new("RGB", (1792, 390), "#17231d")
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 24)
    draw = ImageDraw.Draw(card)
    for i, (key, caption) in enumerate(captions):
        row = recorded[key]
        x = 9 + i*594
        path = _match(folder/row["file"], row["sha256"])
        with Image.open(path) as picture:
            card.paste(picture.convert("RGB").resize((586, 330), Image.Resampling.LANCZOS), (x, 9))
        draw.text((x, 349), caption, font=font, fill="#f2f6ef")
    card.save(folder/"U04-双圈修边同机位.jpg", quality=94)


def _included(root):
    paths = [
        root/"U04-原速双圈修边-实施与验收.zh-CN.md",
        root/"film-manifest.json", root/"frame-sources.jsonl", root/"timeline.wav", root/"timeline.json",
        root/"mower-pov-u04-realtime-source.zip", root/"numeric"/"request.json", root/"numeric"/"summary.json",
    ]
    for directory in ("assets", "comparison", "film", "measurement", "numeric/episodes",
                      "preview", "render-ledgers", "state", "verification"):
        paths.extend(path for path in (root/directory).rglob("*") if path.is_file() and
                     not any(part.startswith(".") for part in path.relative_to(root).parts))
    return {path.relative_to(root).as_posix():path for path in paths}


def _zip(root, items, identity):
    descriptor = root/"delivery-manifest.json"
    write_json(descriptor, identity)
    entries = items | {descriptor.name:descriptor}
    with NamedTemporaryFile(prefix=".u04-realtime-", suffix=".zip", dir=root, delete=False) as scratch:
        staged = Path(scratch.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
            for name, path in sorted(entries.items()):
                mode = ZIP_STORED if path.suffix in {".mp4", ".blend", ".npz", ".jpg", ".png", ".zip"} else ZIP_DEFLATED
                bundle.write(path, name, compress_type=mode)
        with ZipFile(staged) as bundle:
            for name, digest in identity["files"].items():
                with bundle.open(name) as data:
                    if hashlib.file_digest(data, "sha256").hexdigest() != digest:
                        raise ValueError(f"archive member failed verification: {name}")
        archive = root/ARCHIVE
        staged.replace(archive)
    finally:
        staged.unlink(missing_ok=True)
    (root/"U04-delivery.sha256").write_text(f"{hash_file(archive)}  {archive.name}\n", encoding="utf-8")
    return archive


def package(root):
    root = root.resolve()
    verification = root/"verification"
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("a clean source tree is required")
    if ((verification/"regression.exit").read_text().strip() != "0" or
            (verification/"regression.commit").read_text().strip() != source):
        raise ValueError("regression did not pass on the archived source commit")
    episode = root/"numeric/episodes"/CASE_ID
    _, trace, verdict = load_episode(root/"numeric", CASE_ID)
    measured = read_json(root/"measurement/U04-measurement.json")
    film = read_json(root/"film-manifest.json")
    if not verdict["passed"] or {measured["state_id"], film["state_id"], trace.state_id} != {trace.state_id}:
        raise ValueError("mixed or failed U04 state")
    if any(not measured["phases"][phase]["closed"] for phase in ("inner_perimeter", "outer_perimeter")):
        raise ValueError("both perimeter loops must close")
    media = film["media"]
    frames = trace.config.frame_count
    if (film["fps"] != 30 or film["playback_speed"] != 1.0 or film["source_frames"] != frames
            or media["source_frames"] != [0, frames] or media["picture"]["frames"] != frames
            or media["audio"]["muxed_samples"] != 1600*frames
            or abs(media["duration_s"]-frames/30.) > 1e-8 or film["hud"]["frame_count"] != frames):
        raise ValueError("the selected film must present the full original time with its HUD")
    movie = _match(root/"film"/media["file"], media["sha256"])
    report = (movie.with_suffix(".decode.sha256")).read_text().splitlines()
    if len(report) != 2 or not any(line.startswith("1,a,SHA256=") for line in report):
        raise ValueError("missing full audio and video decode evidence")
    _match(episode/"manifest.json", measured["episode_manifest_sha256"])
    _match(root/"measurement/U04-coverage-stages.png", measured["geometry_sha256"])
    source_sha = _code_identity()
    for name, digest in film["ledgers"].items():
        path = _match(root/name, digest)
        if path.name == "request.json":
            identity = read_json(path)["identity"]
            if identity["source_sha256"] != source_sha or identity["run_id"] != film["render_bundle_id"]:
                raise ValueError(f"picture request is stale or belongs to another mission: {path}")
    with (root/"frame-sources.jsonl").open(encoding="utf-8") as mapping:
        last = -1
        for index, line in enumerate(mapping):
            row = json.loads(line)
            if row["source_frame"] != index or row["output_frame"] != index:
                raise ValueError("the exported film skipped or repeated a source frame")
            last = index
        if last != frames-1:
            raise ValueError("the source mapping does not cover the complete film")
    comparison_sheet(root, trace.state_id)

    notes = root/"U04-原速双圈修边-实施与验收.zh-CN.md"
    notes.write_bytes(NOTES.read_bytes())
    snapshot = root/"mower-pov-u04-realtime-source.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=mower-pov/", "--output", str(snapshot), source],
                   check=True)
    files = _included(root)
    identity = {"source_commit":source, "state_id":trace.state_id,
                "target_id":verdict["metrics"]["target_id"], "fps":30, "frames":frames,
                "files":{name:hash_file(path) for name,path in sorted(files.items())}}
    return _zip(root, files, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(package(parser.parse_args().root))


if __name__ == "__main__":
    main()
