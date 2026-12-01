"""Check and package the eight-chapter local challenge delivery."""

import argparse
from pathlib import Path
import json
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from mower_pov.cases.evidence import hash_file, write_json


def _read(path):
    return json.loads(path.read_text())


def _require_pass(run, expected):
    summary = _read(run/"summary.json")
    if (len(summary["rows"]) != expected or summary["incomplete"]
            or not all(row["passed"] for row in summary["rows"])):
        raise ValueError(f"{run.name} does not have {expected} sealed passing cases")
    return run/"summary.json"


def _check(file, expected):
    if hash_file(file) != expected:
        raise ValueError(f"artifact digest differs from its manifest: {file}")
    return file


def _chapter_keyframes(chapter, frames, output):
    catalog = []
    for sequence, frame in enumerate((0, frames//2, frames-1), 1):
        png = output/f"{chapter.stem}-{sequence}.png"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(chapter),
                        "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-threads", "1", str(png)],
                       check=True)
        catalog.append({"file": png.name, "chapter_local_frame":frame, "sha256":hash_file(png)})
    return catalog


def make_candidate(production, zip_path, notes, visual_source, simulation_source, *, require_human=False):
    production = production.resolve()
    delivery = production/"delivery"
    film = delivery/"film"
    full = delivery/"full"
    edit = delivery/"edit-manifest.json"
    edl = _read(edit)
    reference = _read(film/"film-manifest.json")
    editions = _read(film/"viewing-editions.json")
    replay = _read(full/"full-episode-manifest.json")
    primary = delivery/"review.json"
    review = _read(primary)
    if require_human and (review["human_continuous_view"] != "PASS" or review["human_audition"] != "PASS"):
        raise ValueError("human video and audio review is required before marking the candidate accepted")
    if (reference["edit_sha256"] != hash_file(edit) or editions["edit_sha256"] != hash_file(edit)
            or (reference["width"],reference["height"],reference["fps"],reference["frame_count"]) != (1920,1080,30,3840)
            or len(editions["chapters"]) != 8 or len(editions["editions"]) != 2
            or review["program_playback"] != "PASS"):
        raise ValueError("main timeline and mandatory chapter editions are incomplete")
    h08 = edl["episodes"][replay["case_id"]]
    if replay["state_id"] != h08["state_id"] or replay["frame_count"] != h08["frame_count"]:
        raise ValueError("complete H08 does not share the master edit's state")
    archive = {
        "edit-manifest.json":edit,
        "review.json":primary,
        "release-notes.zh-CN.md":notes.resolve(),
        "THIRD_PARTY_NOTICES.md":Path("THIRD_PARTY_NOTICES.md").resolve(),
        "LICENSE":Path("LICENSE").resolve(),
        "verification/film-playback.log":delivery/"film-playback.log",
        "verification/h08-playback.log":delivery/"h08-playback.log",
    }

    def add(label, path, expected=None):
        archive[label] = path if expected is None else _check(path, expected)

    add("media/corner-case-challenge-v1.mp4", film/"corner-case-challenge-v1.mp4", reference["film_sha256"])
    for name in ("film-manifest.json","viewing-editions.json","challenge.en.srt","challenge.zh-CN.srt",
                 "verification.png","decode.sha256"):
        add("media/"+name, film/name)
    for item in editions["editions"].values():
        add("media/"+item["file"], film/item["file"], item["sha256"])
    parts = film/"keyframes"
    parts.mkdir(exist_ok=True)
    keyframes = {}
    for identifier, item in sorted(editions["chapters"].items()):
        path = film/"chapters"/item["file"]
        add("chapters/"+item["file"], path, item["sha256"])
        keyframes[identifier] = _chapter_keyframes(path, item["frames"], parts)
        for frame in keyframes[identifier]:
            add("keyframes/"+frame["file"], parts/frame["file"], frame["sha256"])
    write_json(parts/"manifest.json", keyframes)
    add("keyframes/manifest.json",parts/"manifest.json")
    add("full/full-episode-manifest.json", full/"full-episode-manifest.json")
    name = f"{replay['case_id']}-full-episode.mp4"
    add("full/"+name, full/name, replay["video_sha256"])
    for alias, count in (("legacy-regression",30),("refined-hero-regression",40),("refined-joint",5),
                         ("refined-sequential",5)):
        run = production/alias
        add(f"metrics/{alias}/summary.json", _require_pass(run,count))
        for episode in (run/"episodes").iterdir():
            add(f"metrics/{alias}/{episode.name}/verdict.json", episode/"verdict.json")
    add("metrics/refined-comparison.json",production/"refined-comparison.json")
    add("metrics/refined-full-regression.log",production/"refined-full-regression.log")
    for name, expected in (("trial", edl["request_sha256"]),
                           ("refined-joint", edl["combined_request_sha256"])):
        add(f"replay/{name}/request.json", production/name/"request.json", expected)
    for key in edl["episodes"]:
        run = production / ("refined-joint" if key.startswith("H08-") else "trial")
        episode = run/"episodes"/key
        _check(episode/"manifest.json", edl["episodes"][key]["manifest_sha256"])
        for item in episode.iterdir():
            if item.is_file():
                add(f"replay/{run.name}/episodes/{key}/{item.name}",item)
        figure = delivery/"measurement"/key
        phase = _read(figure/"phases.json")
        if phase["state_id"] != edl["episodes"][key]["state_id"]:
            raise ValueError(f"unexpected measurement state for {key}")
        add(f"geometry/{key}/geometry.png", figure/"geometry.png", phase["geometry_sha256"])
        for note in ("phases.json", "convergence.json"):
            add(f"geometry/{key}/{note}", figure/note)
    for window in reference["onboard_windows"]:
        index = f"{window['clip']:02d}"
        evidence = delivery/"windows"/index
        report = _read(_check(evidence/"window.json", window["window_sha256"]))
        add(f"windows/{index}/window.json", evidence/"window.json")
        for field in ("frame_ledger", "render_request"):
            row = report[field]
            add(f"windows/{index}/{row['file']}", evidence/row["file"], row["sha256"])
    h08_fig = delivery/"measurement"/replay["case_id"]
    add("metrics/H08-geometry.png", h08_fig/"geometry.png", reference["verification_source_figure_sha256"])
    add("metrics/H08-phases.json", h08_fig/"phases.json", reference["verification_source_phase_sha256"])
    add("metrics/H08-grid-convergence.json", h08_fig/"convergence.json")
    add("metrics/shutter-pilot.json", production/"shutter-pilot.json")
    add("metrics/dynamic-audio-phases.json", production/"dynamic-audio-phases.json")
    add("keyframes/storyboard.jpg", delivery/"storyboard.jpg")
    add("keyframes/storyboard-source.json", delivery/"storyboard-source.json")

    index = delivery/"release-manifest.json"
    files = {name:{"sha256": hash_file(path), "bytes":path.stat().st_size} for name,path in sorted(archive.items())}
    write_json(index, {"version":1, "status":"local-review-pending" if
                       any(review[key]!="PASS" for key in ("human_continuous_view","human_audition")) else "accepted",
                       "video_source_commit":visual_source, "simulation_source_commit":simulation_source,
                       "fps":30, "frames":3840, "coverage_state_id":replay["state_id"],
                       "review":review, "files":files})
    add("release-manifest.json",index)
    files["release-manifest.json"] = {"sha256":hash_file(index),"bytes":index.stat().st_size}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".challenge-package-", suffix=".zip", dir=zip_path.parent,
                            delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
            for name,path in sorted(archive.items()):
                bundle.write(path, name, compress_type=ZIP_STORED if path.suffix in {".mp4",".npz",".png"} else ZIP_DEFLATED)
            bundle.writestr("SHA256SUMS","".join(f"{value['sha256']}  {name}\n" for name,value in sorted(files.items())))
        with ZipFile(temporary) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("the assembled ZIP did not pass its integrity check")
        temporary.replace(zip_path)
    finally:
        temporary.unlink(missing_ok=True)
    (delivery/"delivery-paths.zh-CN.txt").write_text("\n".join(
        ["T05–T13 八章挑战片 · 本地交付绝对路径", str(zip_path.resolve()), "", *
         [f"{name}  {path.resolve()}" for name,path in sorted(archive.items())]])+"\n", encoding="utf-8")
    return zip_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--notes", required=True, type=Path)
    parser.add_argument("--visual-source", required=True)
    parser.add_argument("--simulation-source", required=True)
    parser.add_argument("--require-human-review", action="store_true")
    args = parser.parse_args()
    print(make_candidate(args.production, args.zip, args.notes, args.visual_source, args.simulation_source,
                         require_human=args.require_human_review))


if __name__ == "__main__":
    main()
