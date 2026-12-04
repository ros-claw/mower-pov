"""Verify the original-time U05 master and package its compact reproduction evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from mower_pov.cache import _code_identity
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.schema import read_json
from package_continuous import _match

CASE = "U05-efficient-mission"
REPORT = Path("docs/challenge-v1/efficient-product-mission.zh-CN.md")
BUNDLE = "U05-弓字高效割草-复现包.zip"


def _verified_media(root, trace):
    recording = read_json(root/"film-manifest.json")
    media = recording["media"]
    frames = trace.config.frame_count
    if (recording["state_id"] != trace.state_id or recording["source_frames"] != frames
            or recording["playback_speed"] != 1.0 or media["source_frames"] != [0, frames]
            or media["picture"]["frames"] != frames or media["audio"]["muxed_samples"] != frames*1600
            or recording["hud"]["frame_count"] != frames or abs(media["duration_s"]-frames/30.) > 1e-9):
        raise ValueError("master does not cover the same sealed mission at 1×")
    video = _match(root/"film"/media["file"], media["sha256"])
    for key in ("decode", "ffprobe", "subtitles"):
        item = media[key]
        _match(root/item["file"], item["sha256"])
    hashes = video.with_suffix(".decode.sha256").read_text().splitlines()
    if len(hashes) != 2 or not hashes[0].startswith("0,v,SHA256=") or not hashes[1].startswith("1,a,SHA256="):
        raise ValueError("master failed full picture and audio decoding")
    source = _code_identity()
    for name, checksum in recording["ledgers"].items():
        path = _match(root/name, checksum)
        if path.name == "request.json":
            identity = read_json(path)["identity"]
            if identity["run_id"] != recording["render_bundle_id"] or identity["source_sha256"] != source:
                raise ValueError(f"wrong source or replay identity in {path}")
    with (root/"frame-sources.jsonl").open(encoding="utf-8") as mapping:
        last = -1
        for i, line in enumerate(mapping):
            row = json.loads(line)
            if row["source_frame"] != i or row["output_frame"] != i:
                raise ValueError("master skips or repeats a source picture")
            last = i
        if last != frames-1:
            raise ValueError("master frame mapping is incomplete")
    return video, media


def _compact_archive(root, files, manifest):
    descriptor = root/"delivery-manifest.json"
    write_json(descriptor, manifest)
    with NamedTemporaryFile(prefix=".u05-evidence-", suffix=".zip", dir=root, delete=False) as scratch:
        staged = Path(scratch.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            for name, path in sorted((files | {descriptor.name:descriptor}).items()):
                archive.write(path, name)
        with ZipFile(staged) as archive:
            for name, digest in manifest["files"].items():
                with archive.open(name) as member:
                    if hashlib.file_digest(member, "sha256").hexdigest() != digest:
                        raise ValueError(f"archived evidence digest mismatch: {name}")
        outcome = root/BUNDLE
        staged.replace(outcome)
    finally:
        staged.unlink(missing_ok=True)
    return outcome


def package(root, baseline):
    root = root.resolve()
    verification = root/"verification"
    source_id = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
            or (verification/"regression.commit").read_text().strip() != source_id
            or (verification/"regression.exit").read_text().strip() != "0"):
        raise ValueError("a clean tested source commit is required")

    _, trace, verdict = load_episode(root/"numeric", CASE)
    _, old, prior_verdict = load_episode(baseline, "U04-product-mission")
    metrics, prior = verdict["metrics"], prior_verdict["metrics"]
    if not verdict["passed"] or metrics["target_id"] != prior["target_id"]:
        raise ValueError("final mission does not pass on the locked comparison target")
    audit_path = verification/"efficiency-comparison.json"
    audit = read_json(audit_path)
    if audit["candidate"]["state_id"] != trace.state_id or audit["baseline"]["state_id"] != old.state_id:
        raise ValueError("efficiency report uses a different pair of sealed episodes")
    course = read_json(root/"numeric"/"episodes"/CASE/"continuous-course.json")
    if (not course["prefix_identical"] or not course["docking"]["contact"]
            or metrics["target_cut_area_m2"] <= prior["target_cut_area_m2"]
            or metrics["repeat_area_m2"] >= prior["repeat_area_m2"]):
        raise ValueError("selected mission must maintain causality, raise coverage and reduce repeat area")

    video, media = _verified_media(root, trace)
    report = root/"U05-实施与验收.zh-CN.md"
    report.write_bytes(REPORT.read_bytes())
    snapshot = root/"mower-pov-u05-source.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=mower-pov/", "--output", str(snapshot), source_id],
                   check=True)
    paths = [report, snapshot, root/"numeric/request.json", root/"numeric/summary.json",
             root/"film-manifest.json", root/"frame-sources.jsonl"]
    paths.extend(video.with_suffix(suffix) for suffix in (".srt", ".ffprobe.json", ".decode.sha256"))
    for folder in (root/"numeric/episodes", verification, root/"render-ledgers"):
        paths.extend(path for path in folder.rglob("*") if path.is_file() and not path.name.startswith("."))
    files = {path.relative_to(root).as_posix():path for path in paths}
    manifest = {
        "source_commit":source_id, "episode_state_id":trace.state_id, "baseline_state_id":old.state_id,
        "target_id":metrics["target_id"],
        "standalone_movie":{"file":str(video.relative_to(root)),"sha256":media["sha256"],
                            "bytes":video.stat().st_size,"duration_s":media["duration_s"]},
        "files":{name:hash_file(path) for name,path in sorted(files.items())},
    }
    result = _compact_archive(root, files, manifest)
    (root/"U05-SHA256SUMS.txt").write_text(
        f"{media['sha256']}  {video.relative_to(root)}\n{hash_file(result)}  {result.name}\n",encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    print(package(args.root, args.baseline))


if __name__ == "__main__":
    main()
