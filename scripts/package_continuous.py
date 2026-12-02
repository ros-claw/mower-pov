"""Verify continuous playback, then package the movie and its measured episode."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.schema import read_json
from review_challenge import _play


_ID = "U01-continuous-lawn"


def _match(path, expected):
    if hash_file(path) != expected:
        raise ValueError(f"checksum mismatch for {path}")
    return path


def _picture_timing(video, frame_count):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "6", "-select_streams", "v:0", "-show_frames", "-show_streams",
        "-show_entries", "stream=time_base:frame=best_effort_timestamp", "-of", "json", str(video),
    ]))
    tick = Fraction(probe["streams"][0]["time_base"])
    timestamps = [int(frame["best_effort_timestamp"]) for frame in probe["frames"]]
    if len(timestamps) != frame_count or any(
            pts*tick != Fraction(index, 30) for index,pts in enumerate(timestamps)):
        raise ValueError(f"non-consecutive presentation timestamps in {video}")
    return {"frames":frame_count, "first_s":0, "last_s":float(timestamps[-1]*tick), "fps":30}


def _frame_ledgers(root, scratch, film, proof=None):
    source_frames = film["source_frames"]
    shards = film["shards"]
    cursor = source_frames[0]
    archive = {}
    if proof is not None and (proof["shards"] != shards[:len(proof["shards"])]
                             or proof["shards"][-1]["stop"] != proof["source_frames"][1]):
        raise ValueError("edge proof does not use the opening frame ledgers of the film")
    for shard in shards:
        first, stop = shard["first"], shard["stop"]
        if first != cursor or first >= stop:
            raise ValueError("non-consecutive source shards")
        folder = f"frames-{first:06d}-{stop:06d}"
        source = scratch/folder
        request = _match(source/"request.json", shard["request_sha256"])
        ledger = _match(source/"frames.jsonl", shard["ledger_sha256"])
        identity = read_json(request)["identity"]
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        expected = list(range(first,stop))
        if (identity["run_id"] != film["render_bundle_id"] or identity["frames"] != expected
                or [row["frame"] for row in rows if "frame" in row] != expected):
            raise ValueError(f"wrong render identity or frame numbering in {folder}")
        for path in (request,ledger):
            name = f"frame-ledgers/{folder}/{path.name}"
            target = root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            archive[name] = Path(shutil.copyfile(path,target))
        cursor = stop
    if cursor != source_frames[1]:
        raise ValueError("frame ledgers do not reach the end of the episode")
    return archive


def package(root, scratch, notes, test_log, source_commit):
    root = root.resolve()
    run = root/"numeric"
    _, episode, verdict = load_episode(run, _ID)
    source = run/"episodes"/_ID
    measurement = read_json(root/"measurement/measurement.json")
    if (not verdict["passed"] or measurement["episode_state_id"] != episode.state_id
            or measurement["uncut_target_grass_roots"] != 0
            or measurement["target_grass_roots"] <= 0
            or any(row["residual_area_m2"] for row in measurement["stability"])):
        raise ValueError("coverage evidence does not close the registered lawn task")
    _match(source/"manifest.json", measurement["episode_manifest_sha256"])
    _match(root/"measurement/lawn-coverage.png", measurement["geometry_sha256"])
    recordings = {key:read_json(root/key/"media-manifest.json") for key in ("film","edge-proof")}
    film, proof = recordings["film"], recordings["edge-proof"]
    frames = episode.config.frame_count
    if (film["source_frames"] != [0,frames] or not film["complete_uninterrupted_episode"]
            or proof["source_frames"][0] != 0 or not 0 < proof["source_frames"][1] < frames
            or proof["render_bundle_id"] != film["render_bundle_id"] or
            any(row["episode_state_id"] != episode.state_id or row["media"]["fps"] != "30/1"
                or row["media"]["read_frames"] != row["source_frames"][1] - row["source_frames"][0]
                for row in recordings.values())):
        raise ValueError("media does not use one contiguous episode timeline")
    review_jobs = []
    presentation = {}
    archive = {
        "implementation.zh-CN.md":notes.resolve(),
        "verification/regression.log":test_log.resolve(),
        "measurement/lawn-coverage.png":root/"measurement/lawn-coverage.png",
        "measurement/measurement.json":root/"measurement/measurement.json",
        "numeric/request.json":run/"request.json",
        "numeric/summary.json":run/"summary.json",
        "timeline.wav":root/"timeline.wav",
        "THIRD_PARTY_NOTICES.md":Path("THIRD_PARTY_NOTICES.md").resolve(),
        "LICENSE":Path("LICENSE").resolve(),
    }
    for path in source.iterdir():
        if path.is_file():
            archive[f"numeric/episodes/{_ID}/{path.name}"] = path
    archive.update(_frame_ledgers(root,scratch,film,proof))
    for key, row in recordings.items():
        folder = root/key
        video = _match(folder/row["file"],row["sha256"])
        presentation[key] = _picture_timing(video,row["media"]["read_frames"])
        log = folder/"playback.log"
        review_jobs.append((video,row["sha256"],row["media"]["read_frames"]/30,log))
        for file in (video,log,folder/"media-manifest.json",folder/"decode.sha256",folder/"ffprobe.json"):
            archive[f"{key}/{file.name}"] = file
    for filename in ("edge-proof.jpg","edge-proof-sources.json"):
        path = root/"measurement"/filename
        if path.is_file():
            archive[f"measurement/{filename}"] = path
    with ThreadPoolExecutor(max_workers=len(review_jobs)) as pool:
        playback = list(pool.map(lambda values: _play(*values),review_jobs))
    review = root/"review.json"
    write_json(review, {"program_playback":"PASS","windows":playback,
                        "consecutive_presentation_timestamps":presentation,
                        "human_continuous_view":"pending","human_audition":"pending"})
    archive["verification/review.json"] = review
    source_snapshot = root/"mower-pov-source.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=mower-pov/",
                    "--output", str(source_snapshot), source_commit], check=True)
    archive[source_snapshot.name] = source_snapshot
    manifest = root/"delivery-manifest.json"
    digests = {name:hash_file(path) for name,path in sorted(archive.items())}
    write_json(manifest, {"source_commit":source_commit,"episode_state_id":episode.state_id,
                          "full_frames":frames,"fps":30,"coverage":measurement["stability"],
                          "status":"local-review-pending","files":digests})
    archive["delivery-manifest.json"] = manifest
    digests["delivery-manifest.json"] = hash_file(manifest)

    package_path = root/"U01-continuous-lawn.zip"
    with NamedTemporaryFile(prefix=".lawn-delivery-",suffix=".zip",dir=root,delete=False) as scratch:
        temporary = Path(scratch.name)
    try:
        with ZipFile(temporary,"w",compression=ZIP_DEFLATED,compresslevel=4) as bundle:
            for name,path in sorted(archive.items()):
                compress = ZIP_STORED if path.suffix in {".mp4",".npz",".png",".jpg",".zip"} else ZIP_DEFLATED
                bundle.write(path,name,compress_type=compress)
            bundle.writestr("SHA256SUMS","".join(f"{value}  {key}\n" for key,value in sorted(digests.items())))
        with ZipFile(temporary) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("ZIP validation failed")
        temporary.replace(package_path)
    finally:
        temporary.unlink(missing_ok=True)
    index = ["单块草坪连续割草 · 完整本地文件路径", f"压缩包  {package_path}",
             f"源码目录  {Path.cwd()}", ""]
    index.extend(f"{name}  {path.resolve()}" for name,path in sorted(archive.items()))
    (root/"delivery-paths.zh-CN.txt").write_text("\n".join(index)+"\n")
    return package_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--notes",type=Path,required=True)
    parser.add_argument("--test-log",type=Path,required=True)
    parser.add_argument("--source-commit",required=True)
    args = parser.parse_args()
    print(package(args.root,args.scratch,args.notes,args.test_log,args.source_commit))


if __name__ == "__main__":
    main()
