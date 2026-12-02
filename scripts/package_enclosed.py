"""Verify the U02 master and package the film, source, and enclosure evidence."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from mower_pov.cache import _code_identity
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.schema import read_json
from package_continuous import _frame_ledgers, _match, _picture_timing
from proof_enclosed import perimeter_pair
from render_enclosed import CASE_ID
from review_challenge import _play


def package(root, scratch, test_log, source_commit, case_id=CASE_ID, notes=None):
    root = root.resolve()
    film = root/"film"
    numeric = root/"numeric"
    measurement = root/"measurement"
    report = read_json(measurement/"measurement.json")
    record = read_json(film/"media-manifest.json")
    _, episode, verdict = load_episode(numeric, case_id)
    stage = report["continuous_course"]
    frames = episode.config.frame_count
    if not (verdict["passed"] and (record["episode_state_id"] == report["state_id"] == episode.state_id)
            and record["source_frames"] == [0,frames] and record["complete_uninterrupted_episode"]
            and stage["travelling_footprint_stayed_in_lawn"] and stage["trim_loop_closed"]
            and stage["reserved_band_cut_before_trim_m2"] == 0.
            and stage["dynamic_recovered_area_m2"] == stage["pending_dynamic_area_m2"]):
        raise ValueError("the film, containment, recovery, and edge records do not agree")
    sealed = numeric/"episodes"/case_id
    notes = notes or Path("docs/challenge-v1/enclosed-trim.zh-CN.md")
    source_snapshot = root/"mower-pov-enclosed-source.zip"
    _match(sealed/"manifest.json", report["episode_manifest_sha256"])
    chart = _match(measurement/"coverage-stages.zh-CN.png", report["geometry_sha256"])
    video = _match(film/record["file"],record["sha256"])
    subtitles = film/f"{case_id}.srt"
    shutil.copyfile(measurement/subtitles.name, subtitles)
    frame_ledgers = _frame_ledgers(root,scratch,record)
    render_source = _code_identity()
    if any(read_json(path)["identity"]["source_sha256"] != render_source
           for name,path in frame_ledgers.items() if name.endswith("/request.json")):
        raise ValueError("a frame request is not from the packaged rendering source")
    subprocess.run(["git","diff","--quiet",source_commit,"--","src"],check=True)
    subprocess.run(["git","archive","--format=zip","--prefix=mower-pov/","--output",
                    str(source_snapshot),source_commit],check=True)
    perimeter_pair(numeric,scratch,measurement,case_id)

    playback_log = film/"playback.log"
    presentation = _picture_timing(video, frames)
    print(f"Verified presentation timestamps for {frames} frames. Starting 1× playback.",flush=True)
    playback = _play(video,record["sha256"],frames/30,playback_log)
    review = root/"review.json"
    write_json(review, {"playback":playback,"presentation":presentation,"program_playback":"PASS",
                        "human_continuous_view":"pending","human_audition":"pending"})

    contents = {
        "guide.zh-CN.md":notes.resolve(),
        "verification/regression.log":test_log.resolve(),
        "verification/review.json":review,
        source_snapshot.name:source_snapshot,
        "LICENSE":Path("LICENSE").resolve(),
        "THIRD_PARTY_NOTICES.md":Path("THIRD_PARTY_NOTICES.md").resolve(),
    }
    artifacts = [video, playback_log, film/"media-manifest.json", film/"decode.sha256", film/"ffprobe.json",
                 numeric/"request.json",numeric/"summary.json", measurement/"measurement.json",
                 chart, subtitles, root/"timeline.wav"]
    for label in ("opening","trim-lap","hedgehog"):
        excerpt = root/label/f"{label}-manifest.json"
        if excerpt.is_file():
            clip = read_json(excerpt)
            first, stop = clip["source_frames"]
            ledgers = (path for name,path in frame_ledgers.items() if name.endswith("/frames.jsonl"))
            rows = (json.loads(line) for path in ledgers for line in path.read_text().splitlines())
            expected = {str(row["frame"]):row["files"][f"frame-{row['frame']:06d}.png"] for row in rows
                        if "frame" in row and first <= row["frame"] < stop}
            if (clip["render_bundle_id"] != record["render_bundle_id"]
                    or clip["source_frame_sha256"] != expected
                    or clip["media"]["read_frames"] != stop - first):
                raise ValueError(f"{label} excerpt does not match its contiguous master frames")
            artifacts.extend((excerpt, _match(excerpt.parent/clip["file"],clip["sha256"])))
    for name in ("trim-before-after.jpg","trim-before-after.json"):
        path = measurement/name
        if path.is_file():
            artifacts.append(path)
    artifacts.extend(path for path in sealed.iterdir() if path.is_file())
    for path in artifacts:
        contents[str(path.relative_to(root))] = path
    contents.update(frame_ledgers)
    manifest = root/"delivery-manifest.json"
    checksums = {name:hash_file(path) for name,path in sorted(contents.items())}
    write_json(manifest, {"source_commit":source_commit,"renderer_source_sha256":render_source,
                          "episode_state_id":episode.state_id,"frames":frames,"fps":30,
                          "duration_s":frames/30,"files_sha256":checksums})
    contents[manifest.name] = manifest
    checksums[manifest.name] = hash_file(manifest)

    archive = root/f"{case_id}.zip"
    with NamedTemporaryFile(dir=root,suffix=".zip",prefix=".package-",delete=False) as staging:
        temporary = Path(staging.name)
    try:
        with ZipFile(temporary,"w",compression=ZIP_DEFLATED,compresslevel=4) as bundle:
            for name,path in sorted(contents.items()):
                compression = ZIP_STORED if path.suffix in {".mp4",".zip",".npz",".png"} else ZIP_DEFLATED
                bundle.write(path,name,compress_type=compression)
            bundle.writestr("SHA256SUMS","".join(f"{digest}  {name}\n" for name,digest in sorted(checksums.items())))
        with ZipFile(temporary) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("delivery ZIP failed the integrity check")
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)

    archive_checksum = archive.with_suffix(".zip.sha256")
    archive_checksum.write_text(f"{hash_file(archive)}  {archive.name}\n")
    index = [f"{case_id} 完整本地交付", f"代码目录  {Path.cwd()}", f"交付包  {archive}",
             f"交付包校验  {archive_checksum}", "", *(f"{name}  {file}" for name,file in sorted(contents.items()))]
    (root/"delivery-paths.zh-CN.txt").write_text("\n".join(index)+"\n",encoding="utf-8")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--test-log",type=Path,required=True)
    parser.add_argument("--source-commit",required=True)
    parser.add_argument("--case-id",default=CASE_ID)
    parser.add_argument("--notes",type=Path)
    args = parser.parse_args()
    print(package(args.root,args.scratch,args.test_log,args.source_commit,args.case_id,args.notes))


if __name__ == "__main__":
    main()
