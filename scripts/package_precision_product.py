"""Verify and archive one sealed original-speed precision mission."""

import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from measure_precision_product import BASE_CASE, CASE
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.schema import read_json
from package_efficient_product import _verified_media


def package(root, baseline, *, baseline_case=BASE_CASE, case_id=CASE):
    root = root.resolve()
    prefix = case_id.split("-",1)[0]
    bundle_label = {"U06":"视觉避障精修","U07":"后院自主割草"}[prefix]
    verification = root/"verification"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if ((verification/"regression.commit").read_text().strip() != commit
            or (verification/"regression.exit").read_text().strip() != "0"):
        raise ValueError("the archived source commit must pass the regression suite")
    _, trace, verdict = load_episode(root/"numeric", case_id)
    _, old, _ = load_episode(baseline, baseline_case)
    audit = read_json(verification/f"{prefix.lower()}-comparison.json")
    if (not verdict["passed"] or audit["candidate"]["state_id"] != trace.state_id
            or audit["baseline"]["state_id"] != old.state_id):
        raise ValueError("the verification files must match the sealed runs")
    change = audit["delta"]
    if not (change["repeat_cut_m2"] < 0 and change["travel_m"] < 0
            and (case_id != CASE or change["first_cut_m2"] > 0)):
        raise ValueError("the candidate must cut more turf with fewer revisits and less travel on the common target")
    video, media = _verified_media(root, trace)
    snapshot = root/f"mower-pov-{prefix.lower()}-source.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=mower-pov/", "--output", str(snapshot), commit],
                   check=True)
    paths = [snapshot, root/f"{prefix}-实施与验收.zh-CN.md", root/"numeric/request.json", root/"numeric/summary.json",
             root/"film-manifest.json", root/"frame-sources.jsonl"]
    paths.extend(video.with_suffix(suffix) for suffix in (".srt", ".ffprobe.json", ".decode.sha256"))
    for folder in (root/"numeric/episodes", verification, root/"render-ledgers"):
        paths.extend(path for path in folder.rglob("*") if path.is_file() and not path.name.startswith("."))
    files = {path.relative_to(root).as_posix(): path for path in paths}
    manifest = {
        "source_commit": commit, "episode_state_id": trace.state_id, "baseline_state_id": old.state_id,
        "target_id": verdict["metrics"]["target_id"],
        "standalone_movie": {"file":str(video.relative_to(root)), "sha256":media["sha256"],
                             "bytes":video.stat().st_size, "duration_s":media["duration_s"]},
        "files": {name:hash_file(path) for name, path in sorted(files.items())},
    }
    descriptor = root/"delivery-manifest.json"
    write_json(descriptor, manifest)
    with NamedTemporaryFile(prefix=".u06-evidence-", suffix=".zip", dir=root, delete=False) as scratch:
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
        result = root/f"{prefix}-{bundle_label}-复现包.zip"
        staged.replace(result)
    finally:
        staged.unlink(missing_ok=True)
    (root/f"{prefix}-SHA256SUMS.txt").write_text(
        f"{media['sha256']}  {video.relative_to(root)}\n{hash_file(result)}  {result.name}\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-case", default=BASE_CASE)
    parser.add_argument("--case-id", default=CASE)
    args = parser.parse_args()
    print(package(args.root, args.baseline, baseline_case=args.baseline_case, case_id=args.case_id))


if __name__ == "__main__":
    main()
