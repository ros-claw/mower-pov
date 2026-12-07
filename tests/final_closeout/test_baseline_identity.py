import json
import subprocess
from zipfile import ZipFile

import pytest

from mower_pov.cases.evidence import hash_file


def _git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()


@pytest.fixture
def frozen_checkout(tmp_path):
    repo = tmp_path / "source"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    config = repo / "scenarios/hero-video-v1/U08-ordered-mowing.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "--quiet", "-m", "frozen fixture")
    return repo, _git(repo, "rev-parse", "HEAD"), hash_file(config)


def test_wrong_commit_does_not_certify_a_baseline(frozen_checkout, tmp_path):
    from mower_pov.final_closeout.baseline import capture_baseline

    repo, _, _ = frozen_checkout
    audit = capture_baseline(repo, "f" * 40, tmp_path / "not-present")
    assert audit["status"] == "FAIL"
    assert audit["checks"]["exact_commit"] == "FAIL"


def test_local_configuration_requires_recorded_digest(frozen_checkout, tmp_path):
    from mower_pov.final_closeout.baseline import capture_baseline

    repo, commit, _ = frozen_checkout
    audit = capture_baseline(repo, commit, tmp_path)
    assert audit["checks"]["exact_commit"] == "PASS"
    assert audit["checks"]["source_configuration"] == "NOT_EVALUATED"
    assert audit["status"] == "NOT_EVALUATED"


def test_report_and_config_header_are_not_a_sealed_run(frozen_checkout, tmp_path):
    from mower_pov.final_closeout.baseline import capture_baseline

    repo, commit, _ = frozen_checkout
    delivery = tmp_path / "delivery"
    delivery.mkdir()
    (delivery / "U08-实施与验收.zh-CN.md").write_text("90.10%")
    archive = delivery / "mower-pov-u08-source.zip"
    relative = "scenarios/hero-video-v1/U08-ordered-mowing.json"
    with ZipFile(archive, "w") as contents:
        contents.write(repo / relative, f"mower-pov/{relative}")
    (delivery / "delivery-manifest.json").write_text(json.dumps({
        "source_commit": commit,
        "files": {archive.name: hash_file(archive)},
    }))
    audit = capture_baseline(repo, commit, delivery)
    assert audit["checks"]["source_configuration"] == "PASS"
    assert audit["checks"]["verified_episode"] == "NOT_EVALUATED"
    assert audit["status"] == "NOT_EVALUATED"
