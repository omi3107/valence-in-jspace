"""Copy-back from the Colab runtime (T11 test 3): zip + sha256 manifest out, verified unpack in."""

import json
import zipfile

import pytest

from vibecheck import sync


def make_run(root, run_id="dev-001"):
    run = root / run_id
    (run / "pilot").mkdir(parents=True)
    (run / "fit_lens").mkdir()
    (run / "config.toml").write_bytes(b"[run]\n")
    (run / "pilot" / "report.json").write_bytes(b'{"ok": true}')
    (run / "fit_lens" / "jacobian_lens.pt").write_bytes(b"\x00\x01lens")
    (run / "fit_lens" / "checkpoint.pt").write_bytes(b"big mid-fit state")
    return run


def test_round_trip_puts_every_file_in_the_project_results_with_matching_hashes(tmp_path):
    run = make_run(tmp_path / "runtime")
    z = sync.pack(run, tmp_path / "out.zip")

    got = sync.unpack(z, tmp_path / "project" / "results")

    dest = tmp_path / "project" / "results" / "dev-001"
    assert (dest / "pilot" / "report.json").read_bytes() == b'{"ok": true}'
    assert (dest / "fit_lens" / "jacobian_lens.pt").read_bytes() == b"\x00\x01lens"
    assert got["run_id"] == "dev-001" and got["n_files"] == 3
    assert sync.verify(dest) == []  # hashes in the copied manifest match the copied files


def test_mid_fit_checkpoints_stay_on_the_runtime(tmp_path):
    z = sync.pack(make_run(tmp_path / "runtime"), tmp_path / "out.zip")
    names = zipfile.ZipFile(z).namelist()
    assert not any(n.endswith("checkpoint.pt") for n in names)


def test_a_corrupted_file_is_refused_and_nothing_is_copied(tmp_path):
    z = sync.pack(make_run(tmp_path / "runtime"), tmp_path / "out.zip")
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(bad, "w") as dst:
        for n in src.namelist():
            data = src.read(n)
            dst.writestr(n, b'{"ok": false}' if n.endswith("report.json") else data)

    with pytest.raises(sync.HashMismatch, match="report.json"):
        sync.unpack(bad, tmp_path / "project")
    assert not (tmp_path / "project" / "dev-001").exists()


def test_a_local_file_with_different_content_is_never_overwritten(tmp_path):
    z = sync.pack(make_run(tmp_path / "runtime"), tmp_path / "out.zip")
    local = tmp_path / "project" / "dev-001" / "pilot"
    local.mkdir(parents=True)
    (local / "report.json").write_bytes(b"older result")

    with pytest.raises(sync.HashMismatch, match="already exists"):
        sync.unpack(z, tmp_path / "project")
    assert (local / "report.json").read_bytes() == b"older result"


def test_a_jsonl_log_that_only_grew_on_the_runtime_is_updated(tmp_path):
    """devrun/timings.jsonl gets one line per stage, so each stage zip carries a longer copy."""
    run = make_run(tmp_path / "runtime")
    (run / "devrun").mkdir()
    log = run / "devrun" / "timings.jsonl"
    log.write_bytes(b'{"stage": "download"}\n')
    sync.unpack(sync.pack(run, tmp_path / "a.zip"), tmp_path / "project")
    log.write_bytes(b'{"stage": "download"}\n{"stage": "fit_lens"}\n')

    sync.unpack(sync.pack(run, tmp_path / "b.zip"), tmp_path / "project")

    dest = tmp_path / "project" / "dev-001"
    assert (dest / "devrun" / "timings.jsonl").read_bytes().count(b"\n") == 2
    assert sync.verify(dest) == []


def test_a_jsonl_log_that_changed_old_lines_is_still_refused(tmp_path):
    run = make_run(tmp_path / "runtime")
    (run / "devrun").mkdir()
    log = run / "devrun" / "timings.jsonl"
    log.write_bytes(b'{"stage": "download"}\n')
    sync.unpack(sync.pack(run, tmp_path / "a.zip"), tmp_path / "project")
    log.write_bytes(b'{"stage": "EDITED"}\n{"stage": "fit_lens"}\n')

    with pytest.raises(sync.HashMismatch, match="already exists"):
        sync.unpack(sync.pack(run, tmp_path / "b.zip"), tmp_path / "project")


def test_unpacking_the_same_zip_twice_is_fine(tmp_path):
    z = sync.pack(make_run(tmp_path / "runtime"), tmp_path / "out.zip")
    sync.unpack(z, tmp_path / "project")
    sync.unpack(z, tmp_path / "project")
    assert sync.verify(tmp_path / "project" / "dev-001") == []


def test_paths_escaping_the_run_folder_are_refused(tmp_path):
    bad = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("dev-001/../../evil.txt", b"x")
        z.writestr("dev-001/" + sync.MANIFEST, json.dumps({"../../evil.txt": "0" * 64}))

    with pytest.raises(ValueError, match="unsafe"):
        sync.unpack(bad, tmp_path / "project")
    assert not (tmp_path / "evil.txt").exists()
