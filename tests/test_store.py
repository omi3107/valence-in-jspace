import json

import pytest

from vibecheck.config import load_config
from vibecheck.store import Store

DEV = """
[run]
run_id = "dev-001"
mode = "dev"
frozen = true
seed = 1

[model]
id = "Qwen/Qwen3-1.7B"
dtype = "float16"
enable_thinking = false
"""


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(DEV, encoding="utf-8")
    return load_config(p)


def test_saved_json_round_trips_and_carries_metadata(tmp_path, cfg):
    store = Store(tmp_path / "results", cfg)
    store.save_json("h1", "report", {"accuracy": 0.9})

    assert store.load_json("h1", "report") == {"accuracy": 0.9}
    meta = store.load_meta("h1", "report.json")
    assert meta["run_id"] == "dev-001"
    assert meta["stage"] == "h1"
    assert meta["mode"] == "dev"
    assert meta["config_sha256"] == cfg.sha256
    assert "created_utc" in meta


def test_first_write_records_the_config_and_its_hash(tmp_path, cfg):
    store = Store(tmp_path / "results", cfg)
    store.save_json("pilot", "report", {})
    run_dir = tmp_path / "results" / "dev-001"
    assert (run_dir / "config.sha256").read_text(encoding="utf-8").strip() == cfg.sha256
    assert (run_dir / "config.toml").read_text(encoding="utf-8") == DEV


def test_writing_with_a_different_config_into_the_same_run_is_refused(tmp_path, cfg):
    from vibecheck.store import RunConfigMismatch

    Store(tmp_path / "results", cfg).save_json("pilot", "report", {})

    other = tmp_path / "other.toml"
    other.write_text(DEV.replace("seed = 1", "seed = 2"), encoding="utf-8")
    store2 = Store(tmp_path / "results", load_config(other))
    with pytest.raises(RunConfigMismatch, match="run_id"):
        store2.save_json("h1", "report", {})


def test_missing_upstream_artifact_names_the_stage_to_run_first(tmp_path, cfg):
    from vibecheck.store import MissingArtifact

    store = Store(tmp_path / "results", cfg)
    with pytest.raises(MissingArtifact, match="run stage 'data' first"):
        store.load_json("data", "manifest")


def test_jsonl_rows_append_and_read_back(tmp_path, cfg):
    store = Store(tmp_path / "results", cfg)
    store.append_jsonl("h3", "outputs", {"prompt_id": "a", "run": "A"})
    store.append_jsonl("h3", "outputs", {"prompt_id": "a", "run": "B"})
    assert store.read_jsonl("h3", "outputs") == [
        {"prompt_id": "a", "run": "A"},
        {"prompt_id": "a", "run": "B"},
    ]
    assert store.load_meta("h3", "outputs.jsonl")["stage"] == "h3"


# T02 test 12: tensors as safetensors, same sidecar metadata ------------------
def test_tensors_round_trip_as_safetensors_with_the_same_sidecar_metadata(tmp_path, cfg):
    import torch
    from safetensors.torch import load_file

    store = Store(tmp_path / "results", cfg)
    tensors = {"valence_dir": torch.randn(64), "acts": torch.randn(3, 4, 64, dtype=torch.bfloat16)}
    path = store.save_tensors("h1", "directions", tensors)

    assert path.name == "directions.safetensors"
    assert set(load_file(path)) == {"valence_dir", "acts"}  # a plain safetensors file
    loaded = store.load_tensors("h1", "directions")
    assert set(loaded) == {"valence_dir", "acts"}
    for key, value in tensors.items():
        assert loaded[key].dtype == value.dtype
        assert torch.equal(loaded[key], value)
    meta = store.load_meta("h1", "directions.safetensors")
    assert (meta["run_id"], meta["stage"], meta["mode"], meta["config_sha256"]) == ("dev-001", "h1", "dev", cfg.sha256)


def test_missing_tensor_file_names_the_stage_to_run_first(tmp_path, cfg):
    from vibecheck.store import MissingArtifact

    with pytest.raises(MissingArtifact, match="run stage 'h1' first"):
        Store(tmp_path / "results", cfg).load_tensors("h1", "directions")


def test_saved_text_is_raw_utf8_with_a_sidecar_meta(tmp_path, cfg):
    store = Store(tmp_path / "results", cfg)
    path = store.save_text("analysis", "results.md", "# α results\nline 2\n")
    assert path.read_bytes() == "# α results\nline 2\n".encode("utf-8")  # no CRLF on Windows
    assert store.load_meta("analysis", "results.md")["stage"] == "analysis"
