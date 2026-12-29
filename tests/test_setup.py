"""Building the Backend and Lens from config, the download stage, and the 27B lens structure check (T11).

Hugging Face Hub calls are faked at the module boundary; everything else is real.
"""

import hashlib

import pytest
import torch

from vibecheck import setup
from vibecheck.config import load_config
from vibecheck.lens import Lens, LensError
from vibecheck.runner import run_stage
from vibecheck.store import MissingArtifact, Store

BASE = """
[run]
run_id = "dev-setup"
mode = "dev"
frozen = false
seed = 1

[model]
id = "Qwen/Qwen3-1.7B"
dtype = "float16"
enable_thinking = false

[lens]
{lens}
"""


def make(tmp_path, lens_section):
    p = tmp_path / "c.toml"
    p.write_text(BASE.format(lens=lens_section), encoding="utf-8")
    cfg = load_config(p)
    return cfg, Store(tmp_path / "results", cfg)


def jlens_file(path, backend, layers):
    d = backend.d_model
    torch.save({"J": {l: torch.eye(d).half() for l in layers}, "n_prompts": 1, "source_layers": layers,
                "d_model": d}, path)


def test_identity_kind_builds_the_identity_lens(tmp_path, backend):
    cfg, store = make(tmp_path, 'kind = "identity"')
    lens = setup.build_lens(cfg, backend, store)
    assert lens.form == "identity" and lens.layers == list(range(backend.n_layers))


def test_fitted_kind_loads_the_fit_lens_output_and_keeps_its_path(tmp_path, backend):
    cfg, store = make(tmp_path, 'kind = "fitted"')
    store.save_with("fit_lens", "jacobian_lens.pt", lambda p: jlens_file(p, backend, [0, 1, 2]))

    lens = setup.build_lens(cfg, backend, store)

    assert lens.form == "A" and lens.layers == [0, 1, 2]
    assert lens.path == store.path("fit_lens", "jacobian_lens.pt")


def test_fitted_kind_before_fit_lens_names_the_stage_to_run(tmp_path, backend):
    cfg, store = make(tmp_path, 'kind = "fitted"')
    with pytest.raises(MissingArtifact, match="fit_lens"):
        setup.build_lens(cfg, backend, store)


def test_file_kind_downloads_the_pinned_file(tmp_path, backend, monkeypatch):
    cfg, store = make(tmp_path, 'kind = "file"\nrepo_id = "org/lens"\nfilename = "m/lens.pt"\nrevision = "abc"')
    local = tmp_path / "hub" / "lens.pt"
    local.parent.mkdir()
    jlens_file(local, backend, [1, 2])
    calls = []
    monkeypatch.setattr(setup, "hf_hub_download", lambda **kw: calls.append(kw) or str(local))

    lens = setup.build_lens(cfg, backend, store)

    assert calls == [{"repo_id": "org/lens", "filename": "m/lens.pt", "revision": "abc"}]
    assert lens.layers == [1, 2] and lens.path == local


def test_unknown_lens_kind_is_refused(tmp_path, backend):
    cfg, store = make(tmp_path, 'kind = "magic"')
    with pytest.raises(ValueError, match="lens.kind"):
        setup.build_lens(cfg, backend, store)


@pytest.mark.parametrize("stage, backend_needed, lens_needed", [
    ("download", False, False), ("fit_lens", True, False), ("pilot", True, True), ("data", True, False),
    ("h1", True, False), ("h2", True, True), ("h3", True, True), ("analysis", False, False),
    ("later", True, True), ("later_split", True, True),
])
def test_each_stage_says_what_it_needs(stage, backend_needed, lens_needed):
    assert setup.needs(stage) == (backend_needed, lens_needed)


# ---- download stage --------------------------------------------------------------------
def fake_snapshot(tmp_path, sha="0123abcd"):
    snap = tmp_path / "hub" / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"x" * 10)
    return snap


def test_download_records_model_id_revision_and_file_sizes(tmp_path, monkeypatch):
    cfg, store = make(tmp_path, 'kind = "identity"')
    snap = fake_snapshot(tmp_path)
    calls = []
    monkeypatch.setattr("vibecheck.stages.download.snapshot_download", lambda **kw: calls.append(kw) or str(snap))

    run_stage("download", cfg, store)

    m = store.load_json("download", "manifest")
    assert calls == [{"repo_id": "Qwen/Qwen3-1.7B"}]
    assert m["model_id"] == "Qwen/Qwen3-1.7B" and m["revision"] == "0123abcd"
    assert m["files"] == {"config.json": 2, "model.safetensors": 10}
    assert m["total_bytes"] == 12


# ---- structure check of the pinned 27B lens file (no model) -------------------------------
MAIN_LENS = """
[run]
run_id = "main-x"
mode = "main"
frozen = false
seed = 1

[model]
id = "Qwen/Qwen3.6-27B"
dtype = "bfloat16"
enable_thinking = false

[lens]
kind = "file"
repo_id = "neuronpedia/jacobian-lens"
filename = "big/lens.pt"
revision = "d252"
"""


def test_main_lens_structure_check_reads_main_keys_and_saves_report_in_dev_run(tmp_path, backend, monkeypatch):
    dev_cfg, store = make(tmp_path, 'kind = "fitted"')
    main_path = tmp_path / "main.toml"
    main_path.write_text(MAIN_LENS, encoding="utf-8")
    local = tmp_path / "big.pt"
    jlens_file(local, backend, [5, 9])
    calls = []
    monkeypatch.setattr(setup, "hf_hub_download", lambda **kw: calls.append(kw) or str(local))

    report = setup.check_main_lens_structure(load_config(main_path), store)

    assert calls == [{"repo_id": "neuronpedia/jacobian-lens", "filename": "big/lens.pt", "revision": "d252"}]
    assert report["layers"] == [5, 9] and report["source"]["revision"] == "d252"
    assert store.load_json("lens_check", "main_lens_structure")["layers"] == [5, 9]


def test_fitted_kind_can_load_the_lens_fitted_in_the_pre_freeze_run(tmp_path, backend):
    """Freezing changes the config hash, so data..analysis run in a new run folder (store rule);
    `lens.fit_run_id` points at the run folder where fit_lens ran."""
    pre_cfg, pre_store = make(tmp_path, 'kind = "fitted"')  # run_id dev-setup
    pre_store.save_with("fit_lens", "jacobian_lens.pt", lambda p: jlens_file(p, backend, [0, 2]))
    p = tmp_path / "frozen.toml"
    p.write_text(BASE.format(lens='kind = "fitted"\nfit_run_id = "dev-setup"')
                 .replace('\nrun_id = "dev-setup"', '\nrun_id = "dev-frozen"').replace("frozen = false", "frozen = true"),
                 encoding="utf-8")
    cfg = load_config(p)

    lens = setup.build_lens(cfg, backend, Store(tmp_path / "results", cfg))

    assert lens.layers == [0, 2]
    assert lens.path == pre_store.path("fit_lens", "jacobian_lens.pt")


def test_download_also_prefetches_the_pinned_lens_file(tmp_path, monkeypatch):
    """Main run: the lens file is fetched on the CPU function too, so no GPU time is spent on it."""
    cfg, store = make(tmp_path, 'kind = "file"\nrepo_id = "org/lens"\nfilename = "a/l.pt"\nrevision = "abc"')
    snap = fake_snapshot(tmp_path)
    monkeypatch.setattr("vibecheck.stages.download.snapshot_download", lambda **kw: str(snap))
    local = tmp_path / "l.pt"
    local.write_bytes(b"y" * 7)
    calls = []
    monkeypatch.setattr(setup, "hf_hub_download", lambda **kw: calls.append(kw) or str(local))

    run_stage("download", cfg, store)

    assert calls == [{"repo_id": "org/lens", "filename": "a/l.pt", "revision": "abc"}]
    m = store.load_json("download", "manifest")
    assert m["lens"] == {"repo_id": "org/lens", "filename": "a/l.pt", "revision": "abc", "bytes": 7,
                         "sha256": hashlib.sha256(b"y" * 7).hexdigest()}


def test_download_skips_the_lens_when_it_is_not_a_file_lens(tmp_path, monkeypatch):
    cfg, store = make(tmp_path, 'kind = "fitted"')
    snap = fake_snapshot(tmp_path)
    monkeypatch.setattr("vibecheck.stages.download.snapshot_download", lambda **kw: str(snap))
    monkeypatch.setattr(setup, "hf_hub_download", lambda **kw: pytest.fail("no lens download"))
    run_stage("download", cfg, store)
    assert store.load_json("download", "manifest")["lens"] is None


# ---- J++ main lens + plain J-lens to compare (ADR 0001) ---------------------------------
TWO = 'kind = "file"\nrepo_id = "org/lens"\nfilename = "jpp.pt"\nrevision = "aaa"\n{sha}\n' \
      '[lens_compare]\nrepo_id = "org/lens"\nfilename = "plain.pt"\nrevision = "bbb"'


def test_the_comparison_lens_is_loaded_next_to_the_main_lens(tmp_path, backend, monkeypatch):
    cfg, store = make(tmp_path, TWO.format(sha=""))
    jlens_file(tmp_path / "jpp.pt", backend, [0, 1])
    jlens_file(tmp_path / "plain.pt", backend, [1, 2])
    monkeypatch.setattr(setup, "hf_hub_download", lambda **kw: str(tmp_path / kw["filename"]))
    lens = setup.build_lens(cfg, backend, store)
    assert lens.path.name == "jpp.pt" and lens.layers == [0, 1]
    assert lens.compare.path.name == "plain.pt" and lens.compare.layers == [1, 2]
    assert lens.compare.compare is None


def test_no_comparison_lens_unless_the_config_names_one(tmp_path, backend):
    cfg, store = make(tmp_path, 'kind = "identity"')
    assert setup.build_lens(cfg, backend, store).compare is None


def test_download_fetches_both_lenses_and_checks_the_sha256(tmp_path, monkeypatch):
    (tmp_path / "jpp.pt").write_bytes(b"main")
    (tmp_path / "plain.pt").write_bytes(b"other")
    right = hashlib.sha256(b"main").hexdigest()
    snap = fake_snapshot(tmp_path)
    monkeypatch.setattr("vibecheck.stages.download.snapshot_download", lambda **kw: str(snap))
    monkeypatch.setattr(setup, "hf_hub_download", lambda **kw: str(tmp_path / kw["filename"]))
    cfg, store = make(tmp_path, TWO.format(sha=f'sha256 = "{right}"'))
    run_stage("download", cfg, store)
    m = store.load_json("download", "manifest")
    assert m["lens"]["sha256"] == right and m["lens"]["revision"] == "aaa"
    assert m["lens_compare"]["filename"] == "plain.pt" and m["lens_compare"]["bytes"] == 5


def test_download_stops_on_a_wrong_sha256_and_writes_no_manifest(tmp_path, monkeypatch):
    (tmp_path / "jpp.pt").write_bytes(b"main")
    snap = fake_snapshot(tmp_path)
    monkeypatch.setattr("vibecheck.stages.download.snapshot_download", lambda **kw: str(snap))
    monkeypatch.setattr(setup, "hf_hub_download", lambda **kw: str(tmp_path / kw["filename"]))
    cfg, store = make(tmp_path, TWO.format(sha=f'sha256 = "{"0" * 64}"'))
    with pytest.raises(LensError, match="sha256.*ask the researcher"):
        run_stage("download", cfg, store)
    assert not store.path("download", "manifest.json").exists()


def test_config_refuses_an_incomplete_comparison_lens_or_a_malformed_sha256(tmp_path):
    from vibecheck.config import ConfigError

    with pytest.raises(ConfigError, match="lens_compare.revision"):
        make(tmp_path, TWO.format(sha="").replace('\nrevision = "bbb"', ""))
    with pytest.raises(ConfigError, match="lens.sha256"):
        make(tmp_path, TWO.format(sha='sha256 = "abc"'))
