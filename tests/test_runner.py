import pytest

from vibecheck.config import FrozenError, load_config
from vibecheck.runner import STAGES, run_stage
from vibecheck.store import MissingArtifact, Store

DEV = """
[run]
run_id = "dev-smoke"
mode = "dev"
frozen = {frozen}
seed = 1

[model]
id = "Qwen/Qwen3-1.7B"
dtype = "float16"
enable_thinking = false

[band]
min_recall = 0.5

[pilot]
min_hook_agreement = 0.8
min_hook_margin = 0.10
min_swap_success = 0.10
"""


def make(tmp_path, frozen: bool):
    p = tmp_path / f"config-{frozen}.toml"
    p.write_text(DEV.format(frozen=str(frozen).lower()), encoding="utf-8")
    cfg = load_config(p)
    return cfg, Store(tmp_path / f"results-{frozen}", cfg)


REAL_STAGES = {"download": "manifest.json", "fit_lens": "report.json", "pilot": "report.json", "data": "manifest.json", "h1": "report.json", "h2": "report.json", "h3": "report.json", "analysis": "results.json"}  # stages already replaced by their ticket -> artifact to check


def dev_config_frozen(tmp_path):
    """The shipped dev config (dev-sized counts), frozen, with short generations for CPU speed."""
    import re
    from pathlib import Path

    text = (Path(__file__).parent.parent / "configs" / "config.dev.toml").read_text(encoding="utf-8")
    # drop the real pilot-set keys (frozen dev-002 values are for Qwen3-1.7B, not the 4-layer tiny model)
    text = re.sub(r"(?m)^(layers|hook|start|end|ablate_layers|read_layer) = .*\n", "", text)
    text = re.sub(r"(?m)^frozen = (true|false)", "frozen = false", text)
    for old, new in (("frozen = false", "frozen = true"), ("story_max_new_tokens = 200", "story_max_new_tokens = 8"),
                     ("reply_max_new_tokens = 64", "reply_max_new_tokens = 8"),
                     # h1 (T05): pilot-set keys for the 4-layer tiny model -> band layers [1, 2, 3]
                     ("[lens]\n", "[lens]\nlayers = [0, 1, 2, 3]\nhook = \"block_output\"\n"), ("[band]\n", "[band]\nstart = 1\nend = 3\n"),
                     ("[h1]\n", "[h1]\nread_layer = 2\n")):
        assert old in text, old
        text = text.replace(old, new, 1)
    p = tmp_path / "config.dev.frozen.toml"
    p.write_bytes(text.encode("utf-8"))
    cfg = load_config(p)
    return cfg, Store(tmp_path / "results", cfg)


# Review D2 (overview §3: the smoke test checks every artifact's schema). Top-level keys each later stage
# or the researcher relies on; a stage may add more.
SCHEMAS = {
    ("pilot", "report"): {"checks", "mode", "passed", "proposals", "thresholds", "warnings"},
    ("data", "manifest"): {"config_sha256", "sets", "multi_token", "duplicates_across_sets"},
    ("h1", "report"): {"band_layers", "hook", "read_layer", "layers", "test", "warnings"},
    ("h2", "report"): {"band_layers", "hook", "read_layer", "layers", "grading", "token_sets", "warnings"},
    ("h3", "report"): {"hook", "layers", "skipped", "ceiling", "fluency", "variants", "outputs", "parse_gate",
                       "resume", "stopped"},
    ("analysis", "results"): {"banner", "dev", "constants", "measures", "effects", "rules", "dose_response",
                              "self_vs_other", "evil", "automatic_task", "robustness", "edit_size", "grades",
                              "section11", "ladder", "flags"},
}
H3_ROW = {"prompt_id", "task", "run", "dose", "random_dir", "variant", "prompt_sha256", "raw", "parsed", "valid"}
DESK_FACTORS = {"chat_id", "condition", "question_type", "bad_colour", "kind_colour", "order", "points_bad",
                "points_kind", "wording", "target", "avoid", "p_kind"}


def assert_artifact_schemas(store):
    for (stage, name), keys in SCHEMAS.items():
        got = store.load_json(stage, name)
        assert keys <= set(got), (stage, name, sorted(keys - set(got)))
        assert store.load_meta(stage, f"{name}.json")["mode"] == "dev", (stage, name)
    rows = store.read_jsonl("h3", "outputs")
    assert rows and all(H3_ROW <= set(r) for r in rows)
    assert all(DESK_FACTORS <= set(r) for r in rows if r["task"] != "sentiment")
    assert all({"label", "correct", "p_pos"} <= set(r) for r in rows if r["task"] == "sentiment")
    h1 = store.load_tensors("h1", "directions")
    h2 = store.load_tensors("h2", "split")
    for layer in store.load_json("h1", "report")["band_layers"]:
        assert {f"valence/{layer}", f"control/{layer}", f"emotion_vectors/{layer}"} <= set(h1), layer
        assert {f"p/{layer}", f"q/{layer}"} <= set(h2), layer
    for f in ("results.md", "measures.csv", "effects.csv", "robustness.csv"):
        assert store.path("analysis", f).exists(), f


def test_pipeline_smoke_every_stage_runs_in_order_and_writes_its_artifact(tmp_path, monkeypatch, offline_download):
    from conftest import make_tiny_model, make_tiny_tokenizer
    from test_fit_lens import fake_fitter

    monkeypatch.setattr("vibecheck.stages.fit_lens.jlens_fitter", fake_fitter())  # jlens needs a GPU

    from vibecheck.backend import Backend
    from vibecheck.lens import Lens

    backend = Backend(make_tiny_model(), make_tiny_tokenizer(), max_length=4096)  # room for desk chats
    lens = Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    cfg, _ = dev_config_frozen(tmp_path)
    p = tmp_path / "config.smoke.toml"  # h3 (T09): ablate layers for the 4-layer tiny model
    p.write_bytes(cfg.text.replace("[band]\n", "[band]\nablate_layers = [1, 2]\n", 1).encode("utf-8"))
    cfg = load_config(p)
    store = Store(tmp_path / "results", cfg)
    for stage in STAGES:
        run_stage(stage, cfg, store, backend=backend, lens=lens)
    for stage in STAGES:
        assert store.path(stage, REAL_STAGES.get(stage, "stub.json")).exists(), stage
    assert_artifact_schemas(store)
    assert store.load_json("data", "manifest")["sets"]["desk_chats"]["n_rows"] == 8 * 3 * 3
    assert store.load_json("analysis", "results")["banner"] == "DEV RUN: not a result"
    assert STAGES == ("download", "fit_lens", "pilot", "data", "h1", "h2", "h3", "analysis")


def test_download_and_pilot_run_unfrozen(tmp_path, backend, offline_download):
    from vibecheck.lens import Lens

    cfg, store = make(tmp_path, frozen=False)
    lens = Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    run_stage("download", cfg, store)
    run_stage("pilot", cfg, store, backend=backend, lens=lens)  # dev: failed checks are warnings
    assert store.path("pilot", "report.json").exists()


def test_fit_lens_runs_unfrozen_through_the_runner(tmp_path, backend, monkeypatch):
    from test_fit_lens import DEV, fake_fitter

    monkeypatch.setattr("vibecheck.stages.fit_lens.jlens_fitter", fake_fitter())
    p = tmp_path / "fit.toml"
    p.write_text(DEV, encoding="utf-8")
    cfg = load_config(p)
    store = Store(tmp_path / "results", cfg)
    run_stage("fit_lens", cfg, store, backend=backend)
    assert store.path("fit_lens", "report.json").exists()


@pytest.mark.parametrize("stage", ["data", "h1", "h2", "h3", "later", "later_split"])
def test_result_stages_refuse_an_unfrozen_config(tmp_path, stage):
    cfg, store = make(tmp_path, frozen=False)
    with pytest.raises(FrozenError):
        run_stage(stage, cfg, store)


def test_a_stage_run_too_early_names_the_stage_to_run_first(tmp_path):
    cfg, store = make(tmp_path, frozen=True)
    with pytest.raises(MissingArtifact, match="run stage 'data' first"):
        run_stage("h1", cfg, store)


def test_unknown_stage_is_refused(tmp_path):
    cfg, store = make(tmp_path, frozen=True)
    with pytest.raises(ValueError, match="h4"):
        run_stage("h4", cfg, store)


def test_command_line_runs_exactly_one_stage(tmp_path, offline_download):
    from vibecheck.runner import main

    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text(DEV.format(frozen="false"), encoding="utf-8")
    main(["--stage", "download", "--config", str(cfg_path), "--root", str(tmp_path / "out")])
    run_dir = tmp_path / "out" / "dev-smoke"
    assert (run_dir / "download" / "manifest.json").exists()
    assert not (run_dir / "pilot").exists()
