"""Stage `fit_lens` (dev only, spec 04 "Lens in the dev run"; T11 test 2).

The real fitter (anthropics/jacobian-lens) needs a GPU and the repo; here a fake fitter writes a
file in the repo's own layout, so the stage's bookkeeping and the shared loader path are tested on CPU.
"""

import pytest
import torch

from vibecheck.config import load_config
from vibecheck.lens import Lens, LensError
from vibecheck.stages import fit_lens
from vibecheck.store import Store

COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"

DEV = f"""
[run]
run_id = "dev-fit"
mode = "dev"
frozen = false
seed = 1

[model]
id = "Qwen/Qwen3-1.7B"
dtype = "float16"
enable_thinking = false

[lens]
kind = "fitted"
fit_repo_commit = "{COMMIT}"
fit_n_prompts = 3
fit_max_seq_len = 32
fit_dim_batch = 8
"""

MAIN = """
[run]
run_id = "main-fit"
mode = "main"
frozen = false
seed = 1

[model]
id = "Qwen/Qwen3.6-27B"
dtype = "bfloat16"
enable_thinking = false

[lens]
kind = "file"
"""


def make(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    cfg = load_config(p)
    return cfg, Store(tmp_path / "results", cfg)


def fake_fitter(fill=None):
    """Writes what `JacobianLens.save` writes, for every layer below the last (the repo default)."""
    calls = []

    def fit(backend, settings, out_path, checkpoint_path):
        calls.append(settings)
        d, layers = backend.d_model, list(range(backend.n_layers - 1))
        torch.manual_seed(0)
        jac = {l: (torch.randn(d, d) if fill is None else torch.full((d, d), fill)).half() for l in layers}
        torch.save({"J": jac, "n_prompts": settings["n_prompts"], "source_layers": layers, "d_model": d}, out_path)
        return {"corpus": "fake corpus", "repo_commit": settings["repo_commit"]}

    fit.calls = calls
    return fit


def test_fit_lens_records_commit_corpus_prompt_count_and_layers(tmp_path, backend):
    cfg, store = make(tmp_path, DEV)
    fitter = fake_fitter()

    fit_lens.run(backend, None, cfg, store, fitter=fitter)

    report = store.load_json("fit_lens", "report")
    assert report["repo_commit"] == COMMIT
    assert report["corpus"] == "fake corpus"
    assert report["n_prompts"] == 3
    assert report["layers"] == [0, 1, 2]
    assert report["mode"] == "dev"
    assert len(report["file_sha256"]) == 64
    assert fitter.calls == [{"repo_commit": COMMIT, "n_prompts": 3, "max_seq_len": 32, "dim_batch": 8}]


def test_fitted_lens_loads_through_the_same_loader(tmp_path, backend):
    cfg, store = make(tmp_path, DEV)
    fit_lens.run(backend, None, cfg, store, fitter=fake_fitter())

    lens = Lens.from_file(fit_lens.lens_path(store), unembed=backend.unembedding(),
                          norm=backend.final_norm, n_layers=backend.n_layers)

    assert lens.form == "A" and lens.layers == [0, 1, 2]


def test_fit_lens_refuses_main_mode(tmp_path, backend):
    cfg, store = make(tmp_path, MAIN)
    fitter = fake_fitter()

    with pytest.raises(ValueError, match="dev"):
        fit_lens.run(backend, None, cfg, store, fitter=fitter)
    assert fitter.calls == []


def test_a_lens_with_non_finite_values_is_refused_and_no_report_is_written(tmp_path, backend):
    cfg, store = make(tmp_path, DEV)

    with pytest.raises(LensError, match="finite"):
        fit_lens.run(backend, None, cfg, store, fitter=fake_fitter(fill=float("nan")))
    assert not store.path("fit_lens", "report.json").exists()


def test_missing_repo_commit_is_refused_by_name(tmp_path, backend):
    cfg, store = make(tmp_path, DEV.replace(f'fit_repo_commit = "{COMMIT}"\n', ""))

    with pytest.raises(ValueError, match="lens.fit_repo_commit"):
        fit_lens.run(backend, None, cfg, store, fitter=fake_fitter())


def test_a_finished_fit_is_not_redone(tmp_path, backend):
    cfg, store = make(tmp_path, DEV)
    fit_lens.run(backend, None, cfg, store, fitter=fake_fitter())
    again = fake_fitter()

    fit_lens.run(backend, None, cfg, store, fitter=again)

    assert again.calls == []
