"""Stage `fit_lens` (dev only; spec 04 "Lens in the dev run", T11).

Fits a real J-lens for the dev model with `anthropics/jacobian-lens` at the pinned commit
(`lens.fit_repo_commit`), on WikiText, and saves it in the repo's own format. The file is then
loaded through the same loader as the 27B file (`Lens.from_file`), which this stage also runs as
a check. Refuses `main` (the main run uses the pinned Neuronpedia file).

Writes `fit_lens/jacobian_lens.pt` and `fit_lens/report.json` (written last = the stage is done).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch

from vibecheck.config import lookup
from vibecheck.lens import Lens, LensError, _load_safe

LENS_FILE = "jacobian_lens.pt"
CHECKPOINT_FILE = "checkpoint.pt"  # runtime-only; never copied back (large, mid-fit state)
CORPUS = "Salesforce/wikitext wikitext-103-raw-v1 train (streaming, records >= 600 chars)"


def lens_path(store) -> Path:
    return store.path("fit_lens", LENS_FILE)


def _settings(config) -> dict:
    return {
        "repo_commit": lookup(config, "lens.fit_repo_commit"),
        "n_prompts": int(lookup(config, "lens.fit_n_prompts")),
        "max_seq_len": int(lookup(config, "lens.fit_max_seq_len")),
        "dim_batch": int(lookup(config, "lens.fit_dim_batch")),
    }


def installed_jlens_commit() -> str | None:
    """Commit of the installed `jlens` (pip records it for `git+https://...@<sha>` installs)."""
    import json
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        text = distribution("jlens").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    return (json.loads(text or "{}").get("vcs_info") or {}).get("commit_id")


def jlens_fitter(backend, settings: dict, out_path: Path, checkpoint_path: Path) -> dict:
    """The real fitter: anthropics/jacobian-lens on the GPU. Not run in CPU tests."""
    import jlens
    from jlens.examples import load_wikitext_prompts
    from transformers import AutoTokenizer

    got = installed_jlens_commit()
    if got != settings["repo_commit"]:
        raise RuntimeError(f"installed jlens is at commit {got!r}, config pins {settings['repo_commit']!r}")
    # from_hf sets tokenizer.add_bos_token = True: give it its own tokenizer so the Backend's stays as is.
    tok = AutoTokenizer.from_pretrained(backend.model.name_or_path)
    model = jlens.from_hf(backend.model, tok)
    prompts = load_wikitext_prompts(settings["n_prompts"])
    lens = jlens.fit(model, prompts, dim_batch=settings["dim_batch"], max_seq_len=settings["max_seq_len"],
                     checkpoint_path=str(checkpoint_path))
    lens.save(str(out_path))
    return {"corpus": CORPUS, "repo_commit": settings["repo_commit"]}


def _check_finite(path: Path) -> None:
    raw = _load_safe(path)
    bad = [k for k, t in raw["J"].items() if not torch.isfinite(t.float()).all()]
    if bad:
        raise LensError(f"fitted lens has non-finite values (fp16 overflow?) at layers {sorted(bad)}")


def run(backend, lens, config, store, fitter=None) -> None:
    if config.mode != "dev":
        raise ValueError("fit_lens is a dev-only stage; the main run loads the pinned lens file")
    if backend is None:
        raise ValueError("fit_lens needs a backend (the caller builds it)")
    settings = _settings(config)
    if store.path("fit_lens", "report.json").exists():
        return  # finished earlier (resume)
    fitter = fitter or jlens_fitter
    out = lens_path(store)
    t0 = time.time()
    info = {}
    store.save_with("fit_lens", LENS_FILE,
                    lambda p: info.update(fitter(backend, settings, p, store.path("fit_lens", CHECKPOINT_FILE))))
    seconds = time.time() - t0
    try:
        _check_finite(out)
        loaded = Lens.from_file(out, unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    except Exception:
        out.unlink(missing_ok=True)
        out.with_name(out.name + ".meta.json").unlink(missing_ok=True)
        raise
    raw = _load_safe(out)
    store.save_json("fit_lens", "report", {
        "mode": config.mode,
        "repo": "anthropics/jacobian-lens",
        "repo_commit": info.get("repo_commit", settings["repo_commit"]),
        "corpus": info.get("corpus"),
        "n_prompts": raw.get("n_prompts"),
        "max_seq_len": settings["max_seq_len"],
        "dim_batch": settings["dim_batch"],
        "layers": loaded.layers,
        "file": LENS_FILE,
        "file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "seconds": round(seconds, 1),
    })
