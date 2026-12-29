"""Build the Backend and the Lens from the config (T11). Used by the CLI, the Colab notebook and Modal.

lens.kind:
- "fitted":   the dev lens written by stage `fit_lens` (dev only)
- "file":     the pinned file `lens.repo_id` / `lens.filename` / `lens.revision` from the HF Hub
- "identity": J = I (logit lens); tests and fallback only, no science
`[lens_compare]` (ADR 0001) names a second pinned file: loaded as `lens.compare`, reported only, never picks layers.
"""

from __future__ import annotations

from huggingface_hub import hf_hub_download

from vibecheck.config import lookup
from vibecheck.lens import Lens, inspect_lens_file
from vibecheck.store import Store

# stage -> (needs a Backend, needs a Lens)
_NEEDS = {
    "download": (False, False), "fit_lens": (True, False), "pilot": (True, True), "data": (True, False),
    "h1": (True, False), "h2": (True, True), "h3": (True, True), "analysis": (False, False),
    "later": (True, True), "later_split": (True, True),
}


def needs(stage: str) -> tuple[bool, bool]:
    return _NEEDS[stage]


def build_backend(config):
    import torch

    from vibecheck.backend import Backend

    device_map = "cuda" if torch.cuda.is_available() else None  # one device; jlens forbids "auto"
    return Backend.from_pretrained(config["model"]["id"], config["model"]["dtype"], device_map=device_map)


def _pinned_file(config, section: str = "lens") -> str:
    return hf_hub_download(**{k: lookup(config, f"{section}.{k}") for k in ("repo_id", "filename", "revision")})


def build_lens(config, backend, store) -> Lens:
    common = {"unembed": backend.unembedding(), "norm": backend.final_norm, "n_layers": backend.n_layers}
    lens = _main_lens(config, store, common)
    if "lens_compare" in config:
        lens.compare = Lens.from_file(_pinned_file(config, "lens_compare"), **common)
    return lens


def _main_lens(config, store, common: dict) -> Lens:
    kind = lookup(config, "lens.kind")
    if kind == "identity":
        return Lens.identity(**common)
    if kind == "fitted":
        from vibecheck.stages.fit_lens import LENS_FILE

        # The frozen run lives in a new run folder (a changed config needs a new run_id), so it
        # points at the pre-freeze run where fit_lens ran with `lens.fit_run_id`.
        fit_run = config["lens"].get("fit_run_id")
        src = store if fit_run is None else Store(store.run_dir.parent, config, run_id=fit_run)
        src.load_meta("fit_lens", LENS_FILE)  # raises MissingArtifact naming fit_lens
        return Lens.from_file(src.path("fit_lens", LENS_FILE), **common)
    if kind == "file":
        return Lens.from_file(_pinned_file(config), **common)
    raise ValueError(f"lens.kind must be fitted, file or identity, got {kind!r}")


def check_main_lens_structure(main_config, store) -> dict:
    """Free structure check of the pinned 27B lens file (no model): keys, shapes, layers.

    Reads repo_id/filename/revision from the MAIN config (one source of truth) and saves the
    report into the dev run folder as `lens_check/main_lens_structure.json`.
    """
    info = inspect_lens_file(_pinned_file(main_config))
    info["source"] = {k: lookup(main_config, f"lens.{k}") for k in ("repo_id", "filename", "revision")}
    store.save_json("lens_check", "main_lens_structure", info)
    return info
