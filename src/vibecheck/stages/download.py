"""Stage `download` (T11, T12): fetch the model files once and record exactly what was fetched.

Writes `download/manifest.json`: model id, resolved revision (the snapshot commit), file sizes, and
for each pinned lens file (`lens.kind = "file"`, and `[lens_compare]`) its repo/filename/revision, size
and sha256, so the GPU stages find it in the cache. A file that differs from the config's sha256 stops the stage. On Modal (T12) this runs in a CPU-only function.
The HF token, if any, comes from the environment (HF_TOKEN) only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

from vibecheck import setup
from vibecheck.lens import LensError


def _lens(config, section: str) -> dict | None:
    lens = config.get(section, {})
    if not lens or (section == "lens" and lens.get("kind") != "file"):
        return None
    local = Path(setup._pinned_file(config, section))
    with open(local, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if lens.get("sha256", sha) != sha:
        raise LensError(f"{section}: {lens['filename']} has sha256 {sha}, the config says {lens['sha256']}. "
                        "Stop and ask the researcher")
    return {k: lens[k] for k in ("repo_id", "filename", "revision")} | {"bytes": local.stat().st_size, "sha256": sha}


def run(backend, lens, config, store) -> None:
    model_id = config["model"]["id"]
    snap = Path(snapshot_download(repo_id=model_id))
    files = {p.relative_to(snap).as_posix(): p.stat().st_size for p in sorted(snap.rglob("*")) if p.is_file()}
    store.save_json("download", "manifest", {
        "model_id": model_id,
        "revision": snap.name if snap.parent.name == "snapshots" else None,
        "files": files,
        "total_bytes": sum(files.values()),
        "lens": _lens(config, "lens"),
        "lens_compare": _lens(config, "lens_compare"),
    })
