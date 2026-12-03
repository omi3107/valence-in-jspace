"""Stage `download` (T11, T12): fetch the model files once and record exactly what was fetched.

Writes `download/manifest.json`: model id, resolved revision (the snapshot commit), file sizes, and
for a pinned lens file (`lens.kind = "file"`, main run) its repo/filename/revision and size, so the
GPU stages find it in the cache. On Modal (T12) this runs in a CPU-only function.
The HF token, if any, comes from the environment (HF_TOKEN) only.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

from vibecheck import setup


def _lens(config) -> dict | None:
    lens = config.get("lens", {})
    if lens.get("kind") != "file":
        return None
    local = Path(setup._pinned_file(config))
    return {k: lens[k] for k in ("repo_id", "filename", "revision")} | {"bytes": local.stat().st_size}


def run(backend, lens, config, store) -> None:
    model_id = config["model"]["id"]
    snap = Path(snapshot_download(repo_id=model_id))
    files = {p.relative_to(snap).as_posix(): p.stat().st_size for p in sorted(snap.rglob("*")) if p.is_file()}
    store.save_json("download", "manifest", {
        "model_id": model_id,
        "revision": snap.name if snap.parent.name == "snapshots" else None,
        "files": files,
        "total_bytes": sum(files.values()),
        "lens": _lens(config),
    })
