"""Stage `download` (T11): fetch the model files once and record exactly what was fetched.

Writes `download/manifest.json`: model id, resolved revision (the snapshot commit), file sizes.
On Colab it fills the HF cache before the GPU stages; on Modal (T12) it runs in a CPU-only function.
The HF token, if any, comes from the environment (HF_TOKEN) only.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download


def run(backend, lens, config, store) -> None:
    model_id = config["model"]["id"]
    snap = Path(snapshot_download(repo_id=model_id))
    files = {p.relative_to(snap).as_posix(): p.stat().st_size for p in sorted(snap.rglob("*")) if p.is_file()}
    store.save_json("download", "manifest", {
        "model_id": model_id,
        "revision": snap.name if snap.parent.name == "snapshots" else None,
        "files": files,
        "total_bytes": sum(files.values()),
    })
