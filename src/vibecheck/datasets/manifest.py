"""Write every set as `data/<set>.jsonl` plus `data/manifest.json`; read them back checked (spec 02, Output)."""

from __future__ import annotations

import hashlib

from vibecheck.datasets.filters import DataError

STAGE = "data"


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_sets(store, sets: dict[str, dict], checks: dict | None = None) -> dict:
    """`sets` = {name: {"kind": "static"|"generated", "rows": [...], **extra}}; `checks` = extra
    top-level manifest fields (e.g. multi_token words). Returns the manifest.

    Old files of the same name are replaced (a rerun gives the same bytes, never appended rows).
    """
    entries = {}
    for name, spec in sets.items():
        rows = spec["rows"]
        if not rows:
            raise DataError(f"set {name!r} is empty")
        for filename in (f"{name}.jsonl", f"{name}.jsonl.meta.json"):
            store.path(STAGE, filename).unlink(missing_ok=True)
        for row in rows:
            store.append_jsonl(STAGE, name, row)
        extra = {k: v for k, v in spec.items() if k not in ("kind", "rows")}
        entries[name] = {"kind": spec["kind"], "n_rows": len(rows),
                         "sha256": _sha256(store.path(STAGE, f"{name}.jsonl")), **extra}
    manifest = {"config_sha256": store.config.sha256, **(checks or {}), "sets": entries}
    store.save_json(STAGE, "manifest", manifest)
    return manifest


def load_set(store, name: str) -> list[dict]:
    """Rows of one set, after checking its sha256 against the manifest."""
    entry = store.load_json(STAGE, "manifest")["sets"].get(name)
    if entry is None:
        raise DataError(f"set {name!r} is not in the data manifest")
    if _sha256(store.path(STAGE, f"{name}.jsonl")) != entry["sha256"]:
        raise DataError(f"set {name!r} changed after the manifest was written (sha256 mismatch)")
    return store.read_jsonl(STAGE, name)
