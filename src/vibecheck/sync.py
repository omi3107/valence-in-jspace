"""Copy-back between a remote runtime (Colab) and the project folder (spec 01, Plain runner; T11).

- `pack(run_dir, zip_path)` on the runtime: zips `results/<run_id>/` with `MANIFEST.sha256.json`
  (sha256 of every file). Mid-fit checkpoints stay on the runtime.
- `unpack(zip_path, results_root)` locally: checks every hash BEFORE copying anything, never
  overwrites a different local file, refuses paths that leave the run folder. A stage counts as
  done only after its files are unpacked here.

CLI (from 08-code/):  python -m vibecheck.sync unpack <zip> [--root results]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

MANIFEST = "MANIFEST.sha256.json"
SKIP_SUFFIX = ("checkpoint.pt",)


class HashMismatch(RuntimeError):
    """A file's bytes don't match the manifest, or would replace different local bytes."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(run_dir: Path) -> dict[str, Path]:
    return {p.relative_to(run_dir).as_posix(): p for p in sorted(run_dir.rglob("*"))
            if p.is_file() and p.name != MANIFEST and not p.name.endswith(SKIP_SUFFIX)}


def pack(run_dir, zip_path) -> Path:
    run_dir, zip_path = Path(run_dir), Path(zip_path)
    files = _files(run_dir)
    manifest = {rel: _sha(p.read_bytes()) for rel, p in files.items()}
    (run_dir / MANIFEST).write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, p in files.items():
            z.write(p, f"{run_dir.name}/{rel}")
        z.write(run_dir / MANIFEST, f"{run_dir.name}/{MANIFEST}")
    return zip_path


def _safe_rel(rel: str) -> str:
    parts = PurePosixPath(rel).parts
    if not parts or rel.startswith("/") or any(p in ("..", "") or ":" in p for p in parts):
        raise ValueError(f"unsafe path in zip: {rel!r}")
    return rel


def _grew(local: Path, rel: str, blob: bytes) -> bool:
    """An append-only .jsonl log (e.g. devrun/timings.jsonl) whose old lines are unchanged."""
    return rel.endswith(".jsonl") and blob.startswith(local.read_bytes())


def unpack(zip_path, results_root) -> dict:
    results_root = Path(results_root)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        run_ids = {n.split("/", 1)[0] for n in names}
        if len(run_ids) != 1:
            raise ValueError(f"zip must hold exactly one run folder, found {sorted(run_ids)}")
        run_id = _safe_rel(run_ids.pop())
        manifest = json.loads(z.read(f"{run_id}/{MANIFEST}"))
        for rel in [n.split("/", 1)[1] for n in names]:
            _safe_rel(rel)
        for rel in manifest:
            _safe_rel(rel)
        data = {rel: z.read(f"{run_id}/{rel}") for rel in manifest}
    extra = {n.split("/", 1)[1] for n in names} - set(manifest) - {MANIFEST}
    if extra:
        raise HashMismatch(f"files not in the manifest: {sorted(extra)}")
    dest = results_root / run_id
    for rel, blob in data.items():  # check everything first; copy nothing on any problem
        if _sha(blob) != manifest[rel]:
            raise HashMismatch(f"{rel}: sha256 doesn't match the manifest (corrupted transfer?)")
        local = dest / rel
        if local.exists() and _sha(local.read_bytes()) != manifest[rel] and not _grew(local, rel, blob):
            raise HashMismatch(f"{local} already exists with different content; use a new run_id or move it")
    for rel, blob in data.items():
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)
    _merge_manifest(dest, manifest)
    return {"run_id": run_id, "n_files": len(data), "dest": str(dest)}


def _merge_manifest(dest: Path, manifest: dict) -> None:
    path = dest / MANIFEST
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(manifest)
    path.write_bytes(json.dumps(dict(sorted(old.items())), indent=2).encode("utf-8"))


def verify(run_dir) -> list[str]:
    """Files in the local run folder whose bytes don't match its manifest (empty = all good)."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    return [rel for rel, h in manifest.items()
            if not (run_dir / rel).exists() or _sha((run_dir / rel).read_bytes()) != h]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Unpack a results zip from the runtime and check hashes.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unpack")
    u.add_argument("zip", type=Path)
    u.add_argument("--root", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    got = unpack(args.zip, args.root)
    print(f"ok: {got['n_files']} files, all sha256 match, in {got['dest']}")


if __name__ == "__main__":
    main()
