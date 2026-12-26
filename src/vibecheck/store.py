"""One run folder per run_id: results/<run_id>/<stage>/<file> (spec 01, Artifact store).

Rules:
- Files: JSON, JSONL, safetensors (tensors), text (Markdown, CSV). Every file gets a sidecar `<file>.meta.json`: run_id, stage, mode, config hash, time.
- The first write into a run folder records the config (copy + sha256). Any later write
  with a different config hash is refused: a changed config needs a new run_id.
- Files are written as raw UTF-8 bytes (no newline translation), so hashes are stable
  across Windows, Colab and Modal.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from vibecheck.config import Config


class RunConfigMismatch(RuntimeError):
    """This run folder was started with a different config."""


class MissingArtifact(FileNotFoundError):
    """An upstream stage hasn't written the file this stage needs."""


def _write_bytes_text(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


class Store:
    def __init__(self, root: str | Path, config: Config, run_id: str | None = None):
        """`run_id` overrides the config's only to READ another run's files (e.g. the pre-freeze lens)."""
        self.config = config
        self.run_dir = Path(root) / (run_id or config["run"]["run_id"])
        self.after_append = None  # called after every appended JSONL row (Modal: save progress, stop in time)

    # ---- run-folder lock -------------------------------------------------
    def _claim_run_dir(self) -> None:
        stamp = self.run_dir / "config.sha256"
        if stamp.exists():
            recorded = stamp.read_text(encoding="utf-8").strip()
            if recorded != self.config.sha256:
                raise RunConfigMismatch(
                    f"run folder {self.run_dir} was started with config {recorded[:12]}..., "
                    f"this config is {self.config.sha256[:12]}...: use a new run_id"
                )
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _write_bytes_text(self.run_dir / "config.toml", self.config.text)
        _write_bytes_text(stamp, self.config.sha256 + "\n")

    # ---- paths and metadata ----------------------------------------------
    def path(self, stage: str, filename: str) -> Path:
        return self.run_dir / stage / filename

    def _prepare(self, stage: str, filename: str) -> Path:
        self._claim_run_dir()
        path = self.path(stage, filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _write_meta(self, stage: str, filename: str) -> None:
        meta = {
            "run_id": self.config["run"]["run_id"],
            "stage": stage,
            "mode": self.config.mode,
            "config_sha256": self.config.sha256,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": None,
        }
        _write_bytes_text(self.path(stage, filename + ".meta.json"), json.dumps(meta, indent=2))

    def _existing(self, stage: str, filename: str) -> Path:
        path = self.path(stage, filename)
        if not path.exists():
            raise MissingArtifact(f"{path} not found: run stage '{stage}' first")
        return path

    def load_meta(self, stage: str, filename: str) -> dict:
        return json.loads(self._existing(stage, filename + ".meta.json").read_text(encoding="utf-8"))

    # ---- JSON ------------------------------------------------------------
    def save_json(self, stage: str, name: str, obj) -> Path:
        filename = f"{name}.json"
        path = self._prepare(stage, filename)
        _write_bytes_text(path, json.dumps(obj, indent=2))
        self._write_meta(stage, filename)
        return path

    def load_json(self, stage: str, name: str):
        return json.loads(self._existing(stage, f"{name}.json").read_text(encoding="utf-8"))

    # ---- text (Markdown, CSV) ---------------------------------------------
    def save_text(self, stage: str, filename: str, text: str) -> Path:
        path = self._prepare(stage, filename)
        _write_bytes_text(path, text)
        self._write_meta(stage, filename)
        return path

    # ---- any other file a library writes itself (e.g. a jacobian-lens .pt) ----------
    def save_with(self, stage: str, filename: str, write) -> Path:
        """`write(path)` creates the file; the store claims the run folder and adds the sidecar."""
        path = self._prepare(stage, filename)
        write(path)
        self._write_meta(stage, filename)
        return path

    # ---- tensors (safetensors; torch imported lazily so config/JSON work without it) ----
    def save_tensors(self, stage: str, name: str, tensors: dict) -> Path:
        from safetensors.torch import save_file

        filename = f"{name}.safetensors"
        path = self._prepare(stage, filename)
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(path))
        self._write_meta(stage, filename)
        return path

    def load_tensors(self, stage: str, name: str) -> dict:
        from safetensors.torch import load_file

        return load_file(str(self._existing(stage, f"{name}.safetensors")))

    # ---- JSONL (one row per line, appended as work finishes) ---------------
    def append_jsonl(self, stage: str, name: str, row: dict) -> None:
        filename = f"{name}.jsonl"
        path = self._prepare(stage, filename)
        with path.open("ab") as f:
            f.write((json.dumps(row) + "\n").encode("utf-8"))
        if not self.path(stage, filename + ".meta.json").exists():
            self._write_meta(stage, filename)
        if self.after_append is not None:
            self.after_append()

    def read_jsonl(self, stage: str, name: str) -> list[dict]:
        text = self._existing(stage, f"{name}.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]
