"""Plain-Python side of the Modal app (T12, spec 01 "Modal app"). Needs no `modal` package.

`08-code/modal_app.py` reads everything it declares from here, so the CPU tests can check it:
- `function_specs(config)`: GPU (None = CPU) and timeout of every Modal function.
- `one_stage(text)`: the local entrypoint runs exactly one stage per call.
- `remote_run(stage, config_bytes)` -> {zip, error}: the body of every Modal function. Calls the same
  `runner.run_stage` as Colab and the CLI, then returns the run folder as a hash-manifest zip.
- `finish_call(...)`: local side. Saves the zip, unpacks it with the hash check, logs the time.
- `image_pins(lock_text)`: pip pins for the image, from `requirements-lock.txt`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

MODAL_STAGES: tuple[str, ...] = ("download", "pilot", "data", "h1", "h2", "h3")
GPU_DEFAULT = "A100-80GB"
TIMEOUT_DEFAULT = 3600       # spec 01: 1 h per function
H3_TIMEOUT_DEFAULT = 7200    # spec 01: h3 2 h
DOWNLOAD_TIMEOUT = 3600      # spec 01: download (CPU) 1 h

# Lock-file packages the image leaves out: local test tools and Windows-only.
_NOT_IN_IMAGE = {"pytest", "iniconfig", "pluggy", "colorama"}


def function_specs(config) -> dict[str, dict]:
    m = config.get("modal", {})
    gpu = m.get("gpu", GPU_DEFAULT)
    t = int(m.get("timeout_s", TIMEOUT_DEFAULT))
    specs = {"download": {"gpu": None, "timeout": DOWNLOAD_TIMEOUT}}
    for stage in ("pilot", "data", "h1", "h2"):
        specs[stage] = {"gpu": gpu, "timeout": t}
    specs["h3"] = {"gpu": gpu, "timeout": int(m.get("h3_timeout_s", H3_TIMEOUT_DEFAULT))}
    return specs


def one_stage(text: str) -> str:
    stage = (text or "").strip()
    if not stage or any(c in stage for c in ", ;"):
        raise ValueError(f"give exactly one stage per call, got {text!r}")
    if stage == "analysis":
        raise ValueError("analysis runs locally: python -m vibecheck.runner --stage analysis ...")
    if stage == "fit_lens":
        raise ValueError("fit_lens is dev only (main uses the pinned lens file)")
    if stage not in MODAL_STAGES:
        raise ValueError(f"unknown stage {stage!r}; Modal stages are {', '.join(MODAL_STAGES)}")
    return stage


def remote_run(stage: str, config_bytes: bytes, root: str | Path | None = None) -> dict:
    """Run one stage exactly like the CLI does, then zip the run folder with its sha256 manifest.

    Returns {"zip": bytes, "error": None | "<Type>: <message>"}. A failing stage (e.g. a main pilot
    check) still returns what it wrote, so its report reaches the researcher.
    """
    import traceback

    from vibecheck import runner, setup, sync
    from vibecheck.config import load_config
    from vibecheck.store import Store

    stage = one_stage(stage)
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.toml"
        cfg_path.write_bytes(config_bytes)  # same bytes -> same config sha256 as the local file
        config = load_config(cfg_path)
        root = Path(root) if root is not None else Path(config.get("store", {}).get("root", "results"))
        store = Store(root, config)
        need_backend, need_lens = setup.needs(stage)
        backend = setup.build_backend(config) if need_backend else None
        lens = setup.build_lens(config, backend, store) if need_lens else None
        error = None
        try:
            runner.run_stage(stage, config, store, backend=backend, lens=lens)
        except Exception as exc:  # reported to the caller with the files written so far
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"
        zpath = Path(tmp) / "results.zip"
        sync.pack(store.run_dir, zpath)
        return {"zip": zpath.read_bytes(), "error": error}


def finish_call(stage: str, blob: bytes, *, seconds: float, gpu: str | None,
                dist: str | Path, results: str | Path) -> dict:
    """Local side: keep the zip, unpack it with the hash check, append the call to the usage log."""
    from vibecheck import sync

    dist, results = Path(dist), Path(results)
    dist.mkdir(parents=True, exist_ok=True)
    tmp = dist / f"_incoming-{stage}.zip"
    tmp.write_bytes(blob)
    got = sync.unpack(tmp, results)  # raises before copying anything if a hash doesn't match
    zpath = dist / f"{got['run_id']}-{stage}.zip"
    tmp.replace(zpath)
    with open(results / "modal_usage.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"run_id": got["run_id"], "stage": stage, "gpu": gpu, "seconds": round(seconds, 1)}) + "\n")
    return got


def gpu_hours_used(log: str | Path) -> float:
    log = Path(log)
    if not log.exists():
        return 0.0
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(r["seconds"] for r in rows if r.get("gpu")) / 3600


def image_pins(lock_text: str) -> list[str]:
    pins = []
    for line in lock_text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, version = line.split("==")
        if name.lower() in _NOT_IN_IMAGE:
            continue
        pins.append(f"{name}=={version.split('+', 1)[0]}")
    return pins
