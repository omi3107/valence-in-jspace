"""Plain-Python side of the Modal app (T12, spec 01 "Modal app"). Needs no `modal` package.

`08-code/modal_app.py` reads everything it declares from here, so the CPU tests can check it:
- `function_specs(config)`: GPU (None = CPU) and timeout of every Modal function.
- `one_stage(text)`: the local entrypoint runs exactly one stage per call.
- `remote_run(stage, config_bytes)` -> {zip, error}: the body of every Modal function. Calls the same
  `runner.run_stage` as Colab and the CLI, then returns the run folder as a hash-manifest zip.
- `finish_call(...)`: local side. Saves the zip, unpacks it with the hash check.
- `budget_check` / `log_call`: refuse a call that could pass `BUDGET_USD`; log every call's cost.
- `image_pins(lock_text)`: pip pins for the image, from `requirements-lock.txt`.
"""

from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODAL_STAGES: tuple[str, ...] = ("download", "pilot", "data", "h1", "h2", "h3", "later", "later_split")
GPU_DEFAULT = "A100-80GB"
TIMEOUT_DEFAULT = 3600       # spec 01: 1 h per function
H3_TIMEOUT_DEFAULT = 7200    # spec 01: h3 2 h
DOWNLOAD_TIMEOUT = 3600      # spec 01: download (CPU) 1 h

# ---- money (researcher, 2026-12-09: the run must stay inside the $30 credit) -------------
# Prices from modal.com/pricing, read 2026-12-09 (base rates; no region pinning, preemptible).
GPU_USD_PER_S = {"A100-80GB": 0.000747}
CPU_USD_PER_CORE_S = 0.0000131
MEM_USD_PER_GIB_S = 0.00000222
# Our own cap, below the $30 credit: margin for image builds, storage, and Modal's stop delay.
BUDGET_USD = 29.0  # per calendar month (UTC): the credit resets every month
# (request, limit) per function kind. Modal bills max(request, use); the limit caps use, so
# pricing at the limit is the worst case.
RESOURCES = {
    "cpu": {"cpu": (4.0, 4), "memory": (8192, 8192)},
    "gpu": {"cpu": (4.0, 4), "memory": (32768, 65536)},
}


# ---- progress on the volume ----------------------------------------------------------------
CHECKPOINT_EVERY_S = 60.0    # save appended rows to the volume at most this often
STOP_MARGIN_S = 300.0        # a resumable stage stops itself this long before Modal would kill it
RESUMABLE = frozenset({"h3", "later", "later_split"})  # skips rows already written; other stages start over


class TimeUp(RuntimeError):
    """Stopped just before the time limit. Rows are saved: run the same command again to continue."""


class BudgetError(RuntimeError):
    """A Modal call could take the run past the budget cap (or has no known price)."""


# Lock-file packages the image leaves out: local test tools and Windows-only.
_NOT_IN_IMAGE = {"pytest", "iniconfig", "pluggy", "colorama"}


def function_specs(config) -> dict[str, dict]:
    m = config.get("modal", {})
    gpu = m.get("gpu", GPU_DEFAULT)
    t = int(m.get("timeout_s", TIMEOUT_DEFAULT))
    specs = {"download": {"gpu": None, "timeout": DOWNLOAD_TIMEOUT}}
    for stage in ("pilot", "data", "h1", "h2", "later", "later_split"):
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


def _progress(stage: str, timeout_s: float, checkpoint, clock, started: float):
    """The store's `after_append` hook: save rows regularly, stop a resumable stage in time."""
    last = started

    def after_append() -> None:
        nonlocal last
        now = clock()
        stop = stage in RESUMABLE and now - started >= timeout_s - STOP_MARGIN_S
        if checkpoint is not None and (stop or now - last >= CHECKPOINT_EVERY_S):
            last = now
            try:
                checkpoint()
            except Exception as exc:  # a failed save must not kill the run; the next one retries
                print(f"checkpoint failed, will retry: {type(exc).__name__}: {exc}")
        if stop:
            raise TimeUp(f"{stage} stopped after {now - started:.0f} s, before its {timeout_s:.0f} s limit; "
                         "rows are saved, run the same command again to continue")

    return after_append


def remote_run(stage: str, config_bytes: bytes, root: str | Path | None = None, checkpoint=None,
               clock=time.monotonic) -> dict:
    """Run one stage exactly like the CLI does, then zip the run folder with its sha256 manifest.

    Returns {"zip": bytes, "error": None | "<Type>: <message>"}. A failing stage (e.g. a main pilot
    check) still returns what it wrote, so its report reaches the researcher. `checkpoint` (on Modal:
    `volume.commit`) runs about every minute while rows are appended, so a killed call loses little.
    """
    import traceback

    from vibecheck import runner, setup, sync
    from vibecheck.config import load_config
    from vibecheck.store import Store

    started = clock()
    stage = one_stage(stage)
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.toml"
        cfg_path.write_bytes(config_bytes)  # same bytes -> same config sha256 as the local file
        config = load_config(cfg_path)
        root = Path(root) if root is not None else Path(config.get("store", {}).get("root", "results"))
        store = Store(root, config)
        store.after_append = _progress(stage, function_specs(config)[stage]["timeout"], checkpoint, clock, started)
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


def image_ignore(path: Path) -> bool:
    """Files left out of the image: bytecode only. Modal's default also drops the static .jsonl sets."""
    path = Path(path)
    return "__pycache__" in path.parts or path.suffix == ".pyc"


def finish_call(stage: str, blob: bytes, *, dist: str | Path, results: str | Path) -> dict:
    """Local side: keep the zip and unpack it with the hash check (usage is logged by `log_call`)."""
    from vibecheck import sync

    dist, results = Path(dist), Path(results)
    dist.mkdir(parents=True, exist_ok=True)
    tmp = dist / f"_incoming-{stage}.zip"
    tmp.write_bytes(blob)
    got = sync.unpack(tmp, results)  # raises before copying anything if a hash doesn't match
    zpath = dist / f"{got['run_id']}-{stage}.zip"
    tmp.replace(zpath)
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


# ---- budget guard ------------------------------------------------------------------------
def usd_per_hour(gpu: str | None, memory_gib: float, cores: float) -> float:
    if gpu is not None and gpu not in GPU_USD_PER_S:
        raise BudgetError(f"no price for GPU {gpu!r}; add it to GPU_USD_PER_S from modal.com/pricing first")
    gpu_s = GPU_USD_PER_S[gpu] if gpu else 0.0
    return 3600 * (gpu_s + memory_gib * MEM_USD_PER_GIB_S + cores * CPU_USD_PER_CORE_S)


def _kind(stage: str) -> str:
    return "cpu" if stage == "download" else "gpu"


def stage_rate(stage: str, gpu: str | None = GPU_DEFAULT) -> float:
    r = RESOURCES[_kind(stage)]
    return usd_per_hour(None if stage == "download" else gpu, memory_gib=r["memory"][1] / 1024, cores=r["cpu"][1])


def worst_case_usd(stage: str, specs: dict) -> float:
    spec = specs[stage]
    return spec["timeout"] / 3600 * stage_rate(stage, spec["gpu"])


def this_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _in_month(row: dict, month: str | None) -> bool:
    """Undated rows count in every month, a call across a month end in both: never too low."""
    if month is None or "start_utc" not in row:
        return True
    start = datetime.fromisoformat(row["start_utc"]).astimezone(timezone.utc)
    end = start + timedelta(seconds=row["seconds"])
    return month in {start.strftime("%Y-%m"), end.strftime("%Y-%m")}


def usd_spent(log: str | Path, month: str | None = None) -> float:
    """Sum of logged call costs, in one calendar month ("YYYY-MM", UTC) or in total. Rows without a
    cost are priced at the worst rate of their kind."""
    log = Path(log)
    if not log.exists():
        return 0.0
    total = 0.0
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not _in_month(r, month):
                continue
            total += r["usd"] if "usd" in r else r["seconds"] / 3600 * stage_rate(
                "download" if not r.get("gpu") else "pilot", r.get("gpu") or GPU_DEFAULT)
    return total


def budget_check(stage: str, specs: dict, log: str | Path, cap: float = BUDGET_USD,
                 month: str | None = None) -> dict:
    """Refuse a call unless (spent this month) + (this call running to its timeout) stays within the cap."""
    spent, worst = usd_spent(log, month or this_month()), worst_case_usd(stage, specs)
    if spent + worst > cap:
        raise BudgetError(f"{stage}: spent ${spent:.2f} + worst case ${worst:.2f} (timeout "
                          f"{specs[stage]['timeout']} s) > cap ${cap:.2f}. Not started")
    return {"spent": spent, "worst_case": worst, "cap": cap, "left_after_worst": cap - spent - worst}


def log_call(results: str | Path, *, run_id: str, stage: str, spec: dict, seconds: float,
             error: str | None = None) -> dict:
    """Append one call (also a failed or timed-out one) to results/modal_usage.jsonl with its cost."""
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    start = datetime.now(timezone.utc) - timedelta(seconds=seconds)
    row = {"run_id": run_id, "stage": stage, "gpu": spec["gpu"], "seconds": round(seconds, 1),
           "start_utc": start.isoformat(timespec="seconds"),
           "usd": round(seconds / 3600 * stage_rate(stage, spec["gpu"]), 4), "error": error}
    with open(results / "modal_usage.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row
