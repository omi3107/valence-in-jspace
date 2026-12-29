"""Modal app for the main run (T12, spec 01 "Modal app"). Private: code reaches Modal only via this image.

One stage per call, from 08-code/:

    modal run modal_app.py --stage download
    modal run modal_app.py --stage pilot

Each call runs the stage on Modal (download on CPU, the rest on the GPU from `[modal]` in the
config), then copies the run folder back into `results/<run_id>/` with every sha256 checked and
appends the call's cost to `results/modal_usage.jsonl`. Before a call it refuses
to start if (spent this month) + (this call running to its timeout) > `plan.BUDGET_USD` ($29). `analysis` runs locally, never here.
All logic lives in `vibecheck.modal_plan` (tested on CPU without `modal`); these wrappers stay thin.
The HF token comes only from the Modal secret `huggingface-secret` (HF_TOKEN env var).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent  # 08-code locally, /root in the container
sys.path.insert(0, str(HERE / "src"))  # local import of the package; in the container it is at /root

from vibecheck import modal_plan as plan  # noqa: E402
from vibecheck.config import load_config  # noqa: E402

HF_SECRET = "huggingface-secret"  # researcher created it under this name (spec 01 says `huggingface`)
MAIN_CONFIG = HERE / "configs" / "config.main.toml"
LOCK = HERE / "requirements-lock.txt"
SPECS = plan.function_specs(load_config(MAIN_CONFIG))

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(*plan.image_pins(LOCK.read_text(encoding="utf-8")))
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(LOCK, "/root/requirements-lock.txt")
    .add_local_dir(HERE / "configs", "/root/configs")
    .add_local_python_source("vibecheck", ignore=plan.image_ignore)
)
volume = modal.Volume.from_name("model-cache", create_if_missing=True)
app = modal.App("vibecheck", image=image)
COMMON = {"volumes": {"/cache": volume}, "secrets": [modal.Secret.from_name(HF_SECRET)]}
GPU_EXTRA = plan.RESOURCES["gpu"]  # (request, limit): hard caps, so the price per hour is bounded
CPU_EXTRA = plan.RESOURCES["cpu"]


def _run(stage: str, config_bytes: bytes) -> dict:
    try:
        return plan.remote_run(stage, config_bytes, checkpoint=volume.commit)
    finally:
        volume.commit()  # results (and HF cache) persist even when the stage fails


@app.function(**COMMON, **CPU_EXTRA, **SPECS["download"])
def download(config_bytes: bytes) -> dict:
    return _run("download", config_bytes)


@app.function(**COMMON, **GPU_EXTRA, **SPECS["pilot"])
def pilot(config_bytes: bytes) -> dict:
    return _run("pilot", config_bytes)


@app.function(**COMMON, **GPU_EXTRA, **SPECS["data"])
def data(config_bytes: bytes) -> dict:
    return _run("data", config_bytes)


@app.function(**COMMON, **GPU_EXTRA, **SPECS["h1"])
def h1(config_bytes: bytes) -> dict:
    return _run("h1", config_bytes)


@app.function(**COMMON, **GPU_EXTRA, **SPECS["h2"])
def h2(config_bytes: bytes) -> dict:
    return _run("h2", config_bytes)


@app.function(**COMMON, **GPU_EXTRA, **SPECS["h3"])
def h3(config_bytes: bytes) -> dict:
    return _run("h3", config_bytes)


@app.function(**COMMON, **GPU_EXTRA, **SPECS["later"])
def later(config_bytes: bytes) -> dict:
    return _run("later", config_bytes)


@app.function(**COMMON, **GPU_EXTRA, **SPECS["later_split"])
def later_split(config_bytes: bytes) -> dict:
    return _run("later_split", config_bytes)


FUNCTIONS = {"download": download, "pilot": pilot, "data": data, "h1": h1, "h2": h2, "h3": h3,
             "later": later, "later_split": later_split}


@app.local_entrypoint()
def main(stage: str, config: str = "configs/config.main.toml") -> None:
    stage = plan.one_stage(stage)
    cfg_path = Path(config)
    if plan.function_specs(load_config(cfg_path)) != SPECS:
        raise SystemExit(f"{cfg_path}: [modal] differs from {MAIN_CONFIG.name}, which set the declared timeouts")
    results = HERE / "results"
    log = results / "modal_usage.jsonl"
    b = plan.budget_check(stage, SPECS, log)  # raises BudgetError before anything starts
    print(f"budget: spent this month ${b['spent']:.2f}, this call at most ${b['worst_case']:.2f}, "
          f"cap ${b['cap']:.2f} -> at least ${b['left_after_worst']:.2f} left")
    run_id = load_config(cfg_path)["run"]["run_id"]
    t0, error = time.time(), "local: call did not return"
    try:
        out = FUNCTIONS[stage].remote(cfg_path.read_bytes())
        error = out["error"]
    finally:  # log the cost of every call, also a timeout or crash
        seconds = time.time() - t0
        row = plan.log_call(results, run_id=run_id, stage=stage, spec=SPECS[stage], seconds=seconds, error=error)
        print(f"{stage}: {seconds:.0f} s wall, cost at most ${row['usd']:.2f}; "
              f"spent this month ${plan.usd_spent(log, plan.this_month()):.2f} of cap ${plan.BUDGET_USD:.2f}")
    got = plan.finish_call(stage, out["zip"], dist=HERE / "dist", results=results)
    print(f"{got['n_files']} files, sha256 ok, in {got['dest']}")
    if out["error"]:
        raise SystemExit(f"{stage} FAILED on Modal: {out['error']} (files written so far were copied back)")
