"""Modal app (T12): the plain-Python plan the Modal wrappers read. Needs no `modal` package.

Ticket tests 3-4: the local entrypoint runs exactly one stage per call; every function declares
a timeout; download runs without a GPU. Plus: the wrapper body calls the same `runner.run_stage`
as the plain runner, and the results come back hash-checked.
"""

import ast
import json
from pathlib import Path

import pytest

from vibecheck import modal_plan as plan
from vibecheck import runner, sync
from vibecheck.config import load_config

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "configs" / "config.main.toml"

DEV = """
[run]
run_id = "dev-modal"
mode = "dev"
frozen = false
seed = 1

[model]
id = "Qwen/Qwen3-1.7B"
dtype = "float16"
enable_thinking = false
"""


# ---- ticket test 4: timeouts and GPU ---------------------------------------------------
def test_every_function_declares_a_timeout_and_download_has_no_gpu():
    specs = plan.function_specs(load_config(MAIN))

    assert set(specs) == {"download", "pilot", "data", "h1", "h2", "h3", "later", "later_split"}
    assert all(isinstance(s["timeout"], int) and s["timeout"] > 0 for s in specs.values())
    assert specs["download"]["gpu"] is None and specs["download"]["timeout"] == 3600
    for stage in ("pilot", "data", "h1", "h2", "later", "later_split"):
        assert specs[stage] == {"gpu": "A100-80GB", "timeout": 3600}
    assert specs["h3"] == {"gpu": "A100-80GB", "timeout": 7200}


def test_timeouts_and_gpu_follow_the_config(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(DEV + '\n[modal]\ngpu = "H100"\ntimeout_s = 600\nh3_timeout_s = 900\n', encoding="utf-8")
    specs = plan.function_specs(load_config(p))
    assert specs["pilot"] == {"gpu": "H100", "timeout": 600}
    assert specs["h3"] == {"gpu": "H100", "timeout": 900}
    assert specs["download"] == {"gpu": None, "timeout": 3600}


def test_without_a_modal_section_the_spec_defaults_apply(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(DEV, encoding="utf-8")
    specs = plan.function_specs(load_config(p))
    assert specs["h1"] == {"gpu": "A100-80GB", "timeout": 3600}
    assert specs["h3"] == {"gpu": "A100-80GB", "timeout": 7200}


def test_the_modal_app_wires_each_function_to_its_own_spec_and_stage():
    """modal_app.py can't be imported without `modal`; read its source instead."""
    tree = ast.parse((ROOT / "modal_app.py").read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in plan.MODAL_STAGES:
            deco = [d for d in node.decorator_list if isinstance(d, ast.Call)
                    and ast.unparse(d.func) == "app.function"]
            assert len(deco) == 1, node.name
            spread = [ast.unparse(k.value) for k in deco[0].keywords if k.arg is None]
            named = {k.arg for k in deco[0].keywords if k.arg}
            assert f"SPECS[{node.name!r}]" in spread, node.name  # **SPECS['<name>']: gpu + timeout
            assert not named & {"gpu", "timeout"}, node.name  # never set by hand
            assert f"_run({node.name!r}" in ast.unparse(node), node.name
            found[node.name] = spread
    assert set(found) == set(plan.MODAL_STAGES)


# ---- ticket test 3: one stage per call -------------------------------------------------
@pytest.mark.parametrize("stage", ["download", "pilot", "data", "h1", "h2", "h3", "later", "later_split"])
def test_entrypoint_accepts_one_modal_stage(stage):
    assert plan.one_stage(stage) == stage


@pytest.mark.parametrize("bad, why", [
    ("pilot,data", "exactly one"), ("pilot data", "exactly one"), ("all", "unknown"), ("", "exactly one"),
    ("analysis", "locally"), ("fit_lens", "dev only"),
])
def test_entrypoint_refuses_anything_but_one_modal_stage(bad, why):
    with pytest.raises(ValueError, match=why):
        plan.one_stage(bad)


def test_remote_run_calls_the_runner_for_one_stage_and_returns_a_hash_checked_zip(tmp_path, monkeypatch,
                                                                                   offline_download):
    calls = []
    real = runner.run_stage
    monkeypatch.setattr(runner, "run_stage", lambda name, *a, **kw: calls.append(name) or real(name, *a, **kw))
    cfg = DEV.encode("utf-8")

    out = plan.remote_run("download", cfg, root=tmp_path / "volume")
    blob = out["zip"]

    assert calls == ["download"] and out["error"] is None  # the same stage function as the plain runner, once
    zpath = tmp_path / "back.zip"
    zpath.write_bytes(blob)
    got = sync.unpack(zpath, tmp_path / "local")
    assert got["run_id"] == "dev-modal"
    local = tmp_path / "local" / "dev-modal"
    assert (local / "download" / "manifest.json").exists() and sync.verify(local) == []
    # the config the remote saw is byte-identical to the local one (same sha256 in the metadata)
    meta = json.loads((local / "download" / "manifest.json.meta.json").read_text(encoding="utf-8"))
    import hashlib
    assert meta["config_sha256"] == hashlib.sha256(cfg).hexdigest()


def test_a_failing_stage_still_returns_what_it_wrote_and_the_error(tmp_path, monkeypatch):
    """Main pilot: a failed check saves the report, then raises. The report must still come back."""
    def failing(name, config, store, backend=None, lens=None):
        store.save_json(name, "report", {"passed": False})
        raise RuntimeError("P4 failed: margin 0.02 < 0.10")

    monkeypatch.setattr(runner, "run_stage", failing)
    out = plan.remote_run("download", DEV.encode("utf-8"), root=tmp_path / "volume")

    assert "P4 failed" in out["error"] and "RuntimeError" in out["error"]
    zpath = tmp_path / "back.zip"
    zpath.write_bytes(out["zip"])
    sync.unpack(zpath, tmp_path / "local")
    assert json.loads((tmp_path / "local" / "dev-modal" / "download" / "report.json").read_text())["passed"] is False


def test_remote_run_refuses_a_stage_that_does_not_run_on_modal(tmp_path):
    with pytest.raises(ValueError, match="locally"):
        plan.remote_run("analysis", DEV.encode("utf-8"), root=tmp_path)


def test_remote_run_uses_store_root_from_the_config_by_default(tmp_path, monkeypatch, offline_download):
    cfg = (DEV + f'\n[store]\nroot = "{(tmp_path / "vol").as_posix()}"\n').encode("utf-8")
    plan.remote_run("download", cfg)
    assert (tmp_path / "vol" / "dev-modal" / "download" / "manifest.json").exists()


# ---- image pins ------------------------------------------------------------------------
def test_image_pins_follow_the_lock_file_with_the_gpu_torch_build():
    pins = plan.image_pins((ROOT / "requirements-lock.txt").read_text(encoding="utf-8"))
    assert "torch==2.15.0" in pins  # +cpu dropped: the Linux PyPI wheel is the CUDA build
    for p in ("transformers==5.24.1", "accelerate==1.16.0", "huggingface_hub==2.5.0", "numpy==2.5.5",
              "safetensors==0.8.0"):
        assert p in pins
    names = {p.split("==")[0].lower() for p in pins}
    assert not names & {"pytest", "iniconfig", "pluggy", "colorama"}  # local test/Windows-only
    assert all("==" in p and "+" not in p for p in pins)


# ---- copy-back on the local side -------------------------------------------------------
def test_finish_call_saves_the_zip_and_unpacks_it_hash_checked(tmp_path, offline_download):
    blob = plan.remote_run("download", DEV.encode("utf-8"), root=tmp_path / "volume")["zip"]

    out = plan.finish_call("download", blob, dist=tmp_path / "dist", results=tmp_path / "results")

    assert (tmp_path / "dist" / "dev-modal-download.zip").read_bytes() == blob
    assert out["run_id"] == "dev-modal" and out["n_files"] >= 1
    assert sync.verify(tmp_path / "results" / "dev-modal") == []


def test_gpu_hours_used_sums_gpu_calls_only(tmp_path):
    log = tmp_path / "modal_usage.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in [
        {"stage": "download", "gpu": None, "seconds": 900},
        {"stage": "pilot", "gpu": "A100-80GB", "seconds": 1800},
        {"stage": "pilot", "gpu": "A100-80GB", "seconds": 1800},
    ]) + "\n", encoding="utf-8")
    assert plan.gpu_hours_used(log) == pytest.approx(1.0)
    assert plan.gpu_hours_used(tmp_path / "missing.jsonl") == 0.0


# ---- budget guard (researcher, 2026-12-09: never go past the $30 credit) -------------------
def test_hourly_price_of_a_gpu_function_counts_gpu_memory_and_cpu():
    # A100-80GB $0.000747/s + 32 GiB x $0.00000222/s + 4 cores x $0.0000131/s (pricing page, 2026-12-09)
    assert plan.usd_per_hour("A100-80GB", memory_gib=32, cores=4) == pytest.approx(
        3600 * (0.000747 + 32 * 0.00000222 + 4 * 0.0000131))
    assert plan.usd_per_hour(None, memory_gib=8, cores=4) == pytest.approx(3600 * (8 * 0.00000222 + 4 * 0.0000131))


def test_stage_rate_prices_each_function_at_its_hard_limits():
    """Modal bills max(request, use); the app caps cpu and memory, so the limit is the worst rate."""
    gpu, cpu = plan.RESOURCES["gpu"], plan.RESOURCES["cpu"]
    assert gpu["cpu"][1] == 4 and gpu["memory"][1] == 65536 and cpu["cpu"][1] == 4 and cpu["memory"][1] == 8192
    assert plan.stage_rate("pilot") == pytest.approx(plan.usd_per_hour("A100-80GB", memory_gib=64, cores=4))
    assert plan.stage_rate("download") == pytest.approx(plan.usd_per_hour(None, memory_gib=8, cores=4))
    assert all(plan.stage_rate(s) == plan.stage_rate("pilot") for s in ("data", "h1", "h2", "h3", "later", "later_split"))


def test_unknown_gpu_has_no_price_so_the_guard_refuses_it():
    with pytest.raises(plan.BudgetError, match="no price"):
        plan.usd_per_hour("H200", memory_gib=32, cores=4)


def test_worst_case_cost_is_the_full_timeout_at_the_hourly_price():
    specs = plan.function_specs(load_config(MAIN))
    assert plan.worst_case_usd("h3", specs) == pytest.approx(2 * plan.stage_rate("pilot"))
    assert plan.worst_case_usd("pilot", specs) == pytest.approx(plan.stage_rate("pilot"))
    # the whole main run, every stage hitting its timeout once, stays under the cap
    total = sum(plan.worst_case_usd(s, specs) for s in plan.MODAL_STAGES)
    assert total < plan.BUDGET_USD


def _log(tmp_path, rows):
    log = tmp_path / "modal_usage.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return log


def test_spent_sums_the_logged_cost_of_every_call(tmp_path):
    log = _log(tmp_path, [{"stage": "download", "gpu": None, "seconds": 243, "usd": 0.06},
                          {"stage": "pilot", "gpu": "A100-80GB", "seconds": 3600, "usd": 3.13}])
    assert plan.usd_spent(log) == pytest.approx(3.19)
    assert plan.usd_spent(tmp_path / "none.jsonl") == 0.0


def test_spent_prices_old_rows_without_a_cost_at_the_worst_rate(tmp_path):
    log = _log(tmp_path, [{"stage": "pilot", "gpu": "A100-80GB", "seconds": 1800}])
    assert plan.usd_spent(log) == pytest.approx(0.5 * plan.stage_rate("pilot"))


def test_budget_check_refuses_a_call_whose_worst_case_would_pass_the_cap(tmp_path):
    specs = plan.function_specs(load_config(MAIN))
    h3_worst = plan.worst_case_usd("h3", specs)
    log = _log(tmp_path, [{"stage": "x", "gpu": "A100-80GB", "seconds": 0, "usd": plan.BUDGET_USD - h3_worst + 0.01}])
    with pytest.raises(plan.BudgetError, match="h3"):
        plan.budget_check("h3", specs, log)
    plan.budget_check("download", specs, log)  # CPU call still fits


def test_budget_check_passes_and_reports_the_numbers_when_it_fits(tmp_path):
    specs = plan.function_specs(load_config(MAIN))
    got = plan.budget_check("pilot", specs, _log(tmp_path, []))
    assert got["spent"] == 0.0 and got["worst_case"] == pytest.approx(plan.worst_case_usd("pilot", specs))
    assert got["cap"] == plan.BUDGET_USD and got["left_after_worst"] == pytest.approx(plan.BUDGET_USD - got["worst_case"])


def test_the_cap_keeps_a_margin_below_the_30_dollar_credit():
    assert plan.BUDGET_USD == 29.0  # researcher, 2026-12-26 (Modal limit $30)


def test_log_call_records_cost_even_for_a_call_that_failed(tmp_path):
    specs = plan.function_specs(load_config(MAIN))
    plan.log_call(tmp_path, run_id="main-001", stage="pilot", spec=specs["pilot"], seconds=1800, error="FunctionTimeoutError")
    row = json.loads((tmp_path / "modal_usage.jsonl").read_text(encoding="utf-8"))
    assert row["error"] == "FunctionTimeoutError" and row["gpu"] == "A100-80GB"
    assert row["usd"] == pytest.approx(0.5 * plan.stage_rate("pilot"), abs=0.01)


# ---- bug 2026-12-10: the image shipped only .py files, so the pilot had no static data ----
def test_the_image_ships_the_static_data_files_but_no_bytecode():
    pkg = ROOT / "src" / "vibecheck"
    static = sorted((pkg / "datasets" / "static").glob("*.jsonl"))

    assert static and not any(plan.image_ignore(p) for p in static)
    assert not plan.image_ignore(pkg / "runner.py")
    assert plan.image_ignore(pkg / "__pycache__" / "runner.cpython-313.pyc")


def test_the_modal_app_adds_the_package_with_that_filter():
    tree = ast.parse((ROOT / "modal_app.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", None) == "add_local_python_source"]

    assert len(calls) == 1
    assert {k.arg: ast.unparse(k.value) for k in calls[0].keywords} == {"ignore": "plan.image_ignore"}


# ---- the cap is per calendar month (researcher, 2026-12-26: credit resets every month) ------
def test_spent_counts_only_calls_of_the_asked_month(tmp_path):
    log = _log(tmp_path, [
        {"stage": "pilot", "gpu": "A100-80GB", "seconds": 60, "usd": 5.0, "start_utc": "2026-12-30T10:00:00+00:00"},
        {"stage": "pilot", "gpu": "A100-80GB", "seconds": 60, "usd": 2.0, "start_utc": "2027-01-02T10:00:00+00:00"},
        {"stage": "h3", "gpu": "A100-80GB", "seconds": 7200, "usd": 6.0, "start_utc": "2026-12-31T23:30:00+00:00"},
        {"stage": "pilot", "gpu": "A100-80GB", "seconds": 60, "usd": 0.5},
    ])
    # a call across the month end counts in both months, an undated row in every month (never too low)
    assert plan.usd_spent(log, month="2026-12") == pytest.approx(5.0 + 6.0 + 0.5)
    assert plan.usd_spent(log, month="2027-01") == pytest.approx(2.0 + 6.0 + 0.5)
    assert plan.usd_spent(log) == pytest.approx(13.5)  # no month: everything


def test_budget_check_uses_this_month_only(tmp_path):
    specs = plan.function_specs(load_config(MAIN))
    log = _log(tmp_path, [{"stage": "h3", "gpu": "A100-80GB", "seconds": 60, "usd": 28.0,
                           "start_utc": "2026-12-28T10:00:00+00:00"}])
    with pytest.raises(plan.BudgetError):
        plan.budget_check("pilot", specs, log, month="2026-12")
    assert plan.budget_check("pilot", specs, log, month="2027-01")["spent"] == 0.0


def test_logged_calls_carry_their_start_time_and_count_this_month(tmp_path):
    specs = plan.function_specs(load_config(MAIN))
    row = plan.log_call(tmp_path, run_id="r", stage="pilot", spec=specs["pilot"], seconds=1800)
    assert row["start_utc"].endswith("+00:00")
    assert plan.usd_spent(tmp_path / "modal_usage.jsonl", month=plan.this_month()) == pytest.approx(row["usd"])


# ---- progress survives Modal's time limit -----------------------------------------------
class _Clock:
    t = 0.0

    def __call__(self):
        return self.t


def _rows_stage(clock, n, step):
    """A resumable stage: skips rows already on disk, like h3."""
    def stage(name, config, store, backend=None, lens=None):
        path = store.path(name, "outputs.jsonl")
        done = {r["i"] for r in store.read_jsonl(name, "outputs")} if path.exists() else set()
        for i in range(n):
            if i not in done:
                clock.t += step
                store.append_jsonl(name, "outputs", {"i": i})
        store.save_json(name, "report", {"n": n})
    return stage


def _fake_model(monkeypatch):
    from vibecheck import setup
    monkeypatch.setattr(setup, "needs", lambda stage: (False, False))


def test_rows_are_saved_to_the_volume_while_the_stage_runs(tmp_path, monkeypatch):
    clock, seen = _Clock(), []
    _fake_model(monkeypatch)
    monkeypatch.setattr(runner, "run_stage", _rows_stage(clock, n=10, step=30))
    out_file = tmp_path / "vol" / "dev-modal" / "h3" / "outputs.jsonl"

    out = plan.remote_run("h3", DEV.encode("utf-8"), root=tmp_path / "vol", clock=clock,
                          checkpoint=lambda: seen.append(len(out_file.read_bytes().splitlines())))

    assert out["error"] is None
    assert seen == [2, 4, 6, 8, 10]  # every 60 s, not after every row


def test_a_failed_save_does_not_kill_the_run_and_is_tried_again(tmp_path, monkeypatch):
    clock, tries = _Clock(), []
    _fake_model(monkeypatch)
    monkeypatch.setattr(runner, "run_stage", _rows_stage(clock, n=4, step=60))

    def flaky():
        tries.append(1)
        if len(tries) == 1:
            raise OSError("volume busy")

    assert plan.remote_run("h3", DEV.encode("utf-8"), root=tmp_path / "vol", clock=clock, checkpoint=flaky)["error"] is None
    assert len(tries) == 4


def test_h3_stops_itself_before_the_time_limit_and_the_next_call_continues(tmp_path, monkeypatch):
    clock, saves = _Clock(), []
    _fake_model(monkeypatch)
    monkeypatch.setattr(runner, "run_stage", _rows_stage(clock, n=100, step=100))
    kw = {"root": tmp_path / "vol", "clock": clock, "checkpoint": lambda: saves.append(clock.t)}

    first = plan.remote_run("h3", DEV.encode("utf-8"), **kw)

    limit = plan.H3_TIMEOUT_DEFAULT - plan.STOP_MARGIN_S
    assert first["error"].startswith("TimeUp") and limit <= clock.t < plan.H3_TIMEOUT_DEFAULT
    assert saves[-1] == clock.t  # the last rows are saved before it stops
    got = plan.finish_call("h3", first["zip"], dist=tmp_path / "dist", results=tmp_path / "results")
    rows = (Path(got["dest"]) / "h3" / "outputs.jsonl").read_text(encoding="utf-8").splitlines()
    assert 0 < len(rows) < 100

    second = plan.remote_run("h3", DEV.encode("utf-8"), **kw)

    assert second["error"] is None
    got = plan.finish_call("h3", second["zip"], dist=tmp_path / "dist", results=tmp_path / "results")
    rows = (Path(got["dest"]) / "h3" / "outputs.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(r)["i"] for r in rows] == list(range(100))  # nothing lost, nothing twice


def test_only_the_resumable_stage_stops_itself(tmp_path, monkeypatch):
    """data rewrites its files from the start, so stopping it early would only waste the call."""
    clock = _Clock()
    _fake_model(monkeypatch)
    monkeypatch.setattr(runner, "run_stage", _rows_stage(clock, n=100, step=100))
    assert plan.remote_run("data", DEV.encode("utf-8"), root=tmp_path / "vol", clock=clock)["error"] is None


def test_the_modal_wrapper_hands_the_volume_commit_to_the_run():
    src = (ROOT / "modal_app.py").read_text(encoding="utf-8")
    assert "checkpoint=volume.commit" in src
