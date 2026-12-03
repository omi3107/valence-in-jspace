"""Notebook glue for the Colab dev run (T11): run one stage, time it, zip the run folder for copy-back.

End to end on CPU: download -> fit_lens -> pilot with the tiny model, a fake fitter and a fake hub,
then the zip is unpacked into a 'project' folder and every hash must match (ticket test 3).
"""

from vibecheck import sync
from vibecheck.config import load_config
from vibecheck.devrun import DevRun
from vibecheck.store import Store

from test_fit_lens import DEV, fake_fitter


def make(tmp_path, backend, monkeypatch):
    monkeypatch.setattr("vibecheck.stages.fit_lens.jlens_fitter", fake_fitter())
    p = tmp_path / "dev.toml"
    p.write_text(DEV + "\n[band]\nmin_recall = 0.5\n\n[pilot]\nmin_hook_agreement = 0.8\nmin_hook_margin = 0.1\nmin_swap_success = 0.1\n",
                 encoding="utf-8")
    cfg = load_config(p)
    return DevRun(cfg, Store(tmp_path / "runtime" / "results", cfg), outbox=tmp_path / "outbox", backend=backend)


def test_each_stage_is_timed_zipped_and_lands_in_the_project_with_matching_hashes(
        tmp_path, backend, monkeypatch, offline_download):
    run = make(tmp_path, backend, monkeypatch)

    done = [run.stage(s) for s in ("download", "fit_lens", "pilot")]

    assert [d["stage"] for d in done] == ["download", "fit_lens", "pilot"]
    assert all(d["seconds"] >= 0 for d in done)
    got = sync.unpack(done[-1]["zip"], tmp_path / "project" / "results")
    dest = tmp_path / "project" / "results" / "dev-fit"
    for stage, f in (("download", "manifest.json"), ("fit_lens", "report.json"), ("pilot", "report.json")):
        assert (dest / stage / f).exists(), stage
    assert sync.verify(dest) == [] and got["n_files"] > 0
    timings = run.store.read_jsonl("devrun", "timings")
    assert [t["stage"] for t in timings] == ["download", "fit_lens", "pilot"]


def test_the_lens_is_built_after_fit_lens_not_before(tmp_path, backend, monkeypatch, offline_download):
    run = make(tmp_path, backend, monkeypatch)
    run.stage("download")
    run.stage("fit_lens")

    run.stage("pilot")

    assert run.lens is not None and run.lens.path == run.store.path("fit_lens", "jacobian_lens.pt")


def test_fit_probe_times_a_few_prompts_and_estimates_the_full_fit(tmp_path, backend, monkeypatch):
    run = make(tmp_path, backend, monkeypatch)

    probe = run.probe_fit(n_prompts=2)

    assert probe["n_prompts"] == 2 and probe["full_n_prompts"] == 3
    assert probe["estimated_full_seconds"] == round(probe["seconds"] / 2 * 3, 1)
    assert not run.store.path("fit_lens", "report.json").exists()  # a probe is not the stage
