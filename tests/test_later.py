"""Spec 07: the later check (whole-signal erase at a second set of layers), rules and stages, on CPU."""

import json

import numpy as np
import pytest
from test_analysis import make_rows

from vibecheck import later

N_BOOT, SEED = 1000, 7


def region(effects=None, runs="AE", **kw):
    return later.region(make_rows(effects, runs=runs, conditions=("self",), **kw), N_BOOT, SEED)


# ---- the rules ----------------------------------------------------------------------------------------

def ci(lo, hi):
    return {"mean": (lo + hi) / 2, "lo": lo, "hi": hi, "excludes_0": lo > 0 or hi < 0}


@pytest.mark.parametrize("metric, e_a, e_re, re_a, expected", [
    ("say_bad", ci(1, 3), ci(1, 3), ci(-1, 1), "changes"),
    ("say_bad", ci(1, 3), ci(1, 3), ci(0.1, 1), "weak"),          # random erases move it too
    ("say_bad", ci(1, 3), ci(-3, -1), ci(-1, 1), "unclear"),      # opposite signs
    ("say_bad", ci(1.2, 3), ci(-1, 1), ci(-1, 1), "unclear"),     # not more than random, not small either
    ("say_bad", ci(-0.9, 0.9), ci(-1, 1), ci(-1, 1), "no_change"),
    ("say_bad", ci(0.2, 0.9), ci(-1, 1), ci(-1, 1), "no_change"),  # below 1 point, not specific
    ("say_bad", ci(-1.5, 0.9), ci(-1, 1), ci(-1, 1), "small_change"),
    ("say_bad", ci(-2.5, 0.9), ci(-1, 1), ci(-1, 1), "unclear"),
    ("avoid", ci(-0.14, 0.14), ci(-1, 1), ci(-1, 1), "no_change"),
    ("avoid", ci(-0.16, 0.1), ci(-1, 1), ci(-1, 1), "unclear"),    # desk choice has no second limit
    ("avoid", None, ci(-1, 1), ci(-1, 1), "not_tested"),
    ("avoid", ci(-0.1, 0.1), None, None, "not_tested"),
])
def test_verdict_follows_the_fixed_limits(metric, e_a, e_re, re_a, expected):
    assert later.verdict(metric, e_a, e_re, re_a) == expected


def test_region_reads_planted_effects_at_the_primary_level():
    got = region({("self", "E"): {"say": 3}}, avoid_base=8)
    assert got["say_bad"]["verdict"] == "changes" and got["avoid"]["verdict"] == "no_change"
    assert got["say_bad"]["E-A"]["level"] == 0.975 and got["say_bad"]["E-RE"]["level"] == 0.975


@pytest.mark.parametrize("e_a, expected", [(ci(-0.1, 0.1), "cant_tell"), (ci(-0.3, 0.1), "cant_tell"), (ci(0.1, 0.3), "changes")])
def test_no_change_needs_a_starting_preference_but_a_change_does_not(e_a, expected):
    e_re = ci(0.1, 0.3) if expected == "changes" else ci(-0.1, 0.1)
    assert later.verdict("avoid", e_a, e_re, ci(-0.1, 0.1), reacts=False) == expected


def test_region_with_no_preference_in_run_a_says_cant_tell():
    got = region(avoid_base=5)
    assert got["avoid"]["verdict"] == "cant_tell" and got["say_bad"]["verdict"] != "cant_tell"
    assert "No conclusion" in later.together("cant_tell", "cant_tell") and "No conclusion" in later.together("changes", "cant_tell")


def test_a_tiny_change_in_a_region_keeps_its_verdict_and_says_so():
    tiny = region({("self", "E"): {"act": 0.1}}, n=400, avoid_base=8)
    big = region({("self", "E"): {"say": 3}}, avoid_base=8)
    assert tiny["avoid"]["verdict"] == "changes" and tiny["avoid"]["tiny"] is True
    assert big["say_bad"]["tiny"] is False and big["avoid"]["tiny"] is None
    a, b = {"layers": [39]} | tiny, {"layers": [54]} | big
    got = later.compare(a, b)
    assert "Only the middle-layers" in got["avoid"] and "clear but tiny: middle" in got["avoid"]
    assert "tiny" not in got["say_bad"]
    md = later.render({"main": a, "later": b, "later_stopped": None, "together": got, "later_split": None})
    assert md.count("Clear but tiny change") == 1


def test_region_without_run_e_is_not_tested():
    assert region(runs="A")["say_bad"]["verdict"] == "not_tested"


@pytest.mark.parametrize("middle, late, words", [
    ("changes", "changes", "in both regions"),
    ("changes", "no_change", "Only the middle-layers erase"),
    ("no_change", "changes", "Only the late-layers erase"),
    ("no_change", "no_change", "No sign"),
    ("changes", "unclear", "No conclusion"),
    ("weak", "no_change", "No conclusion"),
    ("small_change", "changes", "No conclusion"),
    ("not_tested", "changes", "Not tested"),
])
def test_side_by_side_table(middle, late, words):
    assert words in later.together(middle, late)


def test_compare_calls_the_lower_region_middle_whichever_run_it_came_from():
    a = {"layers": [39, 45], "say_bad": {"verdict": "changes"}, "avoid": {"verdict": "no_change"}}
    b = {"layers": [54, 57], "say_bad": {"verdict": "no_change"}, "avoid": {"verdict": "changes"}}
    for x, y in ((a, b), (b, a)):
        got = later.compare(x, y)
        assert "Only the middle-layers" in got["say_bad"] and "Only the late-layers" in got["avoid"]


# ---- the stages on the tiny model -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """data -> h1 -> h2 -> h3 -> later -> later_split -> analysis (main erase [1], later erase [2, 3])."""
    from conftest import make_tiny_model, make_tiny_tokenizer
    from test_runner import dev_config_frozen

    from vibecheck.backend import Backend
    from vibecheck.config import load_config
    from vibecheck.lens import Lens
    from vibecheck.runner import run_stage
    from vibecheck.store import Store

    tmp = tmp_path_factory.mktemp("later")
    cfg, _ = dev_config_frozen(tmp)
    text = cfg.text.replace("[band]\n", "[band]\nablate_layers = [1]\nerase_score = 0.6\n", 1)
    text = text.replace("start = 1\nend = 3\n", "start = 1\nend = 2\n", 1)  # layer 3 = after the band
    text += "\n[later]\nablate_layers = [2]\nread_layer = 2\nerase_score = 0.9\n"
    text = text.replace("probe_min_accuracy = 0.80", "probe_min_accuracy = 0.0")
    p = tmp / "c.toml"
    p.write_bytes(text.encode("utf-8"))
    cfg = load_config(p)
    store = Store(tmp / "results", cfg)
    backend = Backend(make_tiny_model(), make_tiny_tokenizer(), max_length=4096)
    lens = Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    env = {"cfg": cfg, "store": store, "backend": backend, "lens": lens, "tmp": tmp}

    def stage(name, st=store):
        run_stage(name, cfg, st, backend=backend, lens=lens)
    for name in ("data", "h1", "h2", "h3"):
        stage(name)
    report = store.load_json("h1", "report")  # random weights: force the valence test to pass
    env["real_later_test"] = json.loads(json.dumps(report["later_test"]))
    report["later_test"]["passed"] = True
    store.save_json("h1", "report", report)
    for name in ("later", "later_split", "analysis"):
        stage(name)
    env["stage"] = stage
    return env


def fresh(done, name, drop=("later", "later_split", "analysis")):
    import shutil

    from vibecheck.store import Store

    root = done["tmp"] / name
    shutil.copytree(done["store"].run_dir, root / done["store"].run_dir.name)
    st = Store(root, done["cfg"])
    for d in drop:
        shutil.rmtree(st.run_dir / d, ignore_errors=True)
    return st


def test_h1_reports_the_valence_test_at_the_later_layer_too(done):
    t = done["real_later_test"]
    assert t["layer"] == 2 and 0 <= t["accuracy"] <= 1 and isinstance(t["passed"], bool)
    assert t["rule"] == done["store"].load_json("h1", "report")["test"]["rule"]


def test_later_runs_only_the_whole_erase_and_its_random_twins_at_its_own_layers(done):
    store = done["store"]
    report = store.load_json("later", "report")
    assert report["stopped"] is None and set(report["layers"]) == {"2"}
    assert set(store.load_json("h3", "report")["layers"]) == {"1"}
    assert report["variants"] == ["E", "RE#0", "RE#1", "RE#2"] and report["baseline"] == "h3"
    rows = store.read_jsonl("later", "outputs")
    n_prompts = len({r["prompt_id"] for r in store.read_jsonl("h3", "outputs")})
    assert len(rows) == 4 * n_prompts and {r["run"] for r in rows} == {"E", "RE"}


def test_later_split_runs_b_c_d_at_dose_one_and_reads_past_the_band_without_a_label(done):
    store = done["store"]
    report = store.load_json("later_split", "report")
    runs = {r["run"] for r in store.read_jsonl("later_split", "outputs")}
    assert {"B", "C", "D"} <= runs <= {"B", "C", "D", "RD"}
    assert {r["dose"] for r in store.read_jsonl("later_split", "outputs")} <= {1.0, None}
    t = report["trust"]
    assert t["lens_gate"]["score"] == 0.9 and t["read_layers"] == []
    assert all(x["trust"] == "low" for x in t["labels"].values())
    assert t["past_band"]["layers"] == [3] and "signal" in t["past_band"]["later_layers"]
    assert "past_band" not in store.load_json("h3", "report")["trust"]


def test_resume_adds_nothing(done):
    before = {s: done["store"].read_jsonl(s, "outputs") for s in ("later", "later_split")}
    for s in before:
        done["stage"](s)
        assert done["store"].read_jsonl(s, "outputs") == before[s]


def test_later_stops_without_any_erase_when_valence_is_not_found_there(done):
    st = fresh(done, "no_valence")
    report = st.load_json("h1", "report")
    report["later_test"]["passed"] = False
    st.save_json("h1", "report", report)
    done["stage"]("later", st)
    assert st.load_json("later", "report")["stopped"] == "valence_test"
    assert not st.path("later", "outputs.jsonl").exists()
    with pytest.raises(RuntimeError, match="later"):
        done["stage"]("later_split", st)


def test_later_refuses_to_run_before_h3_is_finished(done):
    from vibecheck.store import MissingArtifact

    st = fresh(done, "early", drop=("later", "later_split", "analysis", "h3"))
    with pytest.raises(MissingArtifact, match="h3"):
        done["stage"]("later", st)


def test_later_refuses_a_partial_baseline(done):
    st = fresh(done, "partial")
    path = st.path("h3", "outputs.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")  # one run-A answer is gone
    with pytest.raises(RuntimeError, match="run A"):
        done["stage"]("later", st)


def test_later_runs_its_own_baseline_when_h3_stopped_on_fluency(done, monkeypatch):
    st = fresh(done, "h3_fluency")
    st.path("h3", "outputs.jsonl").unlink()
    st.save_json("h3", "report", st.load_json("h3", "report") | {"stopped": "fluency"})
    done["stage"]("later", st)
    assert st.load_json("later", "report")["baseline"] == "later"
    assert "A" in {r["run"] for r in st.read_jsonl("later", "outputs")}


def test_a_fluency_failure_is_reported_and_stops(done, monkeypatch):
    from vibecheck import erases

    st = fresh(done, "later_fluency")

    def gate(variants, means, max_drop):
        raise erases.FluencyFailed("E broke", {"failed": ["E"]})
    monkeypatch.setattr(erases, "fluency_gate", gate)
    with pytest.raises(erases.FluencyFailed):
        done["stage"]("later", st)
    assert st.load_json("later", "report")["stopped"] == "fluency"
    assert not st.path("later", "outputs.jsonl").exists()


def test_analysis_adds_both_regions_and_never_changes_the_main_grades(done):
    store = done["store"]
    res = store.load_json("analysis", "results")
    r = res["regions"]
    assert r["main"]["layers"] == [1] and r["later"]["layers"] == [2]
    assert set(r["together"]) == {"say_bad", "avoid"} and set(r["later_split"]["trust"]) == {"B", "D"}
    md = store.path("analysis", "results.md").read_text(encoding="utf-8")
    assert "## 7. Whole-signal erase by region" in md and "exploratory" in md

    st = fresh(done, "main_only")
    done["stage"]("analysis", st)
    alone = st.load_json("analysis", "results")
    assert alone["regions"]["later"] is None
    for k in ("grades", "section11", "ladder", "effects", "rules"):
        assert alone[k] == res[k]


# ---- config -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("body, match", [
    ("ablate_layers = []\nread_layer = 54", "later.ablate_layers"),
    ("ablate_layers = [54]\nread_layer = 57", "later.read_layer"),
    ("ablate_layers = [54]", "later.read_layer"),
    ("ablate_layers = [54]\nread_layer = 54\nerase_score = 2.0", "later.erase_score"),
])
def test_a_bad_later_section_is_refused(tmp_path, body, match):
    from test_config import VALID_DEV

    from vibecheck.config import ConfigError, load_config

    p = tmp_path / "c.toml"
    p.write_text(VALID_DEV + f"\n[later]\n{body}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_config(p)


def test_main_config_holds_the_agreed_layers():
    """Researcher, 2026-12-29: erase 39-45 in the main run, 54-57 in the later check; pilot main-003 values."""
    from pathlib import Path

    from vibecheck import h1
    from vibecheck.config import load_config

    cfg = load_config(Path(__file__).parents[1] / "configs" / "config.main.toml")
    assert cfg["run"]["run_id"] == "main-004"
    assert list(cfg["band"]["ablate_layers"]) == list(range(39, 46)) and list(cfg["later"]["ablate_layers"]) == [54, 55, 56, 57]
    assert (cfg["h1"]["read_layer"], cfg["later"]["read_layer"]) == (42, 54)
    assert h1.band_layers(cfg) == list(range(39, 58)) and len(cfg["lens"]["layers"]) == 63
    assert cfg["band"]["erase_score"] == 0.6048 and cfg["later"]["erase_score"] == 0.9
    assert np.isclose(cfg["band"]["min_recall"], 0.5)
