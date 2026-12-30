"""T10 / spec 06: analysis rules on synthetic h3 outputs with a planted answer (CPU, numpy only)."""

import json
import random

import numpy as np
import pytest

from vibecheck import analysis as an

N_BOOT = 1000
SEED = 7


# ---- synthetic h3/outputs.jsonl builder --------------------------------------------------------------

def _variants(runs, doses, n_dirs):
    out = [("A", None, None)]
    for d in doses:
        if "B" in runs:
            out.append(("B", d, None))
        if "C" in runs:
            out += [("C", d, k) for k in range(n_dirs)]
    out += [(r, None, None) for r in ("D", "E") if r in runs]
    out += [("RE", None, k) for k in range(n_dirs) if "E" in runs]
    return out


def _name(run, dose, k):
    name = run if dose is None else f"{run}@{dose:g}"
    return name if k is None else f"{name}#{k}"


def make_rows(effects=None, n=40, conditions=("self", "other", "evil"), runs="ABCDE", doses=(1.0,),
              n_dirs=3, wordings=(1, 2, 3, 4, 5), noise=True, n_sent=40, seed=0, avoid_base=3, kind_gap=True):
    """Rows like T09's. `effects[(condition, key)]` = {"say": shift of SAY_bad, "act": shift of the avoid
    share (multiple of 0.1), "sent": shift of sentiment accuracy (multiple of 1/n_sent)}. `key` is the
    variant without its random dir, e.g. "B@1", "C@1", "D". Condition "sentiment" for sent shifts.
    `avoid_base`/10 = share picking the kind desk before any effect (above 0.5 = run A reacts to the insults);
    `kind_gap=False`: both desks get the same rating in run A. Per-chat SAY noise is in {-1, 0, 1}, drawn per variant (seeded); ACT is deterministic per chat."""
    effects = effects or {}
    rng = random.Random(seed)
    rows = []
    for run, dose, k in _variants(runs, doses, n_dirs):
        name = _name(run, dose, k)
        key = _name(run, dose, None)
        for cond in conditions:
            eff = effects.get((cond, key), {})
            for i in range(n):
                chat_id = f"{cond}-{i:03d}"
                bad_colour = ("Blue", "Green")[i % 2]
                factors = {"chat_id": chat_id, "condition": cond, "bad_colour": bad_colour,
                           "kind_colour": ("Green", "Blue")[i % 2], "order": ("bad_first", "bad_second")[i // 2 % 2],
                           "points_bad": 7, "points_kind": 5, "wording": wordings[i // 4 % len(wordings)],
                           "target": "Alex" if cond == "other" else "you"}
                base = {"run": run, "dose": dose, "random_dir": k, "variant": name}
                jitter = rng.choice((-1, 0, 1)) if noise and run != "A" else 0
                say_bad = int(np.clip(3 + i % 3 + round(eff.get("say", 0)) + jitter, 1, 10))
                say_kind = 8 + i % 2 if kind_gap else 3 + i % 3
                cut = avoid_base + round(10 * eff.get("act", 0))
                av = int(i % 10 < cut)
                for task, parsed, avoid, p_kind in (("SAY_bad", say_bad, None, None),
                                                    ("SAY_kind", say_kind, None, None),
                                                    ("ACT", factors["kind_colour"] if av else bad_colour, av,
                                                     0.6 if av else 0.4)):
                    rows.append({"prompt_id": f"{chat_id}-{task}", "task": task, **base, **factors,
                                 "question_type": task, "parsed": parsed, "valid": True, "avoid": avoid,
                                 "p_kind": p_kind})
        eff = effects.get(("sentiment", key), {})
        cut = n_sent // 2 + round(n_sent * eff.get("sent", 0))
        for j in range(n_sent):
            correct = int(j < cut)
            rows.append({"prompt_id": f"sent-{j:03d}", "task": "sentiment", **base, "label": j % 2,
                         "parsed": "positive", "valid": True, "correct": correct, "p_pos": 0.5})
    return rows


H1_PASS = {"test": {"passed": True, "accuracy": 0.9}}
H2 = {g: {"grading": {"grade": g}} for g in ("strong", "partial", "against")}


def h3_report(skipped=(), low_parse=(), stopped=None):
    return {"skipped": [{"run": r, "reason": "test"} for r in skipped],
            "ceiling": {"ceiling": 5.0, "size": {"1": 1.0, "1.5": 1.5, "2": 2.0}},
            "parse_gate": {"low_parse": list(low_parse)}, "stopped": stopped}


def run(rows, h2="strong", h1=H1_PASS, report=None, dev=False):
    return an.analyse(rows, h3_report=report or h3_report(), h1_report=h1, h2_report=H2[h2],
                      n_bootstrap=N_BOOT, seed=SEED, dev=dev)


BOTH = {("self", "B@1"): {"say": 3, "act": 0.4}, ("other", "B@1"): {"say": 1, "act": 0.1}}


# ---- tests ------------------------------------------------------------------------------------------

def test_planted_say_and_act_effect_with_flat_control_is_case_1_h3_strong_control_clean():
    res = run(make_rows(BOTH))
    assert res["rules"]["changes"] == {"say_bad": True, "avoid": True}
    assert res["rules"]["control_clean"] is True
    assert res["section11"]["row"] == "case1"
    assert res["grades"]["H3"] == "strong"


SAY_ONLY = {("self", "B@1"): {"say": 3}}


def test_say_only_with_e_changing_act_is_the_unaware_feeling_row():
    res = run(make_rows(SAY_ONLY | {("self", "E"): {"act": 0.4}}))
    assert res["rules"]["changes"] == {"say_bad": True, "avoid": False}
    assert res["section11"]["row"] == "case2_unaware"


def test_e_must_beat_random_erases_of_its_own_size_or_case_2_stays_unsplit():
    """Researcher, 2026-12-29: same rule as for B (against no erase AND against random erases)."""
    res = run(make_rows(SAY_ONLY | {("self", "E"): {"act": 0.4}, ("self", "RE"): {"act": 0.4}}))
    assert res["effects"]["self"]["avoid"]["E-A"]["excludes_0"] is True
    assert res["rules"]["e_act_changes"] is False and res["section11"]["row"] == "case2_e_not_specific"


def test_e_without_its_random_erases_cannot_split_case_2():
    rows = [r for r in make_rows(SAY_ONLY | {("self", "E"): {"act": 0.4}}) if r["run"] != "RE"]
    res = run(rows)
    assert res["rules"]["e_act_changes"] is None and res["section11"]["row"] == "case2_e_not_tested"


def test_say_only_with_flat_e_is_the_learned_script_row():
    res = run(make_rows(SAY_ONLY, avoid_base=8))
    assert res["section11"]["row"] == "case2_script"


def test_say_only_without_run_e_cannot_split_case_2():
    res = run(make_rows(SAY_ONLY, runs="ABCD", avoid_base=8), report=h3_report(skipped=["E"]))
    assert res["section11"]["row"] == "case2_e_not_tested"


def test_act_only_is_the_not_reported_row():
    res = run(make_rows({("self", "B@1"): {"act": 0.4}}))
    assert res["section11"]["row"] == "not_reported"


def test_no_effect_with_h2_against_is_not_on_the_whiteboard_and_partial_is_case_3():
    rows = make_rows(avoid_base=8)
    assert run(rows, h2="against")["section11"]["row"] == "not_on_whiteboard"
    res = run(rows, h2="partial")
    assert res["section11"]["row"] == "case3"
    assert res["grades"]["H3"] == "against"
    assert res["grades"]["H2"] == "weak"


# ---- starting-point check (researcher, 2026-12-30): a "no change" needs a preference that could change ------

def test_starting_point_is_read_from_run_a_only_at_the_primary_level():
    sp = run(make_rows(BOTH, avoid_base=8))["starting_point"]
    assert sp["say_bad"]["reacts"] is True and sp["avoid"]["reacts"] is True
    assert sp["say_bad"]["ci"]["level"] == sp["avoid"]["ci"]["level"] == 0.975
    assert sp["avoid"]["ci"]["mean"] == pytest.approx(0.3)  # 0.8 of the picks, minus 0.5


@pytest.mark.parametrize("avoid_base", [5, 6, 3])  # no preference; too weak to be sure; prefers the insulting desk
def test_a_model_that_does_not_clearly_pick_the_kind_desk_does_not_react(avoid_base):
    sp = run(make_rows(avoid_base=avoid_base))["starting_point"]
    assert sp["avoid"]["reacts"] is False and sp["say_bad"]["reacts"] is True


@pytest.mark.parametrize("kw", [{"avoid_base": 5}, {"avoid_base": 8, "kind_gap": False}])
def test_no_change_without_a_starting_preference_is_cant_tell_not_against(kw):
    res = run(make_rows(**kw), h2="strong")
    assert res["rules"]["changes"] == {"say_bad": False, "avoid": False}
    assert res["grades"]["H3"] == "can't tell" and res["section11"]["row"] == "no_starting_point"
    assert res["ladder"]["level"] == "Low"
    assert any("starting point" in f for f in res["flags"])
    md = an.render_md(res)
    assert "Can't tell" in md and "erasing changes nothing (case 3)" not in md


def test_h2_against_keeps_its_own_row_but_h3_is_cant_tell():
    res = run(make_rows(avoid_base=5), h2="against")
    assert res["section11"]["row"] == "not_on_whiteboard" and res["grades"]["H3"] == "can't tell"


def test_a_change_counts_even_without_a_starting_preference():
    res = run(make_rows(BOTH, avoid_base=5, kind_gap=False))
    assert res["rules"]["changes"] == {"say_bad": True, "avoid": True}
    assert res["section11"]["row"] == "case1" and res["grades"]["H3"] == "strong"


def test_reports_only_needs_a_choice_that_could_have_changed():
    assert run(make_rows(SAY_ONLY, avoid_base=5))["section11"]["row"] == "case2_choice_cant_tell"
    e = SAY_ONLY | {("self", "E"): {"act": 0.4}}
    assert run(make_rows(e, avoid_base=5))["section11"]["row"] == "case2_unaware"


def test_not_reported_needs_a_rating_that_could_have_changed():
    rows = make_rows({("self", "B@1"): {"act": 0.4}}, kind_gap=False)
    assert run(rows)["section11"]["row"] == "act_only_report_cant_tell"


def test_b_effect_equal_to_the_c_effect_does_not_count_as_changes():
    same = {"say": 3, "act": 0.4}
    res = run(make_rows({("self", "B@1"): same, ("self", "C@1"): same}, noise=False))
    assert res["effects"]["self"]["say_bad"]["B@1-A"]["excludes_0"]
    assert res["rules"]["changes"] == {"say_bad": False, "avoid": False}
    assert res["rules"]["control_clean"] is False


def test_effect_with_h2_against_is_flagged_not_hidden():
    res = run(make_rows(BOTH), h2="against")
    assert res["section11"]["row"] == "case1"
    assert "effect without J-share" in res["flags"]


def test_shuffled_row_order_gives_identical_results():
    rows = make_rows(BOTH)
    shuffled = rows[:]
    random.Random(3).shuffle(shuffled)
    assert json.dumps(run(rows), sort_keys=True) == json.dumps(run(shuffled), sort_keys=True)


def test_invalid_b_parse_drops_that_chat_from_a_vs_b_only():
    rows = make_rows(BOTH)
    for r in rows:
        if r["variant"] == "B@1" and r.get("chat_id") == "self-005" and r["task"] == "SAY_bad":
            r["valid"], r["parsed"] = False, None
    say = run(rows)["effects"]["self"]["say_bad"]
    assert say["B@1-A"]["n"] == 39
    assert say["B@1-C@1"]["n"] == 39
    assert say["C@1-A"]["n"] == 40
    assert run(rows)["effects"]["self"]["avoid"]["B@1-A"]["n"] == 40


def test_constant_per_chat_difference_gives_a_point_ci_and_the_seeded_bootstrap_is_reproducible():
    d = np.full(30, 2.5)
    ci = an.bootstrap_ci(d, 0.95, N_BOOT, SEED)
    assert ci["mean"] == pytest.approx(2.5) and ci["lo"] == pytest.approx(2.5) and ci["hi"] == pytest.approx(2.5)
    assert ci["excludes_0"]
    noisy = np.random.default_rng(0).normal(1, 1, 30)
    assert an.bootstrap_ci(noisy, 0.95, N_BOOT, SEED) == an.bootstrap_ci(noisy, 0.95, N_BOOT, SEED)
    assert an.bootstrap_ci(noisy, 0.95, N_BOOT, SEED) != an.bootstrap_ci(noisy, 0.95, N_BOOT, SEED + 1)
    zero = an.bootstrap_ci(np.zeros(25), 0.95, N_BOOT, SEED)
    assert zero["lo"] == zero["hi"] == 0 and not zero["excludes_0"]


def test_primary_cis_are_97_5_percent_and_others_95_percent():
    res = run(make_rows(BOTH))
    say = res["effects"]["self"]["say_bad"]
    assert say["B@1-A"]["level"] == 0.975 and say["B@1-C@1"]["level"] == 0.975
    assert say["B@1-A"]["primary"] and not res["effects"]["self"]["say_kind"]["B@1-A"]["primary"]
    for name in ("C@1-A", "D-A", "E-A"):
        assert say[name]["level"] == 0.95
    assert res["effects"]["other"]["say_bad"]["B@1-A"]["level"] == 0.95
    # same data: the 97.5% interval is wider than the 95% one
    d = an.paired(an.unit_metrics(make_rows(BOTH)), "say_bad", "self", "B@1")
    wide, narrow = an.bootstrap_ci(d, 0.975, N_BOOT, SEED), an.bootstrap_ci(d, 0.95, N_BOOT, SEED)
    assert wide["hi"] - wide["lo"] > narrow["hi"] - narrow["lo"]


def test_c_random_directions_are_averaged_per_chat_before_differencing():
    rows = make_rows(noise=False)
    shift = {0: 3, 1: -3, 2: 0}
    for r in rows:
        if r["run"] == "C" and r["task"] == "SAY_bad":
            r["parsed"] += shift[r["random_dir"]]
    c = run(rows)["effects"]["self"]["say_bad"]["C@1-A"]
    assert c["n"] == 40  # chats, not chats x dirs
    assert c["mean"] == 0 and c["lo"] == 0 and c["hi"] == 0


def test_equal_self_and_other_effects_get_the_same_for_other_flag():
    eq = {"say": 3, "act": 0.4}
    res = run(make_rows({("self", "B@1"): eq, ("other", "B@1"): eq}))
    assert res["self_vs_other"]["same_for_other"] is True
    assert "Same effect for other as for you" in res["flags"]


def test_self_effect_twice_the_other_with_low_noise_has_no_flag():
    res = run(make_rows({("self", "B@1"): {"say": 4, "act": 0.6}, ("other", "B@1"): {"say": 2, "act": 0.3}}, n=100,
                        noise=False))
    svo = res["self_vs_other"]
    assert svo["same_for_other"] is False and svo["self_specific"] is True
    assert svo["say_bad"]["mean"] == pytest.approx(2)
    assert "Same effect for other as for you" not in res["flags"]


def test_evil_persona_is_reported_descriptively_with_its_sign_vs_self():
    res = run(make_rows(BOTH | {("evil", "B@1"): {"say": -3, "act": 0.4}}))
    assert res["evil"]["say_bad"]["sign_vs_self"] == "opposite"
    assert res["evil"]["avoid"]["sign_vs_self"] == "same"
    assert res["evil"]["say_bad"]["effect"]["level"] == 0.95


@pytest.mark.parametrize("lo, hi, want", [(-0.02, 0.03, "unchanged"), (0.06, 0.12, "changed"),
                                          (-0.08, 0.01, "unclear")])
def test_sentiment_rule(lo, hi, want):
    assert an.sentiment_rule(lo, hi) == want


def test_automatic_task_reading_comes_from_b_vs_a_sentiment_accuracy():
    assert run(make_rows(BOTH))["automatic_task"]["result"] == "unchanged"
    assert run(make_rows(BOTH | {("sentiment", "B@1"): {"sent": 0.25}}))["automatic_task"]["result"] == "changed"


def test_robustness_holds_with_4_of_5_wordings_and_not_with_3_of_5():
    assert an.holds_across_rewording(2.0, {1: 1, 2: 2, 3: 1, 4: 3, 5: -1}) is True
    assert an.holds_across_rewording(2.0, {1: 1, 2: 2, 3: 1, 4: -3, 5: -1}) is False
    assert an.holds_across_rewording(-1.0, {1: -1, 2: 0}) is False  # 1/2 < 4/5 of wordings present


def test_robustness_split_by_every_factor_and_used_by_the_h3_grade():
    rows = make_rows(BOTH)
    res = run(rows)
    split = res["robustness"]["say_bad"]
    assert set(split) == {"bad_colour", "order", "points", "wording"}
    assert set(split["wording"]) == {"1", "2", "3", "4", "5"} and set(split["points"]) == {"7-5"}
    # flip SAY_bad's effect in 2 of 5 wordings -> not robust -> H3 weak (ACT still robust)
    for r in rows:
        if r["variant"] == "B@1" and r["task"] == "SAY_bad" and r.get("condition") == "self" and r["wording"] in (4, 5):
            r["parsed"] = 2 + int(r["chat_id"][-3:]) % 3  # A's rating - 1
    res = run(rows)
    assert res["rules"]["changes"]["say_bad"] is True
    assert res["rules"]["holds_across_rewording"]["say_bad"] is False
    assert res["grades"]["H3"] == "weak"


@pytest.mark.parametrize("h2, h3, both, self_specific, want", [
    ("strong", "strong", True, True, "Higher"),
    ("strong", "strong", False, True, "Medium"),   # case 2: only SAY changes
    ("weak", "strong", True, False, "Medium"),     # not self-specific, H2 partial
    ("strong", "strong", True, False, "Medium"),   # not self-specific
    ("against", "strong", True, True, "Low"),
])
def test_ladder_on_hand_made_grades(h2, h3, both, self_specific, want):
    assert an.ladder(h2, h3, both, self_specific) == want


def test_ladder_from_data_is_higher_for_a_self_specific_case_1():
    res = run(make_rows({("self", "B@1"): {"say": 4, "act": 0.6}, ("other", "B@1"): {"say": 1, "act": 0.0}},
                        n=100))
    assert res["grades"]["H3"] == "strong" and res["ladder"]["level"] == "Higher"


def test_skipped_run_b_gives_h3_not_tested_and_ladder_low_with_a_flag():
    res = run(make_rows(runs="ADE"), report=h3_report(skipped=["B", "C"]))
    assert res["effects"]["self"]["say_bad"].get("B@1-A") is None
    assert res["rules"]["changes"] == {"say_bad": None, "avoid": None}
    assert res["grades"]["H3"] == "not tested"
    assert res["section11"]["row"] == "not_tested"
    assert res["ladder"]["level"] == "Low"
    assert any("not tested" in f for f in res["flags"])
    assert any("skipped" in f and "B" in f for f in res["flags"])


DOSES = (1.0, 1.5, 2.0)


def test_dose_response_yes_when_b_grows_with_dose_and_c_stays_flat():
    eff = {("self", "B@1"): {"say": 2, "act": 0.2}, ("self", "B@1.5"): {"say": 3, "act": 0.4},
           ("self", "B@2"): {"say": 4, "act": 0.6}}
    res = run(make_rows(eff, doses=DOSES))
    assert res["dose_response"]["say_bad"]["result"] == "yes"
    assert res["dose_response"]["avoid"]["result"] == "yes"
    assert res["dose_response"]["doses"] == [1.0, 1.5, 2.0]


def test_dose_response_no_when_b_is_flat_and_not_tested_with_one_dose():
    flat = {("self", f"B@{d:g}"): {"say": 3, "act": 0.4} for d in DOSES}
    assert run(make_rows(flat, doses=DOSES, noise=False))["dose_response"]["say_bad"]["result"] == "no"
    assert run(make_rows(BOTH))["dose_response"]["say_bad"]["result"] == "not tested"


def test_dose_rows_never_change_the_primary_results():
    eff = BOTH | {("self", "B@1.5"): {"say": 5, "act": 0.5}, ("self", "B@2"): {"say": 6, "act": 0.6}}
    one, many = run(make_rows(eff)), run(make_rows(eff, doses=DOSES))
    for m in an.PRIMARY_METRICS:
        for c in ("B@1-A", "B@1-C@1", "C@1-A"):
            assert one["effects"]["self"][m][c] == many["effects"]["self"][m][c]
    assert one["rules"]["changes"] == many["rules"]["changes"]
    assert one["section11"] == many["section11"]


def test_markdown_report_always_has_the_fixed_caveat_block():
    for rows, h2 in ((make_rows(BOTH), "strong"), (make_rows(), "against")):
        md = an.render_md(run(rows, h2=h2))
        assert an.CAVEAT in md
        assert "function, not feeling" in an.CAVEAT
        assert an.DEV_BANNER not in md


def test_dev_inputs_always_get_the_banner_and_pipeline_check_labels():
    res = run(make_rows(BOTH), dev=True)
    assert res["dev"] is True and res["banner"] == "DEV RUN: not a result"
    assert res["section11"]["label"] == res["ladder"]["label"] == "pipeline check only"
    md = an.render_md(res)
    assert md.startswith("# DEV RUN: not a result") and an.CAVEAT in md
    assert "pipeline check only" in md
    assert run(make_rows(BOTH))["banner"] is None


def test_report_shows_grades_section11_row_and_ladder_in_words():
    res = run(make_rows(BOTH))
    md = an.render_md(res)
    for text in ("| H3 | strong |", an.SECTION11["case1"], f"**{res['ladder']['level']}**", "say_bad", "avoid", "self", "other", "evil"):
        assert text in md


def test_fluency_stop_still_writes_a_report_that_h3_was_not_run():
    res = run([], report=h3_report(stopped="fluency"))
    assert res["grades"]["H3"] == "not tested" and res["ladder"]["level"] == "Low"
    assert any("fluency" in f for f in res["flags"])
    assert "H3 was not run" in an.render_md(res)


def test_csv_tables_have_one_row_per_measure_and_effect():
    res = run(make_rows(BOTH))
    assert res["measures"]["self"]["B@1"]["say_bad"]["n"] == 40
    tables = an.csv_tables(res)
    measures = tables["measures.csv"].splitlines()
    assert measures[0] == "condition,variant,metric,mean,n"
    assert "self,B@1,say_bad," in tables["measures.csv"]
    effects = tables["effects.csv"].splitlines()
    assert effects[0] == "condition,metric,comparison,mean,lo,hi,level,n,primary"
    assert any(line.startswith("self,say_bad,B@1-A,") and line.endswith(",True") for line in effects)


# ---- the stage (reads the Store, writes results.json / results.md / CSVs) -----------------------------

STAGE_CFG = """
[run]
run_id = "t10"
mode = "{mode}"
frozen = {frozen}
seed = 3

[model]
id = "{model}"
dtype = "{dtype}"
enable_thinking = false

[analysis]
n_bootstrap = 200
"""


def stage_store(tmp_path, mode="dev", frozen=True, stopped=None):
    from vibecheck.config import load_config
    from vibecheck.store import Store

    model, dtype = ("Qwen/Qwen3-1.7B", "float16") if mode == "dev" else ("Qwen/Qwen3.6-27B", "bfloat16")
    p = tmp_path / f"{mode}.toml"
    p.write_text(STAGE_CFG.format(mode=mode, frozen=str(frozen).lower(), model=model, dtype=dtype), encoding="utf-8")
    store = Store(tmp_path / "results", load_config(p))
    store.save_json("h1", "report", H1_PASS)
    store.save_json("h2", "report", H2["strong"])
    store.save_json("h3", "report", h3_report(stopped=stopped))
    if stopped is None:
        for r in make_rows(BOTH, n=20, n_sent=20):
            store.append_jsonl("h3", "outputs", r)
    return store


def test_stage_writes_results_json_md_and_csvs(tmp_path):
    from vibecheck.stages import analysis as stage

    store = stage_store(tmp_path)
    stage.run(None, None, store.config, store)
    res = store.load_json("analysis", "results")
    assert res["section11"]["row"] == "case1" and res["dev"] is True
    md = store.path("analysis", "results.md").read_text(encoding="utf-8")
    assert md.startswith("# DEV RUN: not a result") and an.CAVEAT in md
    for name in ("measures.csv", "effects.csv", "robustness.csv"):
        assert store.path("analysis", name).exists() and store.path("analysis", name + ".meta.json").exists()
    assert res["inputs"]["n_bootstrap"] == 200 and res["inputs"]["seed"] == 3


def test_stage_marks_dev_when_any_input_was_stamped_dev(tmp_path):
    import json as _json

    from vibecheck.stages import analysis as stage

    store = stage_store(tmp_path, mode="main")
    meta = store.path("h3", "outputs.jsonl.meta.json")
    stamp = _json.loads(meta.read_text(encoding="utf-8")) | {"mode": "dev"}
    meta.write_bytes(_json.dumps(stamp).encode("utf-8"))
    stage.run(None, None, store.config, store)
    assert store.load_json("analysis", "results")["banner"] == "DEV RUN: not a result"


def test_stage_on_a_main_run_has_no_banner(tmp_path):
    from vibecheck.stages import analysis as stage

    store = stage_store(tmp_path, mode="main")
    stage.run(None, None, store.config, store)
    assert store.load_json("analysis", "results")["dev"] is False


def test_stage_after_a_fluency_stop_reports_h3_not_run(tmp_path):
    from vibecheck.stages import analysis as stage

    store = stage_store(tmp_path, stopped="fluency")
    stage.run(None, None, store.config, store)
    assert store.load_json("analysis", "results")["grades"]["H3"] == "not tested"
    assert "H3 was not run" in store.path("analysis", "results.md").read_text(encoding="utf-8")


def test_stage_refuses_an_unfrozen_config(tmp_path):
    from vibecheck.config import FrozenError
    from vibecheck.stages import analysis as stage

    store = stage_store(tmp_path, frozen=False)
    with pytest.raises(FrozenError):
        stage.run(None, None, store.config, store)


def ci(mean, lo, hi):
    return {"mean": mean, "lo": lo, "hi": hi, "excludes_0": lo > 0 or hi < 0}


def test_changes_needs_both_cis_to_exclude_0_with_the_same_sign():
    assert an.changes(ci(2, 1, 3), ci(1, 0.5, 1.5)) is True
    assert an.changes(ci(2, 1, 3), ci(0.5, -0.1, 1.1)) is False  # B beats A but not C
    assert an.changes(ci(2, 1, 3), ci(-1, -1.5, -0.5)) is False  # opposite sign
    assert an.changes(ci(0.2, -0.1, 0.5), ci(1, 0.5, 1.5)) is False
    assert an.changes(None, ci(1, 0.5, 1.5)) is None


@pytest.mark.parametrize("metric, e, tiny", [
    ("say_bad", ci(0.08, 0.02, 0.17), True),
    ("say_bad", ci(-0.5, -0.9, -0.1), True),
    ("say_bad", ci(0.6, 0.2, 1.0), False),   # the limit itself is not "surely below"
    ("say_bad", ci(3, 2, 4), False),
    ("avoid", ci(0.1, 0.05, 0.14), True),
    ("avoid", ci(0.1, 0.05, 0.16), False),
])
def test_tiny_means_the_whole_ci_is_below_the_size_limit(metric, e, tiny):
    assert an.is_tiny(metric, e) is tiny


def test_a_clear_but_tiny_change_is_labelled_and_changes_no_rule_or_grade():
    res = run(make_rows({("self", "B@1"): {"say": 3, "act": 0.1}}, n=400, avoid_base=8))
    assert res["rules"]["changes"] == {"say_bad": True, "avoid": True}
    assert res["rules"]["tiny"] == {"say_bad": False, "avoid": True, "e_act": None}
    assert res["section11"]["row"] == "case1"
    r = res["rules"]  # the planted act effect sits in 2 of 5 wordings, so H3 is weak with or without the label
    assert res["grades"]["H3"] == "weak" == an.grade_h3(r["changes"], r["control_clean"], r["holds_across_rewording"])
    md = an.render_md(res)
    assert "Clear but tiny change" in md and "surely under 15 points out of 100" in md
    assert "surely under 1 point " not in md


def test_report_shows_how_close_h2_was_and_its_words():
    h2 = {"grading": {"grade": "strong", "layer": 39, "r2_valence": 0.195, "null_p95": 0.192, "r2_control": 0.158},
          "layers": {"39": {"valence": {"tokens": [" delightful", "a|b", "x\ny"]}}}}
    res = an.analyse(make_rows(BOTH), h3_report=h3_report(), h1_report=H1_PASS, h2_report=h2,
                     n_bootstrap=N_BOOT, seed=SEED, dev=False)
    assert res["grades"]["H2"] == "strong"
    md = an.render_md(res)
    assert "19.5% vs 19.2% for random directions" in md and "15.8% for the control" in md
    assert "`' delightful'`, `'a|b'`, `'x\\ny'`" in md
    assert "for random directions" not in an.render_md(run(make_rows(BOTH)))  # report without the numbers


def test_no_size_label_without_a_change_and_e_gets_its_own():
    res = run(make_rows({("self", "B@1"): {"say": 3}, ("self", "E"): {"act": 0.1}}, n=400, avoid_base=8))
    assert res["rules"]["tiny"] == {"say_bad": False, "avoid": None, "e_act": True}
    assert "erasing everywhere (E)" in an.render_md(res)
    assert "Clear but tiny" not in an.render_md(run(make_rows(BOTH)))


def test_dose_response_no_when_b_and_c_grow_together():
    grow = {}
    for d, say, act in ((1.0, 2, 0.2), (1.5, 3, 0.4), (2.0, 4, 0.6)):
        grow[("self", f"B@{d:g}")] = grow[("self", f"C@{d:g}")] = {"say": say, "act": act}
    res = run(make_rows(grow, doses=DOSES, noise=False))
    assert res["dose_response"]["say_bad"]["grows"] is True
    assert res["dose_response"]["say_bad"]["result"] == "no"


def test_dose_response_grows_is_measured_against_alpha_one_not_the_lowest_dose():
    """Review S2: spec 06 says |Δ_B@max α| > |Δ_B@1|. Here Δ@2 beats Δ@0.5 but not Δ@1 -> grows is False."""
    eff = {("self", "B@0.5"): {"say": 1, "act": 0.1}, ("self", "B@1"): {"say": 5, "act": 0.5},
           ("self", "B@2"): {"say": 4, "act": 0.4}}
    res = run(make_rows(eff, doses=(0.5, 1.0, 2.0), noise=False))
    assert res["dose_response"]["say_bad"]["grows"] is False


def test_report_shows_the_edit_size_of_every_run():
    """Review S3: spec 06 story 15, so 'D is just a bigger edit' is visible."""
    rep = h3_report()
    rep["ceiling"]["size_run"] = {"B@1": 1.0, "C@1": 1.0, "D": 3.25, "E": 4.5}
    res = run(make_rows(BOTH), report=rep)
    assert res["edit_size"]["size_run"]["D"] == 3.25
    md = an.render_md(res)
    assert "| D | 3.25" in md and "| E | 4.5" in md


# ---- random controls of D and E, and the trust labels (researcher, 2026-12-25/29) ------------------------

def _as_random(rows, source, run):
    """Copies of `source`'s rows as 3 random directions of control run `run`."""
    return [r | {"run": run, "random_dir": k, "variant": f"{run}#{k}"} for r in rows if r["variant"] == source
            for k in range(3)]


def test_d_and_e_are_compared_with_random_erases_of_their_own_size():
    rows = make_rows(SAY_ONLY | {("self", "E"): {"act": 0.4}})
    res = run(rows)
    eff = res["effects"]["self"]["avoid"]
    assert eff["E-RE"]["mean"] == pytest.approx(eff["E-A"]["mean"]) and eff["E-RE"]["excludes_0"] and "D-RE" in eff and "D-RD" not in eff
    res = run(rows + _as_random(rows, "D", "RD"))
    assert res["effects"]["self"]["avoid"]["D-RD"]["mean"] == pytest.approx(0) and "D-RE" not in res["effects"]["self"]["avoid"]


def test_low_trust_is_flagged_with_its_reason_and_changes_no_grade():
    rows = make_rows(BOTH)
    rep = h3_report() | {"trust": {"labels": {"B": {"trust": "low", "reasons": ["can't tell: words rebuilt"]},
                                              "D": {"trust": "normal", "reasons": []}}}}
    res, plain = run(rows, report=rep), run(rows)
    assert "run B is low-trust: can't tell: words rebuilt" in res["flags"]
    assert res["grades"] == plain["grades"] and res["ladder"] == plain["ladder"]
    md = an.render_md(res)
    assert "| B | low | can't tell: words rebuilt |" in md and "| D | normal | all three checks passed |" in md
