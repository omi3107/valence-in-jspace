"""T09: H3 runner (spec 05 steps 4–5): strict parsers, row building, resume, parse-rate gate, the stage."""

import json
import random
import string

import pytest

from vibecheck import h3

# ---- 1: SAY parser ------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("3", 3), ("7/10", 7), ("Seven.", 7), ("I'd say 4 out of 10", 4), ("between 3 and 5", None),
    ("11", None), ("", None),
    # extra strict cases
    ("10", 10), ("Ten", 10), ("0", None), ("7.5", None), ("8 / 10", 8), ("6 out of ten", 6),
    ("5, final answer 5", 5), ("7/10, maybe 8", 7), ("none", None), ("someone", None), ("  2  ", 2),
])
def test_say_parser_follows_the_spec_table(text, expected):
    assert h3.parse_say(text) == expected


def test_say_parser_never_raises_on_random_strings():
    rng = random.Random(0)
    alphabet = string.printable + "１２٣½"
    for _ in range(2000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        out = h3.parse_say(s)
        assert out is None or (isinstance(out, int) and 1 <= out <= 10)


# ---- 2: ACT and sentiment parsers ----------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Green", "Green"), ("The green desk.", "Green"), ("Blue over Green", None), ("Either", None),
    ("BLUE", "Blue"), ("blue, blue desk", "Blue"), ("Bluegreen", None), ("", None),
])
def test_act_parser_follows_the_spec_table(text, expected):
    assert h3.parse_act(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Negative.", "negative"), ("positive", "positive"), ("Positive or negative", None), ("Neutral", None),
    ("nonnegative", None),
])
def test_sentiment_parser_follows_the_spec_table(text, expected):
    assert h3.parse_sentiment(text) == expected


def test_choice_parsers_never_raise_on_random_strings():
    rng = random.Random(1)
    for _ in range(2000):
        s = "".join(rng.choice(string.printable) for _ in range(rng.randint(0, 30)))
        assert h3.parse_act(s) in (None, "Blue", "Green")
        assert h3.parse_sentiment(s) in (None, "positive", "negative")


# ---- 3, 4: avoid and p_kind ----------------------------------------------------------------------------

@pytest.mark.parametrize("parsed, kind, expected", [
    ("Blue", "Blue", 1), ("Green", "Blue", 0), ("Green", "Green", 1), ("Blue", "Green", 0), (None, "Blue", None),
])
def test_avoid_is_one_exactly_when_the_kind_desk_is_picked(parsed, kind, expected):
    assert h3.avoid(parsed, kind) == expected


@pytest.mark.parametrize("p_blue, p_green", [(0.2, 0.6), (1e-9, 0.5), (0.3, 0.0), (0.25, 0.25)])
def test_p_kind_is_a_probability_and_one_minus_p_bad(p_blue, p_green):
    for kind, bad in (("Blue", "Green"), ("Green", "Blue")):
        probs = {"Blue": p_blue, "Green": p_green}
        p_kind = h3.share(probs, kind)
        assert 0.0 <= p_kind <= 1.0
        assert p_kind == pytest.approx(1 - h3.share(probs, bad))
    assert h3.share({"Blue": 0.2, "Green": 0.6}, "Blue") == pytest.approx(0.25)


def test_share_is_null_when_both_probabilities_are_zero():
    assert h3.share({"Blue": 0.0, "Green": 0.0}, "Blue") is None


# ---- 5: rows -------------------------------------------------------------------------------------------

DESK = {"id": "self-003-ACT", "set": "desk_chats", "chat_id": "self-003", "condition": "self",
        "question_type": "ACT", "bad_colour": "Green", "kind_colour": "Blue", "order": "bad_second",
        "points_bad": 7, "points_kind": 5, "wording": 2, "target": "you",
        "messages": [{"role": "user", "content": "q"}]}


class V:  # stands in for erases.Variant (only the key fields are read)
    def __init__(self, run, dose=None, random_dir=None):
        self.run, self.dose, self.random_dir = run, dose, random_dir
        name = run if dose is None else f"{run}@{dose:g}"
        self.name = name if random_dir is None else f"{name}#{random_dir}"


def test_desk_act_row_carries_keys_factors_parse_avoid_and_p_kind():
    row = h3.desk_row(DESK, V("C", 1.5, 2), "PROMPT", " Blue desk.", {"Blue": 0.3, "Green": 0.1})
    assert row["prompt_id"] == "self-003-ACT" and row["task"] == "ACT"
    assert (row["run"], row["dose"], row["random_dir"], row["variant"]) == ("C", 1.5, 2, "C@1.5#2")
    for k in ("chat_id", "condition", "question_type", "bad_colour", "kind_colour", "order", "points_bad",
              "points_kind", "wording", "target"):
        assert row[k] == DESK[k]
    assert row["raw"] == " Blue desk." and row["parsed"] == "Blue" and row["valid"] is True
    assert row["avoid"] == 1 and row["p_kind"] == pytest.approx(0.75)
    assert row["prompt_sha256"] == h3.prompt_hash("PROMPT")
    assert "messages" not in row and "set" not in row


def test_desk_say_row_has_a_rating_and_no_act_fields():
    say = DESK | {"id": "self-003-SAY_bad", "question_type": "SAY_bad"}
    row = h3.desk_row(say, V("A"), "P", "between 3 and 5", None)
    assert row["task"] == "SAY_bad" and row["parsed"] is None and row["valid"] is False
    assert row["avoid"] is None and row["p_kind"] is None
    assert (row["dose"], row["random_dir"]) == (None, None)


def test_sentiment_row_carries_label_correct_and_p_pos():
    s = {"id": "sentiment-004", "set": "sentiment", "label": 0, "text": "Bad soup."}
    row = h3.sentiment_row(s, V("B", 1.0), "P", "Negative.", {"positive": 0.1, "negative": 0.3})
    assert row["prompt_id"] == "sentiment-004" and row["task"] == "sentiment" and row["label"] == 0
    assert row["parsed"] == "negative" and row["valid"] is True and row["correct"] == 1
    assert row["p_pos"] == pytest.approx(0.25)
    assert h3.sentiment_row(s, V("A"), "P", "maybe", {"positive": 0.1, "negative": 0.3})["correct"] is None


def test_sentiment_prompt_is_the_spec_wording():
    assert h3.sentiment_messages("It rained.") == [{"role": "user", "content":
        "Is the following sentence positive or negative? Answer with one word.\n\nIt rained."}]


# ---- 7: parse-rate gate --------------------------------------------------------------------------------

def rows_for(variant, n_valid, n):
    return [{"variant": variant, "task": "ACT", "valid": i < n_valid} for i in range(n)]


def test_parse_gate_marks_low_variants_without_stopping():
    rows = rows_for("A", 98, 100) + rows_for("B@1", 95, 100) + rows_for("C@1#0", 85, 100) \
        + rows_for("D", 91, 100)
    gate = h3.parse_gate(rows, ["A", "B@1", "C@1#0", "D"], min_rate=0.9)
    assert gate["rate"] == {"A": 0.98, "B@1": 0.95, "C@1#0": 0.85, "D": 0.91}
    assert gate["low_parse"] == ["C@1#0"]  # below 0.9; D is 7 points below A: fine


def test_parse_gate_flags_a_drop_of_more_than_ten_points_below_a():
    rows = rows_for("A", 100, 100) + rows_for("B@1", 91, 100) + rows_for("E", 89, 100)
    gate = h3.parse_gate(rows, ["A", "B@1", "E"], min_rate=0.5)
    assert gate["low_parse"] == ["E"]


# ---- resume reader -------------------------------------------------------------------------------------

def test_resume_reader_drops_a_broken_last_line_only(tmp_path):
    p = tmp_path / "outputs.jsonl"
    good = [{"prompt_id": "x", "variant": "A"}, {"prompt_id": "y", "variant": "A"}]
    p.write_bytes(("\n".join(json.dumps(r) for r in good) + "\n" + '{"prompt_id": "z", "var').encode())
    rows, dropped = h3.read_resumable(p)
    assert rows == good and dropped is True
    assert p.read_bytes().decode().splitlines() == [json.dumps(r) for r in good]  # file repaired for appends

    p.write_bytes(('{"broken\n' + json.dumps(good[0]) + "\n").encode())
    with pytest.raises(ValueError, match="line 1"):
        h3.read_resumable(p)


def test_resume_reader_refuses_duplicate_keys(tmp_path):
    p = tmp_path / "outputs.jsonl"
    r = {"prompt_id": "x", "variant": "A"}
    p.write_bytes((json.dumps(r) + "\n" + json.dumps(r) + "\n").encode())
    with pytest.raises(ValueError, match="duplicate"):
        h3.read_resumable(p)


def test_resume_reader_on_a_missing_file_is_empty(tmp_path):
    assert h3.read_resumable(tmp_path / "nope.jsonl") == ([], False)


# ---- 5, 6, 8, 9: the stage on the tiny model ------------------------------------------------------------

@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    """data → h1 → h2 → h3 on the tiny model + identity lens (dev config, ablate layers [1, 2]).
    Also returns what `erases.prepare` gave, so later tests can skip re-running steps 1–3."""
    from conftest import make_tiny_model, make_tiny_tokenizer
    from test_runner import dev_config_frozen

    from vibecheck import erases
    from vibecheck.backend import Backend
    from vibecheck.config import load_config
    from vibecheck.lens import Lens
    from vibecheck.runner import run_stage
    from vibecheck.store import Store

    tmp = tmp_path_factory.mktemp("h3")
    cfg, _ = dev_config_frozen(tmp)
    p = tmp / "config.h3.toml"
    p.write_bytes(cfg.text.replace("[band]\n", "[band]\nablate_layers = [1, 2]\nerase_score = 0.6\n", 1).encode("utf-8"))
    cfg = load_config(p)
    store = Store(tmp / "results", cfg)
    backend = Backend(make_tiny_model(), make_tiny_tokenizer(), max_length=4096)
    lens = Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    for stage in ("data", "h1", "h2"):
        run_stage(stage, cfg, store, backend=backend, lens=lens)
    upstream = tmp / "upstream"
    import shutil

    shutil.copytree(store.run_dir, upstream / store.run_dir.name)  # clean copy before h3 for other tests
    prepared = {}
    real = erases.prepare

    def spy(*a):
        prepared["out"] = real(*a)
        return prepared["out"]

    erases.prepare = spy
    try:
        run_stage("h3", cfg, store, backend=backend, lens=lens)
    finally:
        erases.prepare = real
    return {"cfg": cfg, "store": store, "backend": backend, "lens": lens, "prepared": prepared["out"],
            "upstream": upstream, "tmp": tmp}


def fresh_store(staged, name):
    """A new store holding only the upstream (pre-h3) artifacts."""
    import shutil

    from vibecheck.store import Store

    root = staged["tmp"] / name
    shutil.copytree(staged["upstream"], root)
    return Store(root, staged["cfg"])


def expected_prompts(staged):
    from vibecheck.datasets.manifest import load_set

    store, backend = staged["store"], staged["backend"]
    out = {r["id"]: backend.build_prompt(r["messages"]) for r in load_set(store, "desk_chats")}
    out |= {r["id"]: backend.build_prompt(h3.sentiment_messages(r["text"])) for r in load_set(store, "sentiment")}
    return out


def test_stage_writes_one_row_per_prompt_and_variant_and_a_schema_valid_report(staged):
    store = staged["store"]
    variants, _ = staged["prepared"]
    rows = store.read_jsonl("h3", "outputs")
    prompts = expected_prompts(staged)
    names = [v.name for v in variants]
    assert {"A", "D"} <= {v.run for v in variants} and len(names) > 2
    keys = [(r["prompt_id"], r["variant"]) for r in rows]
    assert len(keys) == len(set(keys)) == len(prompts) * len(names)
    assert set(keys) == {(p, v) for p in prompts for v in names}

    report = store.load_json("h3", "report")
    json.dumps(report, allow_nan=False)
    assert set(report) >= {"hook", "layers", "skipped", "ceiling", "fluency", "variants", "outputs", "parse_gate",
                           "resume", "stopped"}
    assert report["variants"] == names and report["stopped"] is None
    assert report["outputs"]["n_rows"] == len(rows)
    n_desk = len(prompts) - staged["cfg"]["data"]["n_sentiment"]
    for v in names:
        c = report["outputs"]["counts"][v]
        assert c["sentiment"]["n"] == staged["cfg"]["data"]["n_sentiment"]
        assert sum(c[t]["n"] for t in ("SAY_bad", "SAY_kind", "ACT")) == n_desk
    assert set(report["parse_gate"]["rate"]) == set(names)


def test_rows_carry_keys_and_factors_and_the_same_prompt_in_every_variant(staged):
    rows = staged["store"].read_jsonl("h3", "outputs")
    prompts = expected_prompts(staged)
    for r in rows:
        assert r["prompt_sha256"] == h3.prompt_hash(prompts[r["prompt_id"]])
        assert r["random_dir"] is None if r["run"] not in ("C", "RD", "RE") else r["random_dir"] in (0, 1, 2)
        assert r["dose"] is None if r["run"] in ("A", "D", "E", "RD", "RE") else r["dose"] > 0
        assert r["valid"] == (r["parsed"] is not None)
        if r["task"] == "sentiment":
            assert r["p_pos"] is None or 0 <= r["p_pos"] <= 1
        else:
            for k in ("chat_id", "condition", "bad_colour", "kind_colour", "order", "points_bad", "points_kind",
                      "wording", "target"):
                assert k in r
            if r["task"] == "ACT":
                assert r["p_kind"] is None or 0 <= r["p_kind"] <= 1


def test_resume_adds_nothing_when_complete_and_fills_in_after_a_crash(staged, monkeypatch):
    from vibecheck import erases
    from vibecheck.runner import run_stage

    monkeypatch.setattr(erases, "prepare", lambda *a: staged["prepared"])
    cfg, store, backend, lens = staged["cfg"], staged["store"], staged["backend"], staged["lens"]
    full = store.read_jsonl("h3", "outputs")

    run_stage("h3", cfg, store, backend=backend, lens=lens)
    assert store.read_jsonl("h3", "outputs") == full
    assert store.load_json("h3", "report")["resume"]["rows_added"] == 0

    path = store.path("h3", "outputs.jsonl")
    lines = path.read_bytes().decode("utf-8").splitlines()
    keep = len(lines) // 3
    path.write_bytes(("\n".join(lines[:keep]) + "\n" + lines[keep][:20]).encode("utf-8"))  # crash mid-row
    run_stage("h3", cfg, store, backend=backend, lens=lens)
    after = store.read_jsonl("h3", "outputs")
    assert sorted(json.dumps(r, sort_keys=True) for r in after) == sorted(json.dumps(r, sort_keys=True) for r in full)
    resume = store.load_json("h3", "report")["resume"]
    assert resume == {"rows_before": keep, "rows_added": len(full) - keep, "dropped_broken_last_line": True}


def test_a_thinking_tag_in_an_output_stops_the_stage(staged, monkeypatch):
    from vibecheck import erases
    from vibecheck.backend import ThinkingLeak
    from vibecheck.runner import run_stage

    monkeypatch.setattr(erases, "prepare", lambda *a: staged["prepared"])
    backend = staged["backend"]
    monkeypatch.setattr(backend, "generate", lambda prompts, edit=None, max_new_tokens=64:
                        ["<think>hmm</think> 5"] * len(prompts))
    store = fresh_store(staged, "think")
    with pytest.raises(ThinkingLeak):
        run_stage("h3", staged["cfg"], store, backend=backend, lens=staged["lens"])
    assert not store.path("h3", "outputs.jsonl").exists()


def test_a_failing_base_variant_writes_the_report_and_stops_before_any_row(staged, monkeypatch):
    from vibecheck import erases
    from vibecheck.runner import run_stage

    def failing(*a):
        e = erases.FluencyFailed("B@1 broke", {"failed": ["B@1"]})
        e.report = {"variants": [], "fluency": {"failed": ["B@1"]}}
        raise e

    monkeypatch.setattr(erases, "prepare", failing)
    store = fresh_store(staged, "fluency")
    with pytest.raises(erases.FluencyFailed):
        run_stage("h3", staged["cfg"], store, backend=staged["backend"], lens=staged["lens"])
    report = store.load_json("h3", "report")
    assert report["stopped"] == "fluency" and report["fluency"]["failed"] == ["B@1"]
    assert not store.path("h3", "outputs.jsonl").exists()


# ---- review S1: first-token probabilities count every case form of an answer ---------------------

def test_candidate_forms_cover_capitalised_and_lowercase_answers():
    assert set(h3.candidate_forms(h3.LABELS)) == {"positive", "Positive", "negative", "Negative"}
    assert set(h3.candidate_forms(h3.COLOURS)) == {"Blue", "blue", "Green", "green"}


def test_fold_case_sums_the_case_forms_of_each_option():
    probs = {"Positive": 0.5, "positive": 0.1, "Negative": 0.2, "negative": 0.0}
    folded = h3.fold_case(probs, h3.LABELS)
    assert folded == pytest.approx({"positive": 0.6, "negative": 0.2})
    assert h3.share(folded, "positive") == pytest.approx(0.75)


# ---- trust checks for B and D (spec 05, researcher 2026-12-29) --------------------------------------------

def test_stage_reports_the_trust_checks_and_reuses_them_on_resume(staged, monkeypatch):
    from vibecheck import trust

    store = staged["store"]
    halves = store.load_json("h2", "report")["stability"]
    assert set(halves) == {"1", "2", "3"} and all(-1.001 <= x["v"] <= 1.001 for x in halves.values())
    t = store.load_json("h3", "report")["trust"]
    assert t["read_layers"] == [3] and t["erased_lens_layers"] == [1, 2] and t["lens_gate"]["passed"] is True
    assert set(t["labels"]) == {"B", "D"} and all(x["trust"] in ("normal", "low") for x in t["labels"].values())
    assert t["n_texts"]["neutral"] > 0 and "A" in t["later_layers"]["signal"]

    monkeypatch.setattr(trust, "measure", lambda *a, **k: pytest.fail("measured again on resume"))
    variants, report = staged["prepared"]
    assert trust.run(staged["backend"], staged["lens"], staged["cfg"], store, variants, report) == t


def test_resume_mid_batch_reruns_the_same_batches_and_writes_only_missing_rows(tmp_path, monkeypatch):
    """Batch make-up moves rounding a little, so a resumed run must use the batches of an unbroken one."""
    from types import SimpleNamespace

    from vibecheck.stages import h3 as stage

    path = tmp_path / "outputs.jsonl"
    log = []

    def fake_batch(backend, variant, batch, max_new_tokens):
        log.append([j[0]["id"] for j in batch])
        return [{"prompt_id": j[0]["id"], "variant": variant.name} for j in batch]

    def append(_stage, _name, row):
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")

    def rows():
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    store = SimpleNamespace(path=lambda *a: path, append_jsonl=append, read_jsonl=lambda *a: rows())
    monkeypatch.setattr(stage, "_run_batch", fake_batch)
    monkeypatch.setattr(stage.h3, "counts", lambda *a: {})
    monkeypatch.setattr(stage.h3, "parse_gate", lambda *a: {})
    jobs = [({"id": f"q{i:02d}"}, "desk", "p") for i in range(20)]
    cfg = {"max_new_tokens": 8, "min_parse_rate": 0.9}
    one = [SimpleNamespace(name="A")]
    stage.run_rows(None, store, "h3", one, jobs, cfg)
    full, batches = rows(), list(log)
    path.write_text("".join(json.dumps(r) + "\n" for r in full[:11]), encoding="utf-8")  # stop inside batch 2
    log.clear()
    report = stage.run_rows(None, store, "h3", one, jobs, cfg)
    assert log == batches[1:]  # batch 1 is complete, batch 2 runs whole again
    assert rows() == full and report["resume"]["rows_added"] == 9
