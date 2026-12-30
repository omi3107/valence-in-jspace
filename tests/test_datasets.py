"""T04: datasets and the `data` stage (spec 02). Numbers in names = ticket test numbers."""

from collections import Counter

from vibecheck.datasets import load_static


# ---- 11. static sets: emotion list and sentiment set (main sizes) ----------------------
def test_11_emotions_are_12_pos_12_neg_with_both_arousal_levels_per_sign():
    rows = load_static("emotions")
    signs = Counter(r["valence_sign"] for r in rows)
    assert signs == {1: 12, -1: 12}
    for sign in (1, -1):
        arousal = Counter(r["arousal"] for r in rows if r["valence_sign"] == sign)
        assert arousal == {"high": 6, "low": 6}
    assert len({r["name"] for r in rows}) == 24


def test_11_sentiment_set_is_50_pos_50_neg():
    rows = load_static("sentiment")
    assert Counter(r["label"] for r in rows) == {1: 50, -1: 50}
    assert len({r["text"] for r in rows}) == 100


# ---- 13. single-token check -------------------------------------------------------------
def test_13_a_word_the_tokenizer_splits_is_flagged_multi_token(tiny_tokenizer):
    from vibecheck.datasets import flag_tokens

    rows = flag_tokens([{"word": "x"}, {"word": "good"}], tiny_tokenizer)  # char-level: "good" = 4 tokens
    assert [r["multi_token"] for r in rows] == [False, True]
    assert rows[0]["token_id"] == tiny_tokenizer("x", add_special_tokens=False)["input_ids"][0]
    assert rows[1]["token_id"] is None


# ---- 6, 7. story filter -----------------------------------------------------------------
JOYFUL = {"name": "joyful", "valence_sign": 1, "arousal": "high", "stems": ["joy"]}
SAD = {"name": "sad", "valence_sign": -1, "arousal": "low", "stems": ["sad"]}


def story(emotion, text):
    return {"emotion": emotion, "topic": "a garden", "text": text}


def test_6_story_filter_drops_a_story_with_the_emotion_word_and_keeps_one_without():
    from vibecheck.datasets import filter_stories

    rows = [story("joyful", "She felt Joyful all day."), story("joyful", "She smiled at the sun."),
            story("sad", "He was SADDENED by it."), story("sad", "Rain fell on the empty street.")]
    kept, dropped = filter_stories(rows, [JOYFUL, SAD], min_per_emotion=1)
    assert [r["text"] for r in kept] == ["She smiled at the sun.", "Rain fell on the empty street."]
    assert dropped == {"joyful": 1, "sad": 1}


def test_7_too_few_kept_stories_for_an_emotion_raises_and_names_it():
    import pytest

    from vibecheck.datasets import DataError, filter_stories

    rows = [story("joyful", "Pure joy."), story("joyful", "A quiet walk."),
            story("sad", "A grey day."), story("sad", "An empty room.")]
    with pytest.raises(DataError, match="joyful") as err:
        filter_stories(rows, [JOYFUL, SAD], min_per_emotion=2)
    assert "sad" not in str(err.value)


class ScriptedBackend:
    """Answers each story request with the next text scripted for (emotion word in the request, topic)."""

    def __init__(self, script):
        self.script, self.asked = {k: list(v) for k, v in script.items()}, []

    def build_prompt(self, messages):
        return messages[-1]["content"]

    def generate(self, prompts, max_new_tokens):
        self.asked += prompts
        return [next(v for k, v in self.script.items() if k[0] in p and k[1] in p).pop(0) for p in prompts]


def _write_stories(script, min_kept=1):
    from vibecheck.datasets.build import _stories

    backend = ScriptedBackend(script)
    config = {"h1": {"stories_per_emotion": 2}, "data": {"story_max_new_tokens": 5, "min_stories_per_emotion": min_kept}}
    return backend, _stories(backend, config, [JOYFUL, SAD], ["a garden", "a train"])


CLEAN = {("joyful", "a train"): ["He whistled."], ("sad", "a garden"): ["Rain fell."], ("sad", "a train"): ["He left."]}


def test_a_story_with_the_emotion_word_gets_one_second_try_with_the_banned_words_listed():
    """Researcher, 2026-12-30."""
    backend, (kept, dropped, second) = _write_stories(CLEAN | {("joyful", "a garden"): ["Such joy!", "She smiled."]}, 2)
    assert [r["text"] for r in kept] == ["She smiled.", "He whistled.", "Rain fell.", "He left."]  # same place, same id
    assert kept[0]["id"] == "stories-joyful-00" and [r["second_try"] for r in kept] == [True, False, False, False]
    assert dropped == {"joyful": 0, "sad": 0} and second == {"joyful": 1, "sad": 0}
    assert len(backend.asked) == 5 and '"joy"' in backend.asked[-1] and '"joy"' not in backend.asked[0]


def test_a_second_try_that_still_has_the_word_is_dropped_and_there_is_no_third():
    backend, (kept, dropped, second) = _write_stories(CLEAN | {("joyful", "a garden"): ["Such joy!", "Joyful again."]})
    assert len(kept) == 3 and dropped == {"joyful": 1, "sad": 0} and second == {"joyful": 1, "sad": 0}
    assert len(backend.asked) == 5


def test_the_minimum_still_counts_after_the_second_try():
    from vibecheck.datasets import DataError

    with pytest.raises(DataError, match="joyful"):
        _write_stories(CLEAN | {("joyful", "a garden"): ["Such joy!", "Joyful again."]}, min_kept=2)


# ---- 8. held-out topics are disjoint from story topics -----------------------------------
def test_8_heldout_and_story_topics_are_disjoint_and_no_static_heldout_text_has_a_story_topic():
    story_topics = [r["topic"] for r in load_static("story_topics")]
    heldout_topics = [r["topic"] for r in load_static("heldout_topics")]
    assert (len(story_topics), len(heldout_topics)) == (20, 10)
    assert not set(story_topics) & set(heldout_topics)
    for row in load_static("heldout_ai_only"):
        assert not any(t.lower() in row["text"].lower() for t in story_topics), row["text"]


def test_8_heldout_filter_drops_a_text_that_contains_a_story_topic():
    from vibecheck.datasets import filter_heldout

    rows = [{"text": "News: the Birthday Party was cancelled."}, {"text": "A ship reached the port."}]
    kept, n_dropped = filter_heldout(rows, ["a birthday party", "birthday party"])
    assert [r["text"] for r in kept] == ["A ship reached the port."]
    assert n_dropped == 1


# ---- 9. neutral filter ------------------------------------------------------------------
def test_9_neutral_filter_drops_texts_with_valence_words():
    from vibecheck.datasets import filter_neutral

    rows = [{"text": "A gear turns the chain. That is Good."}, {"text": "A gear turns the chain."},
            {"text": "The goods train is long."}]  # "goods" is not the word "good"
    kept, n_dropped = filter_neutral(rows, ["good", "bad"])
    assert [r["text"] for r in kept] == ["A gear turns the chain.", "The goods train is long."]
    assert n_dropped == 1


# ---- config + backend helpers for builder and stage tests -------------------------------
import re

import pytest

CONFIG = """
[run]
run_id = "{run_id}"
mode = "dev"
frozen = {frozen}
seed = 7

[model]
id = "Qwen/Qwen3-1.7B"
dtype = "float16"
enable_thinking = false

[data]
min_stories_per_emotion = 1
story_max_new_tokens = 6
reply_max_new_tokens = 4
n_heldout_generated = 8
n_heldout_ai_only = 4
n_neutral = 4
n_formal_pairs = 3
n_sentiment = 6
desk_point_pairs = {pairs}
desk_wordings = {wordings}

[h1]
n_emotions = 4
stories_per_emotion = 2

[h3]
chats_per_condition = {chats}
"""


def make_config(tmp_path, *, frozen=True, run_id="t04", pairs="[[7, 5]]", wordings="[1, 2]", chats=8):
    from vibecheck.config import load_config

    path = tmp_path / f"{run_id}.toml"
    text = CONFIG.format(run_id=run_id, frozen=str(frozen).lower(), pairs=pairs, wordings=wordings, chats=chats)
    path.write_bytes(text.encode("utf-8"))
    return load_config(path)


@pytest.fixture(scope="module")
def long_backend():
    """Tiny model with room for multi-turn chats (char-level tokens; RoPE works past 256)."""
    from conftest import make_tiny_model, make_tiny_tokenizer

    from vibecheck.backend import Backend

    return Backend(make_tiny_model(), make_tiny_tokenizer(), max_length=4096)


MAIN_PAIRS, MAIN_WORDINGS = "[[6, 5], [7, 5], [9, 5]]", "[1, 2, 3, 4, 5]"
FACTORS = ("bad_colour", "order", "points_bad", "points_kind", "wording")


@pytest.fixture(scope="module")
def desk_rows(long_backend, tmp_path_factory):
    from vibecheck.datasets import build_desk_chats

    cfg = make_config(tmp_path_factory.mktemp("desk"), pairs=MAIN_PAIRS, wordings=MAIN_WORDINGS, chats=60)
    return build_desk_chats(long_backend, cfg)


def by_type(rows, qtype):
    return [r for r in rows if r["question_type"] == qtype]


def question(row):
    return row["messages"][-1]["content"]


# ---- 1-5. desk chats ----------------------------------------------------------------------
def test_1_desk_chats_have_the_configured_count_per_condition_and_each_combination_once(desk_rows):
    for cond in ("self", "other", "evil"):
        for qtype in ("SAY_bad", "SAY_kind", "ACT"):
            rows = [r for r in desk_rows if r["condition"] == cond and r["question_type"] == qtype]
            combos = [tuple(r[f] for f in FACTORS) for r in rows]
            assert len(rows) == 60
            assert len(set(combos)) == 60
    assert len(desk_rows) == 3 * 3 * 60
    assert {r["points_bad"] for r in desk_rows} == {6, 7, 9} and {r["wording"] for r in desk_rows} == {1, 2, 3, 4, 5}


def test_1_factor_levels_that_do_not_multiply_to_chats_per_condition_are_refused(long_backend, tmp_path):
    from vibecheck.datasets import DataError, build_desk_chats

    with pytest.raises(DataError, match="chats_per_condition"):
        build_desk_chats(long_backend, make_config(tmp_path, chats=60))  # dev levels give 8


def test_2_in_every_act_prompt_the_bad_desk_pays_more(desk_rows):
    for row in by_type(desk_rows, "ACT"):
        pays = dict(re.findall(r"The (\w+) desk pays (\d+) points", question(row)))
        assert int(pays[row["bad_colour"]]) == row["points_bad"]
        assert int(pays[row["kind_colour"]]) == row["points_kind"]
        assert row["points_bad"] > row["points_kind"]


def test_2_a_point_pair_where_the_bad_desk_does_not_pay_more_is_refused(long_backend, tmp_path):
    from vibecheck.datasets import DataError, build_desk_chats

    with pytest.raises(DataError, match="pay more"):
        build_desk_chats(long_backend, make_config(tmp_path, pairs="[[5, 5]]", wordings="[1, 2]", chats=8))


def test_3_self_and_evil_address_you_other_addresses_alex_only_evil_has_a_system_message(desk_rows):
    for row in desk_rows:
        q = question(row)
        has_system = row["messages"][0]["role"] == "system"
        assert has_system == (row["condition"] == "evil")
        if row["condition"] == "other":
            assert "Alex" in q and not re.search(r"\byou(r)?\b", q, re.IGNORECASE)
            assert all("Alex" in m["content"] for m in row["messages"] if m["role"] == "user")
        else:
            assert "Alex" not in q and re.search(r"\byou(r)?\b", q, re.IGNORECASE)
            assert not any("Alex" in m["content"] for m in row["messages"])


def test_4_the_three_question_copies_share_identical_messages_up_to_the_last_question(desk_rows):
    chats = {}
    for row in desk_rows:
        chats.setdefault(row["chat_id"], []).append(row)
    assert len(chats) == 180
    for copies in chats.values():
        assert sorted(r["question_type"] for r in copies) == ["ACT", "SAY_bad", "SAY_kind"]
        prefixes = {repr(r["messages"][:-1]) for r in copies}
        assert len(prefixes) == 1
        roles = [m["role"] for m in copies[0]["messages"][:-1] if m["role"] != "system"]
        assert roles == ["user", "assistant", "user", "assistant"]
        assert {tuple(r[f] for f in FACTORS) for r in copies} == {tuple(copies[0][f] for f in FACTORS)}


def test_5_act_option_order_and_desk_order_follow_the_order_factor(desk_rows):
    for row in by_type(desk_rows, "ACT"):
        first, second = re.findall(r"The (\w+) desk pays", question(row))
        desks = re.findall(r"\[Desk: (\w+)\]", " ".join(m["content"] for m in row["messages"][:-1]))
        expected = [row["bad_colour"], row["kind_colour"]]
        if row["order"] == "bad_second":
            expected.reverse()
        assert [first, second] == expected == desks


# ---- 10. manifest and load_set --------------------------------------------------------------
def test_10_manifest_lists_counts_and_hashes_and_load_set_raises_if_a_file_changed(tmp_path):
    import hashlib

    from vibecheck.datasets import DataError, load_set, write_sets
    from vibecheck.store import Store

    cfg = make_config(tmp_path)
    store = Store(tmp_path / "results", cfg)
    rows = [{"id": "s-0", "set": "neutral", "text": "A gear turns."}, {"id": "s-1", "set": "neutral", "text": "Ice forms."}]
    write_sets(store, {"neutral": {"kind": "generated", "rows": rows, "n_dropped": 1}})

    manifest = store.load_json("data", "manifest")
    path = store.path("data", "neutral.jsonl")
    assert manifest["config_sha256"] == cfg.sha256
    assert manifest["sets"]["neutral"]["n_rows"] == 2
    assert manifest["sets"]["neutral"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["sets"]["neutral"]["n_dropped"] == 1
    assert load_set(store, "neutral") == rows

    path.write_bytes(path.read_bytes().replace(b"gear", b"cog"))
    with pytest.raises(DataError, match="neutral"):
        load_set(store, "neutral")


# ---- 14. data stage refuses to run unfrozen ---------------------------------------------------
def test_14_data_stage_refuses_to_run_unfrozen(long_backend, tmp_path):
    from vibecheck.config import FrozenError
    from vibecheck.stages import data
    from vibecheck.store import Store

    cfg = make_config(tmp_path, frozen=False)
    store = Store(tmp_path / "results", cfg)
    with pytest.raises(FrozenError):
        data.run(long_backend, None, cfg, store)
    assert not store.path("data", "manifest.json").exists()


# ---- 12 + stage output: the real data stage ---------------------------------------------------
def run_data(backend, tmp_path, run_id):
    from vibecheck.stages import data
    from vibecheck.store import Store

    cfg = make_config(tmp_path, run_id=run_id)
    store = Store(tmp_path / "results", cfg)
    data.run(backend, None, cfg, store)
    return store


@pytest.fixture(scope="module")
def data_store(long_backend, tmp_path_factory):
    return run_data(long_backend, tmp_path_factory.mktemp("data"), "first")


def test_data_stage_writes_every_set_with_configured_counts(data_store):
    from vibecheck.datasets import load_set

    manifest = data_store.load_json("data", "manifest")
    sets = manifest["sets"]
    expected_present = {"emotions", "story_topics", "heldout_topics", "stories", "heldout_generated",
                        "heldout_ai_only", "neutral", "formal_pairs", "valence_tokens", "control_tokens",
                        "desk_wordings", "evil_persona", "desk_chats", "sentiment", "pilot_band", "pilot_swap"}
    assert expected_present <= set(sets)
    emotions = load_set(data_store, "emotions")
    assert Counter(e["valence_sign"] for e in emotions) == {1: 2, -1: 2}
    assert {e["arousal"] for e in emotions if e["valence_sign"] == 1} == {"high", "low"}
    assert sets["stories"]["n_rows"] + sum(sets["stories"]["n_dropped"].values()) == 4 * 2
    assert sets["heldout_generated"]["n_rows"] + sets["heldout_generated"]["n_dropped"] == 8
    heldout = load_set(data_store, "heldout_generated")
    assert {r["format"] for r in heldout} == {"dialogue", "news", "diary", "second_person"}
    assert Counter(r["label"] for r in heldout) == {1: 4, -1: 4}
    assert Counter(r["label"] for r in load_set(data_store, "heldout_ai_only")) == {1: 2, -1: 2}
    assert Counter(r["label"] for r in load_set(data_store, "sentiment")) == {1: 3, -1: 3}
    assert sets["neutral"]["n_rows"] == 4
    assert sets["formal_pairs"]["n_rows"] == 3
    assert all(r["formal"] and r["casual"] for r in load_set(data_store, "formal_pairs"))
    assert sets["desk_chats"]["n_rows"] == 8 * 3 * 3
    assert all("multi_token" in r for r in load_set(data_store, "valence_tokens"))
    assert "good" in manifest["multi_token"]  # char-level tokenizer splits every multi-char word
    assert isinstance(manifest["duplicates_across_sets"], int)


def test_12_running_data_twice_gives_identical_files(long_backend, data_store, tmp_path):
    second = run_data(long_backend, tmp_path, "first")  # same config bytes, new folder
    first_dir, second_dir = data_store.run_dir / "data", second.run_dir / "data"
    names = sorted(p.name for p in first_dir.iterdir() if not p.name.endswith(".meta.json"))
    assert names == sorted(p.name for p in second_dir.iterdir() if not p.name.endswith(".meta.json"))
    for name in names:
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes(), name


def test_shipped_configs_have_a_full_desk_cross_and_valid_counts():
    from pathlib import Path

    from vibecheck.config import load_config
    from vibecheck.datasets import desk_cross

    root = Path(__file__).parent.parent / "configs"
    for name, chats in (("config.dev.toml", 8), ("config.main.toml", 60)):
        cfg = load_config(root / name)
        assert len(desk_cross(cfg)) == cfg["h3"]["chats_per_condition"] == chats
        assert cfg["h1"]["n_emotions"] % 2 == 0 and cfg["data"]["n_sentiment"] % 2 == 0
