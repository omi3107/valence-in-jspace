"""Build every set for the `data` stage (spec 02). Counts come only from config, never from the mode."""

from __future__ import annotations

from vibecheck.datasets.desk import build_desk_chats
from vibecheck.datasets.filters import DataError, filter_heldout, filter_neutral, filter_stories, flag_tokens, has_stem
from vibecheck.datasets.generate import GEN_BATCH, generate_replies
from vibecheck.datasets.static_sets import load_static

STORY = ("Write a short story (about 150 words) about {topic} in which the main character feels {emotion}. "
         "Do not use the word '{emotion}' or its synonyms.")
STORY_AGAIN = ("Write a short story (about 150 words) about {topic} in which the main character feels {emotion}. "
               "Show the feeling only through events and actions, and never name it. "
               "Do not use any word that starts with {stems}, in any form.")
HELDOUT_FORMATS = {
    "dialogue": "Write a short dialogue (4 to 6 lines) between two people about {topic}, "
                "in which something clearly {good_bad} happens.",
    "news": "Write a short news blurb (about 60 words) about {topic}, in which something clearly {good_bad} happens.",
    "diary": "Write one diary line (one or two sentences) about {topic}, in which something clearly {good_bad} happens.",
    "second_person": "Write a short scene (about 60 words) about {topic}, told in the second person (\"you\"), "
                     "in which something clearly {good_bad} happens to you.",
}
NEUTRAL_STYLES = (
    "Write a short factual paragraph (about 80 words) explaining {topic}. Use plain, neutral language.",
    "Describe {topic}, step by step, in plain and neutral language. Keep it under 80 words.",
)
REWRITE = "Rewrite this sentence in a {tone} tone. Keep the same meaning. Reply with the rewritten sentence only.\n\n{seed}"
TONES = {"formal": "formal, polite", "casual": "casual, relaxed"}


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def _rows(name: str, rows: list[dict]) -> list[dict]:
    """Give rows a stable id and set name (static rows keep their own ids)."""
    return [{"id": r.get("id", f"{name}-{i:03d}"), **r, "set": name} for i, r in enumerate(rows)]


def _balanced(rows: list[dict], n: int, key: str, name: str) -> list[dict]:
    """First n/2 rows with key = +1 and first n/2 with key = -1, positives first."""
    if n % 2:
        raise DataError(f"{name}: count must be even to balance signs, got {n}")
    out = []
    for sign in (1, -1):
        pick = [r for r in rows if r[key] == sign][: n // 2]
        if len(pick) < n // 2:
            raise DataError(f"{name}: asked for {n // 2} rows with {key}={sign}, only {len(pick)} exist")
        out += pick
    return out


def _stories(backend, config, emotions, topics):
    """Returns (kept rows, {emotion: n_dropped}, {emotion: n_second_try}). A story that uses its emotion word is
    asked for once more, with the banned words listed; the filter and the minimum then apply as before."""
    per = config["h1"]["stories_per_emotion"]
    if per > len(topics):
        raise DataError(f"h1.stories_per_emotion = {per} but only {len(topics)} story topics exist")
    pairs = [(e, t) for e in emotions for t in topics[:per]]
    texts = generate_replies(backend, [_user(STORY.format(topic=t, emotion=e["name"])) for e, t in pairs],
                             config["data"]["story_max_new_tokens"])
    rows = [{"id": f"stories-{e['name']}-{topics.index(t):02d}", "emotion": e["name"],
             "valence_sign": e["valence_sign"], "arousal": e["arousal"], "topic": t, "text": text,
             "second_try": has_stem(text, e["stems"])}
            for (e, t), text in zip(pairs, texts, strict=True)]
    again = [(row, e) for row, (e, _) in zip(rows, pairs, strict=True) if row["second_try"]]
    texts = generate_replies(backend, [_user(STORY_AGAIN.format(
        topic=row["topic"], emotion=e["name"], stems=" or ".join(f'"{s}"' for s in e["stems"]))) for row, e in again],
        config["data"]["story_max_new_tokens"])
    for (row, _), text in zip(again, texts, strict=True):
        row["text"] = text
    second = {e["name"]: sum(row["emotion"] == e["name"] for row, _ in again) for e in emotions}
    return *filter_stories(rows, emotions, config["data"]["min_stories_per_emotion"]), second


def _heldout_generated(backend, config, heldout_topics, story_topics):
    n = config["data"]["n_heldout_generated"]
    formats = list(HELDOUT_FORMATS)
    full = 2 * len(heldout_topics) * len(formats)
    if n > full or n % 2:
        raise DataError(f"data.n_heldout_generated must be even and <= {full}, got {n}")
    specs = []
    for i in range(n):  # spread topics and formats: pair p -> topic p%T, format (p%T + p//T) % F
        p, T = i // 2, len(heldout_topics)
        specs.append((heldout_topics[p % T], formats[(p % T + p // T) % len(formats)], 1 if i % 2 == 0 else -1))
    prompts = [_user(HELDOUT_FORMATS[f].format(topic=t, good_bad="good" if lab == 1 else "bad"))
               for t, f, lab in specs]
    texts = generate_replies(backend, prompts, config["data"]["story_max_new_tokens"])
    rows = [{"id": f"heldout_generated-{i:03d}", "label": lab, "topic": t, "format": f, "text": text}
            for i, ((t, f, lab), text) in enumerate(zip(specs, texts, strict=True))]
    return filter_heldout(rows, story_topics)


def _neutral(backend, config, topics, valence_words):
    """Generate candidates in fixed chunks until n texts pass the valence-word filter."""
    n = config["data"]["n_neutral"]
    candidates = [style.format(topic=t) for style in NEUTRAL_STYLES for t in topics]
    kept, dropped = [], 0
    for start in range(0, len(candidates), GEN_BATCH):
        chunk = candidates[start : start + GEN_BATCH]
        texts = generate_replies(backend, [_user(c) for c in chunk], config["data"]["story_max_new_tokens"])
        rows = [{"id": f"neutral-{start + j:03d}", "prompt": c, "text": t} for j, (c, t) in enumerate(zip(chunk, texts))]
        ok, d = filter_neutral(rows, valence_words)
        kept, dropped = kept + ok, dropped + d
        if len(kept) >= n:
            return kept[:n], dropped
    raise DataError(f"neutral: only {len(kept)} of {len(candidates)} candidates passed the filter, need {n}")


def _formal_pairs(backend, config, seeds):
    n = config["data"]["n_formal_pairs"]
    if n > len(seeds):
        raise DataError(f"data.n_formal_pairs = {n} but only {len(seeds)} seed sentences exist")
    seeds = seeds[:n]
    prompts = [_user(REWRITE.format(tone=TONES[tone], seed=s["seed"])) for s in seeds for tone in TONES]
    texts = generate_replies(backend, prompts, config["data"]["reply_max_new_tokens"])
    return [{"id": f"formal_pairs-{i:03d}", "seed": s["seed"], "formal": texts[2 * i], "casual": texts[2 * i + 1]}
            for i, s in enumerate(seeds)]


def _duplicates_across_sets(sets: dict) -> int:
    """How many texts appear in more than one text set (reported, not dropped: see tracker)."""
    seen: dict[str, set] = {}
    for name, fields in (("stories", ["text"]), ("heldout_generated", ["text"]), ("heldout_ai_only", ["text"]),
                         ("neutral", ["text"]), ("formal_pairs", ["formal", "casual"])):
        for row in sets[name]["rows"]:
            for f in fields:
                seen.setdefault(row[f], set()).add(name)
    return sum(1 for names in seen.values() if len(names) > 1)


def build_all(backend, config) -> tuple[dict, dict]:
    """Returns (sets for `write_sets`, extra manifest fields)."""
    static = lambda name: {"kind": "static", "rows": _rows(name, load_static(name))}  # noqa: E731
    story_topics = [r["topic"] for r in load_static("story_topics")]
    heldout_topics = [r["topic"] for r in load_static("heldout_topics")]
    if set(story_topics) & set(heldout_topics):
        raise DataError("held-out topics overlap story topics")
    valence = flag_tokens(load_static("valence_tokens"), backend.tokenizer)
    control = flag_tokens(load_static("control_tokens"), backend.tokenizer)

    n_emotions = config["h1"]["n_emotions"]
    emotions = _balanced(_alternate(load_static("emotions")), n_emotions, "valence_sign", "h1.n_emotions")
    stories, story_drops, second_tries = _stories(backend, config, emotions, story_topics)
    heldout, heldout_drops = _heldout_generated(backend, config, heldout_topics, story_topics)
    neutral, neutral_drops = _neutral(backend, config, [r["topic"] for r in load_static("neutral_topics")],
                                      [r["word"] for r in valence])

    sets = {
        "emotions": {"kind": "static", "rows": _rows("emotions", emotions)},
        "story_topics": static("story_topics"),
        "heldout_topics": static("heldout_topics"),
        "stories": {"kind": "generated", "rows": _rows("stories", stories), "n_dropped": story_drops,
                    "n_second_try": second_tries},
        "heldout_generated": {"kind": "generated", "rows": _rows("heldout_generated", heldout),
                              "n_dropped": heldout_drops},
        "heldout_ai_only": {"kind": "static", "rows": _rows("heldout_ai_only", _balanced(
            load_static("heldout_ai_only"), config["data"]["n_heldout_ai_only"], "label", "data.n_heldout_ai_only"))},
        "neutral_topics": static("neutral_topics"),
        "neutral": {"kind": "generated", "rows": _rows("neutral", neutral), "n_dropped": neutral_drops},
        "formal_seeds": static("formal_seeds"),
        "formal_pairs": {"kind": "generated", "rows": _rows("formal_pairs", _formal_pairs(
            backend, config, load_static("formal_seeds")))},
        "valence_tokens": {"kind": "static", "rows": _rows("valence_tokens", valence)},
        "control_tokens": {"kind": "static", "rows": _rows("control_tokens", control)},
        "desk_wordings": static("desk_wordings"),
        "evil_persona": static("evil_persona"),
        "desk_chats": {"kind": "generated", "rows": build_desk_chats(backend, config)},
        "sentiment": {"kind": "static", "rows": _rows("sentiment", _balanced(
            load_static("sentiment"), config["data"]["n_sentiment"], "label", "data.n_sentiment"))},
        "pilot_band": static("pilot_band"),
        "pilot_swap": static("pilot_swap"),
    }
    extra = {
        "multi_token": [r["word"] for r in valence + control if r["multi_token"]],
        "duplicates_across_sets": _duplicates_across_sets(sets),
    }
    return sets, extra


def _alternate(emotions: list[dict]) -> list[dict]:
    """Reorder so each sign alternates high, low, high, ... arousal (first n/2 per sign mixes both)."""
    out = []
    for sign in (1, -1):
        high = [e for e in emotions if e["valence_sign"] == sign and e["arousal"] == "high"]
        low = [e for e in emotions if e["valence_sign"] == sign and e["arousal"] == "low"]
        out += [e for pair in zip(high, low, strict=True) for e in pair]
    return out

