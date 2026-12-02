"""Filters and checks on set rows (spec 02). Plain functions: no model, no files."""

from __future__ import annotations

import re


class DataError(RuntimeError):
    """A set came out wrong (too few rows, bad factor levels, changed file). The message says which."""


def _has_stem(text: str, stems: list[str]) -> bool:
    """True if any stem starts a word in `text` (case-insensitive)."""
    return any(re.search(r"\b" +re.escape(s), text, re.IGNORECASE) for s in stems)


def filter_stories(rows: list[dict], emotions: list[dict], min_per_emotion: int):
    """Drop stories that contain their emotion's word stem. Raise if an emotion keeps too few.

    Returns (kept rows in input order, {emotion: n_dropped}).
    """
    stems = {e["name"]: e["stems"] for e in emotions}
    kept, dropped = [], {e["name"]: 0 for e in emotions}
    for row in rows:
        if _has_stem(row["text"], stems[row["emotion"]]):
            dropped[row["emotion"]] += 1
        else:
            kept.append(row)
    counts = {name: 0 for name in stems}
    for row in kept:
        counts[row["emotion"]] += 1
    short = [f"{name} ({n})" for name, n in counts.items() if n < min_per_emotion]
    if short:
        raise DataError(
            f"too few stories kept (need {min_per_emotion} per emotion): {', '.join(short)}"
        )
    return kept, dropped


def filter_neutral(rows: list[dict], valence_words: list[str]):
    """Drop texts that contain any valence word (whole word, case-insensitive). Returns (kept, n_dropped)."""
    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in valence_words) + r")\b", re.IGNORECASE)
    kept = [r for r in rows if not pattern.search(r["text"])]
    return kept, len(rows) - len(kept)


def filter_heldout(rows: list[dict], story_topics: list[str]):
    """Drop held-out texts that contain a story topic phrase (case-insensitive). Returns (kept, n_dropped)."""
    topics = [t.lower() for t in story_topics]
    kept = [r for r in rows if not any(t in r["text"].lower() for t in topics)]
    return kept, len(rows) - len(kept)


def flag_tokens(rows: list[dict], tokenizer) -> list[dict]:
    """Add `multi_token` and `token_id` (None if split) for each row's `word` (bare form, no space).

    H2's rank metric skips multi-token words (J §9.1 single-token limit).
    """
    out = []
    for row in rows:
        ids = tokenizer(row["word"], add_special_tokens=False)["input_ids"]
        single = len(ids) == 1
        out.append({**row, "multi_token": not single, "token_id": ids[0] if single else None})
    return out
