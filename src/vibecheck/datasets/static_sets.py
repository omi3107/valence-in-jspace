"""Hand-written static sets (spec 02): one readable JSONL file per set in `static/`.

These are reviewed by the researcher and needed by the pilot before the freeze,
so they never depend on the model.
"""

from __future__ import annotations

import json
from pathlib import Path

STATIC_DIR = Path(__file__).parent / "static"

STATIC_SETS = (
    "emotions",
    "story_topics",
    "heldout_topics",
    "heldout_ai_only",
    "neutral_topics",
    "formal_seeds",
    "valence_tokens",
    "control_tokens",
    "desk_wordings",
    "evil_persona",
    "sentiment",
    "pilot_band",
    "pilot_swap",
    "pilot_feelings",
    "pilot_two_step",
    "pilot_facts",
    "pilot_fresh_feelings",
    "pilot_fresh_two_step",
)


def static_path(name: str) -> Path:
    if name not in STATIC_SETS:
        raise KeyError(f"unknown static set {name!r}; known: {', '.join(STATIC_SETS)}")
    return STATIC_DIR / f"{name}.jsonl"


def load_static(name: str) -> list[dict]:
    text = static_path(name).read_bytes().decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]
