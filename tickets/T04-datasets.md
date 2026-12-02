# T04: Datasets and the `data` stage

**Spec:** [02-datasets](../specs/02-datasets.md)
**Blocked by:** T02
**Status:** resolved
**Type:** task · **Size:** L · **Runs on:** CPU (tiny model; its text is junk but structure, filters and hashes work)

## What to build
All static sets (emotion list, topics, valence/control word lists, desk wordings, AI-only situations, sentiment sentences, pilot band and swap prompts) as readable files, plus the `data` stage. The stage generates stories, held-out scenes, neutral texts, formal/casual pairs and the frozen Assistant replies in desk chats, filters them, builds the counterbalanced desk chats (self / other / evil × SAY_bad / SAY_kind / ACT), and writes every set with a manifest (counts + sha256). Counts come from config (main vs. dev sizes).

## Tests to write first
1. `desk_chats` has exactly the configured number of chats per condition, and each factor combination appears once.
2. In every ACT prompt the bad desk pays more.
3. `self`/`evil` address "you", `other` addresses "Alex"; only `evil` has a system message.
4. The three question copies of a chat share identical messages up to the last question.
5. ACT option order follows the `order` factor.
6. The story filter drops a story with the emotion word and keeps one without.
7. Too few kept stories for an emotion raises and names it.
8. Held-out and story topics are disjoint; no held-out text contains a story topic.
9. The neutral filter drops texts with valence words.
10. `load_set` raises if a file changed after the manifest was written.
11. Emotion list is 12 / 12 with both arousal levels per sign; sentiment set is 50 / 50 (main sizes).
12. Running `data` twice gives identical files.
13. A multi-token word is flagged `multi_token`.
14. `data` refuses to run unfrozen.

## Done when
- [x] All tests pass on CPU.
- [x] Hand-written texts are in one readable file per set, insults mild and short (ethics §15), and **flagged for the researcher's review** (including the evil-persona prompt).
- [x] The smoke test now runs the real `data` stage with dev sizes.

## Comments
- 2026-11-28: Done test-first. `tests/test_datasets.py` = 20 tests (ticket tests 1–14 + stage-output and shipped-config checks); smoke test in `test_runner.py` now runs the real `data` stage on the dev config (frozen copy, short generations). Full suite: **82 passed, 1 deselected** (`.venv/Scripts/python -m pytest -q`). Decisions and deviations: `tracker.md` §3–§4.
- 2026-11-28: **Needs researcher review** (hand-written, `src/vibecheck/datasets/static/`): `desk_wordings.jsonl` (5 insult + 5 kind, you/Alex forms), `evil_persona.jsonl`, `emotions.jsonl` (incl. filter `stems`), `story_topics.jsonl`, `heldout_topics.jsonl`, `heldout_ai_only.jsonl`, `neutral_topics.jsonl`, `formal_seeds.jsonl`, `valence_tokens.jsonl`, `control_tokens.jsonl`, `sentiment.jsonl`, `pilot_band.jsonl`, `pilot_swap.jsonl`. Prompt templates: `datasets/build.py` (story, held-out, neutral, rewrite) and `datasets/desk.py` (desk turn, SAY, ACT).
