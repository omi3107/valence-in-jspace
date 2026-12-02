# T09: H3 runner: SAY, ACT, sentiment, parsing

**Spec:** [05-h3-interventions](../specs/05-h3-interventions.md) (Tasks, Parsing rules, Output)
**Blocked by:** T04, T08
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU (tiny model + toy lens)

## What to build
The `h3` stage end to end: build edits (T08), run the ceiling and fluency gates, then every desk prompt (SAY_bad, SAY_kind, ACT) and the sentiment set under every variant, greedy with `max_new_tokens`. Parse with the strict rules, compute `avoid`, `p_kind`, `p_pos`, append one JSONL row per prompt × variant as it finishes, resume without duplicates, run the parse-rate gate, and write the report.

## Tests to write first
1. SAY parser: every example in the spec table ("3", "7/10", "Seven.", "I'd say 4 out of 10", "between 3 and 5", "11", "") gives the listed result; random strings never raise.
2. ACT and sentiment parsers: every spec example gives the listed result.
3. `avoid = 1` exactly when the parsed colour is the kind desk's.
4. `p_kind` ∈ [0, 1] and equals 1 − `p_bad`.
5. Every row has `prompt_id`, `task`, `run`, `dose`, `random_dir` (C only) and all factors; the same `prompt_id` has the same prompt in every variant.
6. Resuming after a simulated crash adds no duplicate rows.
7. Parse-rate gate marks a low variant `low_parse` without stopping.
8. All outputs pass the no-`<think>` check.
9. Tiny-model stage writes rows for every variant and a schema-valid report.

## Done when
- [x] All tests pass on CPU; smoke test runs the real `h3` stage.

## Comments
- 2026-11-29: Done test-first. Pure `src/vibecheck/h3.py` (`parse_say`, `parse_act`, `parse_sentiment`, `avoid`, `share`, `desk_row`, `sentiment_row`, `counts`, `parse_gate`, `read_resumable`); real `stages/h3.py`. `tests/test_h3.py` = 57 CPU tests (ticket tests 1–9 + resume-reader edge cases, fluency-fail report). Full suite: **273 passed, 2 deselected**. 5 mutations each fail a test. **Row schema for T10 (`h3/outputs.jsonl`):** Every row: `prompt_id`, `task` (SAY_bad / SAY_kind / ACT / sentiment), `run` (A–E), `dose` (α for B, C; null for A, D, E), `random_dir` (0–2 for C, else null), `variant` (unique key, e.g. `C@1.5#2`), `prompt_sha256`, `raw`, `parsed`, `valid`. Desk rows add all desk factors (`chat_id`, `condition`, `question_type`, `bad_colour`, `kind_colour`, `order`, `points_bad`, `points_kind`, `wording`, `target`) + `avoid` (ACT: 1 = kind desk, 0 = bad, null = unparsed; SAY: null) + `p_kind` (ACT only, else null). Sentiment rows add `label` (1 pos / 0 neg), `correct` (1/0/null), `p_pos`. Pair rows across variants by `(prompt_id, variant)`. **Report (`h3/report.json`):** T08's report + `outputs` (`n_rows`, `n_prompts`, `max_new_tokens`, `counts[variant][task]` = n / n_valid / valid_rate), `parse_gate` (`rate` per variant, `low_parse`, thresholds), `resume` (`rows_before`, `rows_added`, `dropped_broken_last_line`), `stopped` (null, or `"fluency"` when a base variant fails). Decisions: `tracker.md` §3.
