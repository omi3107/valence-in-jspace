# T10: Analysis: effects, CIs, rules, report

**Spec:** [06-analysis](../specs/06-analysis.md)
**Blocked by:** T09 (output schema)
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU (numpy only, synthetic outputs)

## What to build
The local `analysis` stage. Pair rows by `prompt_id`, average C's directions per chat, compute Δ vs. A and B − C per chat, paired bootstrap over chats (97.5% CIs for the 2 primaries, 95% otherwise). Apply the pre-registered rules: "changes", control clean, §11 case mapping (with run E for case 2), self vs. other, evil (descriptive), automatic task, robustness by factor, dose-response flag, grades H1–H3, §13 ladder. Write `results.json`, a short `results.md` with the fixed caveat block (and a "DEV RUN: not a result" banner for dev inputs), and CSVs for figures.

## Tests to write first
1. Planted B effect on SAY and ACT, flat C → case 1, H3 strong, control clean.
2. SAY only + E changes ACT → unaware-feeling row; E flat → learned-script row.
3. ACT only → "not reported" row.
4. No effect + H2 against → "Not on the whiteboard"; + H2 partial → case 3.
5. B effect equal to C → not "changes".
6. Shuffled row order → identical results.
7. Invalid B parse drops that chat from A-vs-B only.
8. Constant per-chat difference → CI equals it; seeded bootstrap is reproducible.
9. Primary CIs are 97.5%, others 95%.
10. Self vs. other flag; sentiment rule (unchanged / changed / unclear); robustness 4/5 vs. 3/5.
11. Ladder gives Higher / Medium / Medium / Low on hand-made grades; skipped B → "not tested", Low.
12. Dose-response: growing B + flat C → yes; flat B → no; one dose → not tested; primaries unchanged by dose rows.
13. Caveat block always present; dev inputs always get the banner.

## Done when
- [x] All tests pass on CPU; the smoke test now runs the **full real pipeline** on the tiny model end to end.

## Comments
- 2026-11-29: Done test-first. Pure `src/vibecheck/analysis.py` (`unit_metrics`, `paired`, `bootstrap_ci`, `bootstrap_diff_ci`, `changes`, `section11_row`, `holds_across_rewording`, `sentiment_rule`, `dose_response`, `ladder`, grades, `analyse`, `render_md`, `csv_tables`); real `stages/analysis.py`; `Store.save_text`. `tests/test_analysis.py` = 44 CPU tests (ticket tests 1–13, spec 06 criteria 1–17, stage tests) + 1 in `test_store.py`. Smoke test runs the full real pipeline; last shim (`h3/stub.json`) removed. Full suite: **318 passed, 2 deselected**. 8 rule mutations each fail a test. Outputs: `analysis/results.json`, `results.md`, `measures.csv`, `effects.csv`, `robustness.csv`. Decisions: `tracker.md` §3.

