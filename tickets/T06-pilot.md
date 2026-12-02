# T06: Pilot stage (P1–P6)

**Spec:** [04-jlens-h2](../specs/04-jlens-h2.md) (Pilot)
**Blocked by:** T02, T03, T04 (static pilot sets)
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU (tiny model + toy lens)

## What to build
The `pilot` stage (runs unfrozen): P1 thinking-off check (records the template's empty think block), P2 model facts, P3 lens load + structure, P4 hook convention (block output vs. input), P5 workspace band by the recall@25 rule, P6 France→China swap at α ∈ {1, 2} against a matched-norm random swap. Writes `pilot/report.json` with proposed `band.start`, `band.end`, `band.ablate_layers` (every model layer in the first third, mapped to the nearest lens layer at or below), `h1.read_layer`, `lens.hook`. In `main` a failed check stops the stage; in `dev` it becomes a warning. It **never** edits the config file.

## Tests to write first
1. Swap formula on toy vectors: h = 2·v_A + 0.5·v_B → 0.5·v_A + 2·v_B, the rest untouched.
2. Band rule on a toy recall curve picks the first layer ≥ 0.5 and the last ≤ 0.92 depth; none ≥ 0.5 → fail.
3. Hook check picks the right convention on a toy lens where only one is correct.
4. `ablate_layers` covers every model layer in the first third of the band, each mapped to the nearest lens layer at or below it.
5. Swap success needs a China keyword and no France keyword.
6. In `main` a failed check stops with a clear message; in `dev` it is logged as a warning and the stage completes.
7. The config file is unchanged after the pilot.
8. *(`@pytest.mark.gpu`, run in T12)* On the real model the report has every field.

## Done when
- [x] All CPU tests pass; smoke test runs the real `pilot` stage.
- [x] Thresholds (⚠️) come from config, not code.

## Comments
- 2026-11-28: Done test-first. Pure rules in `src/vibecheck/pilot.py`, stage in `stages/pilot.py`. `tests/test_pilot.py` = 30 CPU tests (ticket tests 1–7 + recall@k, swap verdict, edit-layer shift, seeded control, needs backend/lens) + test 8 as a `gpu` placeholder (T12). Smoke test runs the real `pilot` with the tiny backend + identity lens. Full suite: **138 passed, 2 deselected** (`.venv/Scripts/python -m pytest -q`). Decisions + 2 open items: `tracker.md` §3/§5.
