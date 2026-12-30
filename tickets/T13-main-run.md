# T13: Main run on Qwen3.6-27B and final analysis

**Spec:** overview §6, [02](../specs/02-datasets.md)–[06](../specs/06-analysis.md)
**Blocked by:** T12 **and** the researcher's freeze (`frozen = true`)
**Status:** ready-for-human (researcher launches each stage; agent checks outputs)
**Type:** task · **Size:** M · **Runs on:** Modal A100 80 GB (data, h1, h2, h3), local CPU (analysis)

## What to build
The real experiment, one stage at a time in order: `data` → `h1` → `h2` → `h3` on Modal, then `analysis` locally on the copied results. Check each stage's report before starting the next.

## Stop rules (from overview §6)
| After | Rule |
|---|---|
| data | manifest counts must match config |
| h1 | fail → still continue, flagged |
| h2 | "not on the whiteboard" is valid (D2) → continue |
| h3 | a base variant fails fluency → stop and report; failing extra dose → dropped |

## Tests / checks first
1. Before each stage: config hash in the run folder equals the frozen config's hash.
2. After each stage: artifacts copied to the project results folder with matching hashes.

## Done when
- [ ] `analysis/results.md` and `results.json` exist for the main run (no DEV banner), with the §11 row, §13 level and dose-response flag.
- [ ] Total Modal usage recorded (within the $29 cap; entrypoint budget check refuses any call that could pass it; overview §6).
- [ ] Results noted as **function, not feeling** (fixed caveat block present).
- [ ] Ticket comments record anything that went differently from the specs.

## Comments
- 2026-12-25 (relayed from a side chat with the researcher, 2026-12-25; details in tracker §3 and §5):
  - Run with band 54–57 as pre-registered. **Do not start yet** (researcher: "Don't start the run yet").
  - "No effect" on this band is weak evidence (4 layers, erase only 54–55): no conclusion before the middle-layer check.
  - Middle-layer check (~layer 42) wanted: exploratory, labelled, fixed before running. Designed 2026-12-25: `specs/07-middle-layers.md`; prompts and code must be locked before the main run.
  - 0% recall at layers 49–51 must be explained. No method chosen.
  - Next runs: chats from Wikipedia text, and feeling/reasoning prompts instead of simple facts. Not designed.
- 2026-12-25 (relayed from a side chat with the researcher, 2026-12-25): middle check uses our own lens-fit prompts, fixed before running and labelled so; published sets later as a separate extra check, side by side. This main run keeps its pre-registered prompts; published sets only in a future run (own run_id, freeze, new credit). Sets and licences not checked. See tracker §3, §5.
- 2026-12-25 (researcher): before the main run, (1) full pilot again with 200 new prompts for P4, same thresholds; (2) add 3 random erases size-matched to E to H3 (spec 05/06, code, tests; before the freeze). See tracker §3, §5.
- 2026-12-26 (researcher): middle vs. late reading, no ranking, wording and claim fixed in `specs/07-middle-layers.md` ("Reading both results").
- 2026-12-26 (relayed from a side chat with the researcher): middle check gets an optional step 3 (B, C × 3, D), over the $27 cap for now; see `specs/07-middle-layers.md`.
- 2026-12-27 (researcher): **J++ Lens is the main lens** for H2, erases B, C-matching and D, and the middle-layer check; plain J-lens is a comparison only ([ADR 0001](../../docs/adr/0001-jpp-main-lens.md)). Thresholds unchanged. Not implemented yet; must be in before the freeze. Version E's definition is open (tracker §5). Write-up: disclose the switch after the first pilot.
- 2026-12-29: J++ loader and config done (main-003). Still to code before the freeze: 3 random erases matched to E, D's size control, middle-layer check.
- 2026-12-29 (researcher): trust checks for B and D, RE and RD coded and tested (spec 05). Still open before the freeze: erase layers in the config (with `band.erase_score`, new run_id), later check on 54-57 (plan rewrite and code).
- 2026-12-29 (researcher: "Yes to all"): config set to **main-004** with the erase layers (39–45 main, 54–57 later), all 19 PROPOSED numbers kept. Later check planned again (spec 07) and coded as stages `later` and `later_split`. Left before the main run: the freeze (researcher only), then `download` once under main-004.
- 2026-12-30 (researcher: "Yes, freeze it"): **main-004 frozen**, config hash `5fc80e59169169f7ffc862d631d45df45ab6682e15ac8c0addb4c2100dc2166f`. Next: main run in January, each paid call with the researcher's OK.
- 2026-12-30: main-004 `data`, `h1`, `h2`, `h3`, `analysis` done; results and caveats in the tracker. Open: researcher's decision on `later` (would stop by rule) and on a follow-up for the choice test and the order effect.
- 2026-12-30: `later` stopped by its rule; `later_split` not run. main-004 is complete, see [run-notes.md](../run-notes.md). Fixes go into a new run (researcher), not planned yet.
