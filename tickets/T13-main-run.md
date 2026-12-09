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
- [ ] Total Modal usage recorded (within the $27 cap; entrypoint budget check refuses any call that could pass it; overview §6).
- [ ] Results noted as **function, not feeling** (fixed caveat block present).
- [ ] Ticket comments record anything that went differently from the specs.
