# T08: Erases for runs A–E, doses, ceiling, fluency gate

**Spec:** [05-h3-interventions](../specs/05-h3-interventions.md) (erase operator, runs, dose ceiling, order inside the stage)
**Blocked by:** T02, T07
**Status:** resolved
**Type:** task · **Size:** L · **Runs on:** CPU (toy tensors + tiny model + toy lens)

## What to build
The erase operator `h − α·Q(Qᵀh − m)` with neutral means m computed per model layer. Edits for every run variant: A, B@α (α ∈ `h3.doses`), C@α matched-norm random (3 seeded directions, same at each dose), D, E. Mapping of model layers to the nearest lens layer at or below. The dose ceiling (J-style top-10 reference erase measured with a measure-only hook; doses at or above it dropped, α = 1 always runs and is flagged). Skipped-run logic for undefined u_J / u_nonJ. The fluency gate: a failing extra dose is dropped; a failing base variant stops the stage.

## Tests to write first
1. After erase (α = 1): Qᵀh = m; the orthogonal part is unchanged.
2. m = 0, r = 1 → plain projection (result ⟂ u); erase is idempotent at α = 1.
3. α = 2 mirrors the component around neutral.
4. E's basis is orthonormal and contains v.
5. ‖C_α(h) − h‖ = ‖B@α(h) − h‖ at every toy position; C_α = α·C_1 in size; directions reproducible and distinct.
6. Edits only touch `band.ablate_layers` (outputs before the first edited layer equal baseline).
7. Reference erase equals projection onto the top-10 lens vectors; the measure-only hook changes nothing.
8. Ceiling: α = 2 dropped when above; α = 1 runs and is flagged even when above.
9. Fluency gate: a huge-vector edit fails; failing extra dose dropped, failing base variant stops.
10. u_J undefined at all layers → B and C absent and listed in the report.

## Done when
- [x] All tests pass on CPU.
- [x] Every variant is built from saved H1/H2 artifacts only (no recomputation of directions).

## Comments
- 2026-11-29: Done test-first. Pure module `src/vibecheck/erases.py`; `tests/test_erases.py` = 27 CPU tests (ticket tests 1–10 + per-layer skip, dose refusal, empty fluency outputs, strict-JSON report, `prepare` end to end on the tiny model: all 15 variants). Full suite: **216 passed, 2 deselected**. 5 mutations each fail a test. **Interface for T09:** `variants, report = erases.prepare(backend, lens, config, store)` → `variants`: list of `Variant(run, dose, random_dir, edit)` (A first; `edit` is a Backend `Edit`, None for A; `.name` like `B@1.5`, `C@2#0`); `report`: dict for `h3/report.json` (`hook`, `layers` per model layer with block, lens layer, m values; `run_model_layers`; `skipped`; `ceiling`; `fluency`; `variants`). A failing base variant raises `erases.FluencyFailed`; `e.report` = the report so far, `e.result` = gate numbers. T09 writes the report, then re-raises. New config key `h3.n_fluency_prompts` (dev 4, main 20). Decisions: `tracker.md` §3.
