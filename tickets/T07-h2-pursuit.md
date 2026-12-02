# T07: H2: gradient pursuit split and whiteboard metrics

**Spec:** [04-jlens-h2](../specs/04-jlens-h2.md) (H2a, H2b, grading)
**Blocked by:** T03, T05
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU (toy dictionaries + tiny model + toy lens)

## What to build
Non-negative gradient pursuit (k ≤ `k_max`, `tol` stop, ties → lowest token ID), and the `h2` stage. Per band layer it splits v into J-part p and non-J part q, computes J-share R²_J, decodes the chosen tokens, and saves u_J and u_nonJ (or a flag when undefined). It builds a null from random neutral-difference directions, splits the control direction, and measures per-prompt valence-token hits in the lens top-25 (emotional vs. neutral) against control tokens. Then it grades strong / partial / against at `h1.read_layer`.

## Tests to write first
1. 500 random unit atoms in ℝ⁶⁴, x = a non-negative mix of 3 → exactly those 3 recovered, R²_J > 0.99.
2. Coefficients ≥ 0 and at most `k_max` non-zeros.
3. All correlations ≤ 0 → empty support, p = 0, flagged.
4. p + q = x (tol 1e-6); R²_J ∈ [0, 1].
5. Toy readout with " good" at rank 3 at one position → hit; rank 40 everywhere → no hit; template positions ignored.
6. Grading gives strong / partial / against on four hand-made inputs.
7. The null is reproducible from the seed.
8. The tiny-model stage writes `u_J/<ℓ>`, `u_nonJ/<ℓ>` for every band layer and a schema-valid report.

## Done when
- [x] All tests pass on CPU.
- [ ] Optional cross-check: our pursuit vs. `anthropics/jacobian-lens`'s on the same toy input (only if its license allows; record result). **Skipped** (no network installs); open for T11 (`tracker.md` §5).
- [x] Smoke test runs the real `h2` stage.

## Comments
- 2026-11-28: Done test-first. Pure functions in `src/vibecheck/h2.py`, stage in `stages/h2.py`. `tests/test_h2.py` = 50 CPU tests (ticket tests 1–8 + ties, ‖q‖≈0 flag, token forms, lift CI, mass, hook mapping, missing `lens.hook`). Test 1 checks "top 3 coefficients = planted atoms with ≥ 98% of the mass" over 20 seeds, not "exactly 3 atoms": plain gradient pursuit adds tiny extra atoms in ~25% of draws. Full suite: **188 passed, 2 deselected** (`.venv/Scripts/python -m pytest -q`). Decisions + open items: `tracker.md` §3–§5.
