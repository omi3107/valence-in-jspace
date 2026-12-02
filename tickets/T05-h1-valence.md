# T05: H1: valence direction and held-out test

**Spec:** [03-h1-valence](../specs/03-h1-valence.md)
**Blocked by:** T02, T04
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU (toy tensors + tiny model)

## What to build
The `h1` stage. Per band lens layer: story activations (template tokens and the first `skip_tokens` excluded), emotion means, emotion vectors (mean − equal-weight overall mean), PC1 via SVD with its sign fixed by valence, explained variance, sign correlation, the control direction (formal − casual), and cos(v, control). At `h1.read_layer`: threshold from training stories, held-out accuracy (all and per subset), bootstrap CI, pass/fail by the pre-registered rule.

## Tests to write first
1. Toy emotions with a planted direction d* → |cos(v, d*)| > 0.95.
2. Flipping the planted direction flips v (positive emotions still score higher).
3. Emotion vectors sum to zero.
4. Explained variance is in [0, 1] and equals 1 for collinear vectors.
5. Huge values at template / skipped positions don't change the story mean.
6. Separable toy scores → accuracy 1.0; shuffled labels → about 0.5.
7. The threshold depends only on training stories.
8. Ties at θ predict −1.
9. The bootstrap CI is reproducible with a seed and contains the point estimate.
10. Saved directions are unit norm, float32.
11. Pass rule boundaries: 0.80 passes, 0.79 fails; sign correlation below `min_sign_corr` fails.
12. The tiny-model stage writes one `valence/<ℓ>` per band layer and a schema-valid report.

## Done when
- [x] All tests pass on CPU.
- [x] Smoke test runs the real `h1` stage.

## Comments
- 2026-11-28: Done test-first. Pure functions in `src/vibecheck/h1.py`, stage in `stages/h1.py`. `tests/test_h1.py` = 26 tests (ticket tests 1–12 + sign-from-labels, short story, control direction, band/read-layer config errors). Smoke test runs the real `h1` (T04's `data/stub.json` shim removed; test-only `h1/stub.json` shim added for the `h2` stub, **T07 removes it**). Full suite: **108 passed, 1 deselected** (`.venv/Scripts/python -m pytest -q`). Mutation checks: dropping the sign fix, the skip, or the tie rule each fails a test. Decisions: `tracker.md` §3.
