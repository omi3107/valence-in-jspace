# 03 — H1: find the valence direction (the "mood meter")

> **Status:** ready-for-agent · **Implements:** D3, H1, §9 Step 1 · **Depends on:** 01, 02 · **Used by:** 04, 05, 06

## Goal
Build the valence direction **v** at each workspace-band layer with the emotions-paper method (emotion vectors → top principal component), plus a control-concept direction, and test on held-out situations whether v separates good from bad.

## Problem Statement
H2 and H3 are only meaningful if there is a real, stable valence direction to look for and erase. The researcher needs that direction built with the **same method as Anthropic's emotions paper** (D3), so the results can be compared. They also need a fair test that it works on **new** situations, not just the stories it was built from (H1: "No stable direction across new situations" counts against).

## Solution
For each band layer, average the residual over each story's tokens, average per emotion, subtract the overall mean → 24 emotion vectors. The top principal component of these = v, signed so that positive emotions score higher. Test: score held-out scenes by projecting onto v; a threshold fitted on the training stories must classify held-out scenes well. Build the control direction ("formal tone") the same way, so H2 can compare.

## User Stories
1. As a researcher, I want emotion vectors computed as "mean for this emotion − overall mean", so that the method matches the emotions paper (D3).
2. As a researcher, I want valence = the top principal component of the emotion vectors, so that it's the paper's direction and not a probe I trained.
3. As a researcher, I want v's sign fixed so positive emotions project higher, so that "erase" and "higher = better" mean the same thing in every layer.
4. As a researcher, I want to know how much variance PC1 explains, so that I can tell whether valence is the dominant axis.
5. As a researcher, I want the correlation between each emotion's PC1 score and its valence sign, so that I can check PC1 really is valence, not intensity.
6. As a researcher, I want v at every band layer, so that H2 and H3 can use the right direction at each layer.
7. As a researcher, I want held-out accuracy reported at one pre-registered read layer, so that I'm not picking the best layer after seeing results.
8. As a researcher, I want accuracy split by held-out subset (generated vs. AI-only, and by format), so that I see where v fails.
9. As a researcher, I want a bootstrap confidence interval on held-out accuracy, so that "works" means more than one lucky number.
10. As a researcher, I want a control direction (formal − casual) at the same layers, so that H2 can ask "is valence special?".
11. As a researcher, I want cosine similarity between v and the control direction reported, so that I know they aren't the same thing.
12. As a researcher, I want H1 marked pass/fail by a pre-registered rule, so that H1's result is not a judgement call.
13. As an implementing agent, I want token positions after a fixed skip used for averaging, so that the chat template tokens don't dominate the mean.
14. As an implementing agent, I want the whole method as pure functions on tensors, so that I can test it on toy data with a known answer.

## Implementation Decisions

### Inputs / outputs
| | What | Shape / type |
|---|---|---|
| In | `stories` (02), `emotions` (02), `heldout_generated` + `heldout_ai_only` (02), `formal_pairs` (02) | JSONL rows |
| In | band layers ℒ = the **lens layers** between `band.start` and `band.end` (pilot, spec 04); directions exist only where the lens does | list[int] |
| Out | `h1/directions.safetensors`: `valence/<ℓ>` [d], `control/<ℓ>` [d] (unit vectors, float32), `emotion_vectors/<ℓ>` [24, d] | safetensors |
| Out | `h1/report.json`: per layer: PC1 explained variance, sign correlation, cos(v, control); at `h1.read_layer`: held-out accuracy (all, per subset), 95% CI, threshold, pass/fail | JSON |

### Method (per layer ℓ ∈ ℒ)
1. **Story activation.** Each story is fed as a **user message** built with `build_prompt` (no generation prompt). Take residuals at layer ℓ (read at the pilot's `lens.hook` point, same as the pilot and H2: `block_input` → output of block ℓ−1), average over the story's own tokens from token `h1.skip_tokens` (⚠️ 10) onward. Template tokens are excluded. Result `a_s ∈ ℝ^d`.
2. **Emotion means.** `m_e = mean(a_s for stories s of emotion e)`.
3. **Emotion vectors.** `ē = mean_e(m_e)` (mean over emotions, so each emotion counts equally); `e_e = m_e − ē`. Stack → `E ∈ ℝ^{24×d}`.
4. **PCA.** SVD of E (already centred by step 3): `E = U S Wᵀ`. PC1 = first row of Wᵀ → unit vector `w₁`. Explained variance = `S₁² / Σ S_i²`.
5. **Sign.** Score per emotion `z_e = e_e · w₁`. If `corr(z_e, valence_sign_e) < 0`, flip: `v_ℓ = −w₁`, else `v_ℓ = w₁`. Report the absolute correlation as "sign correlation".
6. **Control direction.** `c_ℓ = unit(mean(a_formal) − mean(a_casual))`, same averaging as step 1.

### H1 test (at `h1.read_layer` only; other layers reported, not tested)
- Score = `a · v`. Threshold `θ` = midpoint between the mean score of positive-emotion stories and of negative-emotion stories (training data only).
- Predict `+1` if score > θ. Accuracy on all held-out rows (generated + AI-only).
- 95% CI: bootstrap over held-out rows (`analysis.n_bootstrap`, seed from config).
- **Pass rule (pre-registered):** accuracy ≥ `h1.probe_min_accuracy` (⚠️ 0.80) **and** CI lower bound > 0.5 **and** sign correlation ≥ ⚠️ 0.7.
- `h1.read_layer` = the band layer nearest 2/3 of model depth (set in pilot, frozen). Emotions-paper-style mid-late layer; chosen before seeing H1 results.

### Config keys
`h1.read_layer`, `h1.skip_tokens`, `h1.probe_min_accuracy`, `h1.min_sign_corr`, `analysis.n_bootstrap`, `seed`.

### Edge cases
- A story shorter than `skip_tokens` → use all its tokens and count it in the report.
- An emotion with zero kept stories → impossible after 02's filter check, but assert anyway.
- PC1 explains little variance (e.g. < 20%) → not a failure by itself; report it. The sign-correlation rule catches "PC1 is not valence".
- Ties at θ → predict −1 (fixed rule).
- v and control nearly parallel (|cos| > 0.5) → warning in the report; H2's comparison becomes weak.

## Testing Decisions
Test pure functions on **toy tensors with a planted answer**, then one tiny-model run for shapes.

**Acceptance criteria:**
1. Toy data: 6 "emotions" whose means differ along one planted direction d* (± by valence sign) plus noise in other dimensions → recovered v has |cos(v, d*)| > 0.95.
2. Sign rule: if the planted direction is flipped, v flips too, so positive emotions still score higher.
3. Emotion vectors sum to the zero vector (equal-weight centring).
4. Explained variance is in [0, 1] and equals 1 when all emotion vectors lie on one line.
5. Averaging excludes template tokens and the first `skip_tokens` story tokens (check with a toy residual tensor where those positions hold huge values: they must not change the mean).
6. Held-out accuracy on toy data with perfectly separable scores = 1.0; with labels shuffled ≈ 0.5.
7. Threshold is computed from training stories only (changing held-out data doesn't change θ).
8. Ties at θ predict −1.
9. Bootstrap CI is reproducible with the same seed and contains the point estimate.
10. All saved directions are unit norm (tolerance 1e-5) and float32.
11. Pass/fail follows the rule exactly at the boundaries (accuracy = 0.80 passes; 0.79 fails).
12. Tiny-model run writes `h1/directions.safetensors` with one `valence/<ℓ>` per band layer and a schema-valid report.

**Modules tested:** emotion vectors, PCA + sign, control direction, probe test. **Prior art:** none yet.

## Out of Scope
- Arousal (PC2) analysis: belongs to H4 (described only).
- Training any classifier probe (logistic regression). D3 uses the PC, not a probe. The "probe" here is only a projection plus a threshold.
- Choosing the read layer from results.

## Further Notes
- The emotions paper used more emotions and stories on Claude Sonnet 4.5. We use a budget-sized version on Qwen; numbers won't match one-to-one.
- Peiris 2026's worry (vectors track "what situation is this") is addressed by the AI-only held-out set here and by the controls in 05.
