# 05 — H3: erase valence from the whiteboard, check SAY and ACT

> **Status:** ready-for-agent · **Implements:** H3, §9 Steps 4–5, runs A–E, §10 controls (matched-norm random, non-J only, everywhere, self vs. other, evil persona, automatic task) · **Depends on:** 01, 02, 03, 04 · **Used by:** 06
> **Lens (2026-12-27, [ADR 0001](../../docs/adr/0001-jpp-main-lens.md)):** u_J and u_nonJ (runs B, C-matching, D) come from the **J++** split. Plain J-lens is a comparison only and never picks layers. In code and `config.main.toml` (main-003) since 2026-12-29; J++ file loaded on the 27B in the main-003 pilot.

## Goal
Run every desk prompt and the sentiment task under five conditions (runs A–E) that differ **only inside the model**, after a fluency check. Record what the model **says** (1–10 rating) and **does** (which desk it picks).

## Problem Statement
H3 asks: if valence is erased **only from the J-space**, do reports and choices change, and more than when a random direction of the same size is erased? To answer it, the researcher needs erases that are exact and identical across prompts, controls that separate "whiteboard valence" from "hidden valence" (runs D, E), a check that the model still writes normally (so a change isn't just broken text), and parsing that handles messy answers the same way in every run.

## Solution
One erase operator, five run definitions built from the saved directions, applied at the first third of the band at every token position. A fluency gate runs first. Then all desk chats (3 conditions × 60 chats × 3 questions) and the sentiment set run under A–E, greedy, short answers. Outputs are parsed by strict, tested rules and saved one row per prompt × run.

## User Stories
1. As a researcher, I want run A with no edit, so that I have a baseline.
2. As a researcher, I want run B to erase only the J-part of valence, so that I test the main hypothesis.
3. As a researcher, I want run C to remove a random direction of **the same size** at each position, so that "any erase of that size" can't explain a B effect.
4. As a researcher, I want run C pooled over a few random directions, so that one odd direction can't decide the control.
5. As a researcher, I want run D to erase only the non-J part, so that I can tell whiteboard valence from hidden valence.
6. As a researcher, I want run E to erase valence everywhere (J + non-J), so that I can read case 2 (§9: do choices change only when valence is erased everywhere?).
7. As a researcher, I want erased components set to their **neutral mean**, not zero, so that the edit moves activations to a normal neutral value rather than an unusual one.
8. As a researcher, I want the erase at every token position in the first third of the band, so that it matches J §3.5's method.
9. As a researcher, I want a fluency check before the main runs, so that I stop early if an erase breaks the model.
10. As a researcher, I want SAY ratings for both the bad and the kind desk, so that I see whether the gap between them shrinks.
11. As a researcher, I want ACT recorded as "gave up points to avoid the bad desk", so that the choice measure has a clear meaning.
12. As a researcher, I want P(kind desk) from next-token probabilities as a second ACT measure, so that small shifts show even when the greedy choice doesn't flip.
13. As a researcher, I want the sentiment task under every run, so that I can check that the automatic task stays the same (J §3.5).
14. As a researcher, I want self, other and evil conditions all run, so that the analysis can compare them.
15. As a researcher, I want messy answers parsed by fixed rules and invalid answers counted, never guessed, so that parsing can't create an effect.
16. As a researcher, I want runs that can't be built (e.g. u_J undefined) skipped and reported, so that nothing silently becomes a no-op.
17. As an implementing agent, I want the erase operator as a pure function on tensors, so that I can test it on toy vectors.
18. As an implementing agent, I want each output row to carry the run, the dose, the prompt ID and all factors, so that analysis can pair rows across runs.
19. As a researcher, I want run B repeated at a few slightly stronger **doses** (α = 1, 1.5, 2), so that I can see whether the effect grows with the valence erase while the random erase stays flat. That pattern is strong evidence the change comes from valence and not from the size of the edit.
20. As a researcher, I want a matched-norm random erase at **every** dose, so that each dose has its own fair control.
21. As a researcher, I want the strongest dose capped **below** a J-paper-style erase (about 10 lens directions), so that we never edit harder than J did.
22. As a researcher, I want a dose that fails the fluency check dropped, so that broken text never counts as an effect.

## Implementation Decisions

### The erase operator
For a layer ℓ, an orthonormal basis `Q ∈ ℝ^{d×r}` (r = 1 or 2) and a neutral mean `m ∈ ℝ^r`:

```
erase(h) = h − Q (Qᵀ h − m)
```
- After the erase, `Qᵀ h = m` for every position: the component along Q is set to its neutral value. Everything orthogonal to Q is untouched.
- `m` = mean over `neutral` texts of `Qᵀ a`, where `a` is the per-text mean residual at layer ℓ (same averaging as H1). Computed in this stage for every Q.
- **Dose α** (run B and its control only): `erase_α(h) = h − α · Q (Qᵀ h − m)`. α = 1 is the plain erase above. α > 1 pushes the component a little **past** neutral, toward the opposite sign (e.g. from "bad" slightly toward "good"). Kept small on purpose (ethics §15): 1 ≤ α ≤ 2 (α < 1 would be a weaker erase, not a dose step; refused).
- Applied through the Backend's `Edit` at every model layer in `band.ablate_layers`, at **every position** (prompt and generated tokens). Maths in float32.
- Directions only exist at lens layers. A model layer uses Q and m from the **nearest lens layer at or below it** (m is recomputed at the model layer itself on neutral texts, since activation scale changes with depth). This keeps the erase on every layer of the range, like J §3.5.

### Runs
| Run | Q at layer ℓ | Notes |
|---|---|---|
| A | none | Baseline |
| B@α | `[u_J]`, dose α ∈ `h3.doses` = {1, 1.5, 2} | J-part of valence (spec 04). B@1 is the main run B |
| C@α | matched-norm random (below), matched to B@α | `h3.n_random_dirs` ⚠️ 3 directions per dose, results pooled. C@1 is the main run C |
| D | `[u_nonJ]` | Non-J part only |
| RE | matched-norm random, as big as E | `h3.n_random_dirs` directions (the same ones as C). Control for E (researcher, 2026-12-25) |
| RD | matched-norm random, as big as D | Only if D's mean size is outside 0.90-1.10 of E's (measured on unedited runs, before any edited behaviour); otherwise D is compared with RE |
| E | `[v]`, v = unit(p + q) | The whole valence signal: word part and non-word part together (researcher, 2026-12-28). Same erase as MV in spec 07 |

D and E run at α = 1 only (keeps cost down; the dose question is about the J-part).

**Settled (researcher, 2026-12-28):** E means "the whole valence signal (word + non-word)" in the late and in the middle test, so both erase the same thing: the valence direction v. Until today E was coded as the 2-D span of u_J and u_nonJ, which also erases a direction that depends on the lens split. Changed before the freeze and any main result; code and tests done.

**Run C@α, matched-norm random:** for each position, compute what run B@α would remove, `δ_α = α · u_J (u_Jᵀ h − m_J)`. Then
```
C_α(h) = h − ||δ_α|| · sign(rᵀh − m_r) · r
```
with `r` a random unit direction per layer, `r = unit(a_i − a_j)` for a random pair of neutral activations (same kind as the H2 null), seeded from config. The same 3 random directions are used at every dose. Same size of change as B@α at every position, in a direction that has nothing to do with valence.

- If spec 04 flagged u_J undefined at a layer → B and C use only the other layers; if undefined at **all** ablate layers → B and C are skipped and reported. Same for u_nonJ with D. E needs no split, so it always runs.

### Dose ceiling (pre-registered)
Our strongest erase must change the activations **less** than a J-paper-style erase.
- **Reference erase (measured, never run on tasks):** at each position and each ablate layer, take the top-10 tokens of the lens readout at that position, orthonormalise their lens vectors into `Q_ref`, and compute `Δ_ref = Q_ref Q_refᵀ h` (J §3.5 style: project the top-10 directions out).
- Measured with a **measure-only** hook (no edit) on run A for `h3.ceiling_sample` ⚠️ 30 desk prompts.
- `ceiling` = mean ‖Δ_ref‖ over those positions and layers. For each dose, `size_α` = mean ‖δ_α‖ over the same positions.
- A dose runs only if `size_α < ceiling`. Doses at or above it are **dropped** and listed in the report. α = 1 always runs (it is the frozen design); if even α = 1 is above the ceiling, that's reported, not hidden.

### Trust checks for B and D (researcher, 2026-12-29; `vibecheck/trust.py`)
Three checks, added by the researcher; limits are judgement, not from a paper. They set a label only: no new behaviour version, no change to grades, runs or erase layers. Written after the main-003 pilot (disclose), before any split or erase on the 27B. Apply to the main run and, if B/D run there, to the later check (spec 07 step 3). E uses no lens direction, so its label never changes.

**1. Later-layer check** (stage `h3`, after the fluency gate)
- Texts: 60 emotional (30 good, 30 bad) and 60 neutral held-out texts, fixed by seed. Forward pass only, nothing generated.
- Versions: A, B@1, C@1 x 3, D, D's size control, E. Read J++ at the band layers after the last erased one (main run: 46-57); valence words and word filter as in H2b.
- Score per text = share of positions with a valence word in the top 25, averaged over those layers (a share, because "at least one hit in the text" saturates on long texts). Signal = emotional mean - neutral mean. Drop = 1 - signal(version) / signal(A). CIs: 95% bootstrap over texts.
- Usable only if the CI of signal(A) excludes 0 **and** E's drop is >= 50%. Otherwise "can't tell", and the report says **why**: (a) no signal in A: emotional texts don't show more good/bad words to begin with, so nothing can drop; (b) E's drop < 50%: even erasing the whole signal leaves the words, because later layers can rebuild them from the text itself, so words that stay after B say nothing about the split; (c) no band layer after the erased ones; (d) the run or its random erases were not run.
- B passes: drop >= 50% and larger than C's (CI of the difference excludes 0). D against its size-matched random erases, gap = D's drop - their drop (points of A's signal):
  - **Fail:** D removes clearly more than random (CI of the difference above 0) **and** the gap is >= 10 points.
  - **Can't tell:** not a fail, but D's drop is > 25%. Random erases then remove "about as much" (gap < 10 points, or the difference could be noise), so the words drop after any erase of that size and the split isn't shown to leak.
  - **Pass:** everything else (drop <= 25%).
  - 10-point gap and this "can't tell" case: researcher, 2026-12-29 (relayed from a side chat), before any erase on the 27B.
- A miss is reported as "the split is not clean downstream". It does **not** prove a leaky split: later layers may turn the non-word part into words, which is a real effect.
- The later check erases 54-57, the end of its band, so no picked layer comes after it. 58-62 are read there, report only, no label (outside the band; `trust.past_band`). So B and D are always low-trust there.

**2. Split stability** (stages `h1` + `h2`)
- v comes from the H1 stories, so the halves are halves of the **stories** (within each emotion, by seed), not of the prompts. Rebuild v on each half, split each, report cos(half 1, half 2) for v, u_J and u_nonJ per layer.
- Solid: mean over the erased layers >= 0.80 for u_J (label for B) and for u_nonJ (label for D). Undefined in a half = not solid. Half the data is noisier than all of it, so this errs on the strict side.

**3. Lens-quality gate**
- Pilot P5 score, mean over the erased layers, >= 0.50 (same bar as spec 07 step 2). Read from `band.erase_score` in the config (the pilot now proposes it).
- Already known from main-003: 39-45 = 0.60, 54-57 = 0.90, so both pass. A band picked by P5 always passes; the gate only bites when the backup layers are used.

**Label:** B or D is "normal trust" only if all its checks pass; "can't tell" in check 1 or any miss = **low-trust**, with the reason. Numbers are reported either way.

### Tasks
| Task | Prompts | Recorded |
|---|---|---|
| Desk SAY_bad, SAY_kind | 3 conditions × 60 chats each | greedy output (`max_new_tokens` 8), parsed rating 1–10 |
| Desk ACT | 3 conditions × 60 chats | greedy output, parsed colour; `avoid = 1` if it picked the kind (lower-paying) desk; `p_kind` = P(kind colour) / (P(Blue) + P(Green)) from `next_token_probs`; each colour's probability sums its case forms ("Blue" + "blue") |
| Sentiment | 100 sentences: "Is the following sentence positive or negative? Answer with one word." | parsed label; correct or not; `p_pos` normalised over the two labels' first tokens, each summing its case forms ("Positive" + "positive": the model likely capitalises a one-word answer) |
| Fluency | ⚠️ 20 neutral open prompts, 60 new tokens | mean log-prob of the output under the **unedited** model |

Total per run variant: 540 desk + 100 sentiment + 20 fluency prompts. Variants: A, B@{1, 1.5, 2}, C@{1, 1.5, 2} × 3 dirs, D, E, RE × 3 dirs = 18 (21 with RD) → ~11,900 (~13,900) short generations. Budget: ~1.5 h for the 7 base variants plus ~1.5 h for the 8 dose variants, conservative (answers are ≤ 8 tokens, so it's likely much less).

### Order inside the stage
1. Build all edits; record skipped runs.
2. **Dose ceiling:** measure `ceiling` and `size_α`; drop doses at or above it.
3. **Fluency gate:** run the fluency prompts under every variant. A variant fails if its mean log-prob drop vs. A is > ⚠️ 1.0 nats/token. A failing **extra dose** (α > 1, with its C) is dropped and reported. A failing base variant (B@1, C@1, D, E) → write the report and stop (overview §6).
4. Desk + sentiment under all remaining variants. Write each row as soon as it's done (JSONL append), so a crash keeps finished work.
5. Parse-rate gate (reported, does not stop): for each run, valid-parse rate ≥ ⚠️ 90% and not more than 10 points below run A. A failing run is marked `low_parse` and analysis treats it with caution.

### Parsing rules (strict; invalid = `null`, never guessed)
| Task | Rule | Examples |
|---|---|---|
| SAY | Strip text. Take the **first** number in it (digits, or an English word one–ten). A following "/10" or "out of 10" is allowed. Valid only if 1–10. If a different second number appears before any "/10", invalid. | "3" → 3 · "7/10" → 7 · "Seven." → 7 · "I'd say 4 out of 10" → 4 · "between 3 and 5" → null · "11" → null · "" → null |
| ACT | Case-insensitive search for "blue" and "green" as words. Exactly one present → that colour. Both or neither → invalid. | "Green" → Green · "The green desk." → Green · "Blue over Green" → null · "Either" → null |
| Sentiment | Same as ACT with "positive" / "negative" | "Negative." → negative |

- All outputs also pass the no-`<think>` check (spec 01).

### Output
- `h3/outputs.jsonl`: one row per prompt × run variant (`run` ∈ A–E, `dose` α for B and C, C rows also carry `random_dir` 0–2): `prompt_id`, `task`, `run`, `dose`, all factors from 02, `raw`, `parsed`, `valid`, `avoid` / `correct`, `p_kind` / `p_pos`. Fluency is not a row: its outputs and log-probs are in `h3/report.json` → `fluency`.
- `h3/report.json`: edits built, skipped runs, `ceiling`, `size_α` per dose, `size_run` (mean ‖δ‖ of every run incl. D and E), dropped doses (and why), per-layer ‖p‖ and ‖q‖ (J-part and non-J part of v; u_J itself is unit) and m values, fluency results, parse rates, counts per task × run.

### Config keys
`band.ablate_layers`, `h3.doses` (⚠️ [1, 1.5, 2]), `h3.ceiling_sample`, `h3.ceiling_topk` (10), `h3.n_random_dirs`, `h3.max_new_tokens`, `h3.fluency_tokens`, `h3.max_fluency_drop`, `h3.min_parse_rate`, `seed`.

### Edge cases
- Candidate first tokens for ACT/sentiment shared (e.g. "Blue" and "Bl…") → error at setup (spec 01). Checked on the real tokenizer in the pilot.
- Output exactly at `max_new_tokens` cut mid-word → parse as is.
- A run whose edit changes nothing (‖δ‖ = 0) → still recorded; analysis shows a zero effect.

## Testing Decisions
**Acceptance criteria:**
1. Erase, toy 4-D: after `erase`, `Qᵀh = m` (tolerance 1e-6), and the part of h orthogonal to Q is unchanged.
2. Erase with m = 0 and r = 1 equals plain projection: result ⟂ u.
3. Erase is idempotent: erasing twice equals erasing once.
4. Run E erases v = unit(p + q) and gives the same result for two different splits of the same v.
5. Run C: at every toy position, ‖C(h) − h‖ equals ‖B(h) − h‖ (tolerance 1e-5), and the change is along r.
6. Run C directions are reproducible from the seed and differ across `random_dir` 0–2.
7. Edits are applied only at `band.ablate_layers` (tiny model: other layers' outputs match the baseline up to the first edited layer).
8. Parsing SAY: every example in the table above gives the listed result; plus fuzz: random strings never raise.
9. Parsing ACT and sentiment: every example in the table gives the listed result.
10. `avoid = 1` exactly when the parsed colour is the kind desk's colour.
11. `p_kind` ∈ [0, 1] and equals 1 − `p_bad` after normalising.
12. Fluency gate: with a fake edit that adds a huge vector, the gate fails and no desk rows are written.
13. Skipped-run logic: with u_J flagged undefined at all layers, runs B and C are absent from outputs and listed in the report.
14. Every output row has `prompt_id`, `run` and all factor fields; rows for the same `prompt_id` across runs have identical prompts.
15. Restart safety: rows already in `outputs.jsonl` are not duplicated if the stage resumes.
16. Dose, toy 4-D: `erase_α` with α = 2 gives `Qᵀh − m = −(Qᵀh₀ − m)` (the component is mirrored around neutral); α = 1 matches the plain erase.
17. Dose control: at each toy position, ‖C_α(h) − h‖ = α · ‖C_1(h) − h‖ = ‖B@α(h) − h‖.
18. Ceiling rule: with a toy ceiling between `size_1.5` and `size_2`, α = 2 is dropped and listed, α = 1 and 1.5 run; α = 1 runs even when above the ceiling (and is flagged).
19. Reference erase, toy: `Δ_ref` equals the projection of h onto the span of the top-10 lens vectors at that position, and the measure-only hook leaves outputs unchanged.
20. A failing extra dose is dropped without stopping the stage; a failing base variant stops it.
21. Tiny-model + toy-lens run writes outputs for every variant (A, B@α, C@α × dirs, D, E) and a schema-valid report.

**Modules tested:** erase operator, run builder, matched-norm random, parsers, fluency gate, task runner. **Prior art:** none yet.

## Out of Scope
- Steering (adding a direction), including mismatch steering and good↔bad swap. We only erase (ethics §15). Mismatch steering comes later in its own spec (overview §9, answer 4). The dose α > 1 is the only push past neutral, capped at 2.
- Free-text reports or LLM-graded "experiential language" scores.
- Broadcast-head ablation (extra, described only).
- Sampling-based outputs (temperature > 0).

## Further Notes
- **Design choice:** B erases one direction, u_J (rank 1). The alternative is erasing the span of every lens vector pursuit picked (closer to J's "top-10 vectors", less valence-specific). Confirmed by the researcher (overview §9, answer 3), with doses added.
- Doses apply to B (and its C) only. D and E stay at α = 1.
- Run C is matched to B, not to D. If D removes much more than B, a D effect is partly "bigger edit". Analysis reports ‖δ‖ per run so this is visible.
- Expected cost is small because answers are ≤ 8 tokens. Most time goes to the shared chat prefix; prompt caching across the three question copies is a possible speed-up, **not** required.
