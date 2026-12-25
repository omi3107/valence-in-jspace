# 07 — Middle-layer check (layers 20–50)

> **Status:** needs-info (researcher reviews the plan; open point in "Reading both results") · **Type:** exploratory, plan fixed before the main run · **Depends on:** 03, 04, 05, 06 · **Not part of H1–H3:** it can't change their grades

## Goal
- **Main question:** does erasing valence in the middle layers change what the model says and does? Needs no lens.
- **Second question (low-trust):** how much of valence is on the J-space there (R²_J)?

Why: the main run only covers late layers (band 54–57, erase 54–55), so "no effect" there says little about the middle.

Decided with the researcher on 2026-12-25 (questions Q1–Q18).

## Step 1: find the layers (paid call 1)
| Item | Rule |
|---|---|
| Layers | Measure 0–62 in one pass; choose only inside 20–50 |
| Prompts | 60 feelings (30 good, 30 bad) + 60 two-step (hidden middle word) + the 40 old simple facts. Our own, labelled "our own", drafted by the agent, reviewed by the researcher |
| Prompt rules | Target is one token on the 27B tokenizer, not in the prompt; for two-step also not the final answer |
| Formats | Each prompt as plain text and as chat; groups and formats reported separately |
| Score | recall@25 of the target, J-lens; plain logit lens next to it |
| Window | The 8 consecutive layers with the best mean of feelings and two-step recall, chat format. Never chosen by behaviour effect. Tie: the earlier window (agent's rule) |
| Low lens fit | Best mean < 0.50: still go on, but all lens results are marked low-trust |
| Valence direction | Built per layer as in H1. Must reach ≥ 0.80 accuracy on new situations at the 5th of the 8 layers; if not, **stop: no erase**, report it |
| 0% gap at 49–51 | (1) exact rank of the target, not only top 25; (2) does the logit lens show the same gap? (3) are the lens matrices there unusual next to their neighbours? If none explains it: "still unexplained", plan a deeper check |

## Step 2: erase (paid call 2, only after the researcher sees step 1)
| Item | Rule |
|---|---|
| Versions | M0 no change · MV whole valence direction v set to its neutral mean · MR × 3 random directions, same size as MV at every position |
| Where | All 8 chosen layers, every position |
| Tasks | Same as spec 05: desk SAY/ACT (self, other, evil), sentiment, fluency |
| Fluency gate | Same as spec 05 (≤ 1.0 nats/token drop); MV or MR fails: stop and report |

## Decision rules
Measures: `say_bad` and `avoid`, self condition; each read on its own. 97.5% bootstrap CIs, as in spec 06.

- **"Changes":** CI of MV − M0 excludes 0 **and** CI of MV − MR excludes 0, same sign. If the CI of MR − M0 excludes 0 the control isn't clean: result is "weak".
- If "changes" doesn't hold, use the CI of MV − M0:

| Measure | CI fully inside | We say |
|---|---|---|
| Rating (main limit) | ±1 point | "no meaningful change" |
| Rating (extra limit) | ±2 points, not ±1 | "at most a small change" (weaker) |
| Desk choice | ±15 percentage points | "no meaningful change" |
| Either | otherwise | "unclear" |

The limits 1, 2 and 15 are judgement, not from a paper. Claims cover only these 8 layers and these tests.

## Reading both results
"Late" = main-run version E (whole valence direction, layers 54–55) against A, with the same limits. Read per measure.

| Middle | Late | We say |
|---|---|---|
| Changes | Changes | Valence matters in both places |
| Changes | No meaningful change | Seems to matter earlier; the late test would have missed it |
| No meaningful change | Changes | Seems to matter mostly near the output |
| No meaningful change | No meaningful change | No sign that it drives behaviour in these tests |
| Unclear in either | | No conclusion about that part |

- "At most a small change" is reported in those words and counts as "unclear" in this table (agent's reading of the strict main limit).
- Always state: 8 layers erased in the middle, 2 late. Results show **function, not feeling**.
- **Open point:** run C is size-matched to B, not E. So "late changes" can't fully rule out "any edit of that size". "Late: no meaningful change" is not affected. Options: (a) label a late change "not size-checked"; (b) add 3 random runs matched to E to the main run (≈ $2, estimate; changes the pre-registered design, so before the freeze only).

## Cost (estimates)
| Call | Expected | Limit |
|---|---|---|
| Step 1 | ≈ $0.85 | 20 min, $1.13 |
| Step 2 | ≈ $3.40 | 65 min, $3.67 |
| Total | ≈ $4.20 | $4.80 (cap agreed: $5) |

The researcher approves each call separately. The $27 cap still applies.

## Order
1. Lock this plan, the prompts and the code (tested on CPU with a tiny model) in a commit **before the main run**.
2. Main run. 3. Step 1. 4. Step 2. 5. Conclusions from both.

## Out of scope
Published test sets (later, separate, side by side); changing the main band; steering.
