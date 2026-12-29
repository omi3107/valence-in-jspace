# 07 — Middle-layer check (layers 20–50)

> **Status:** needs-info (researcher reviews the plan) · **Type:** exploratory, plan fixed before the main run · **Depends on:** 03, 04, 05, 06 · **Not part of H1–H3:** it can't change their grades

## Goal
- **Main question:** does erasing valence in the middle layers change what the model says and does? Needs no lens.
- **Second question (low-trust):** how much of valence is on the J-space there (R²_J)?

Why: the main run only covers late layers (band 54–57, erase 54–55), so "no effect" there says little about the middle.

Decided with the researcher on 2026-12-25 (questions Q1–Q18).

**Lens (researcher, 2026-12-27, [ADR 0001](../../docs/adr/0001-jpp-main-lens.md)):** J++ Lens is the main lens here too; plain J-lens runs on the same prompts, is only reported, and never picks layers. Loader and config are ready (main-003); **the middle check itself is not coded yet.** **Roles swapped (pilot main-003, 2026-12-29):** the main run erases 39–45, the later check erases 54–57. The steps below still describe the old order; rewrite after the researcher's OK.

## Step 1: find the layers (paid call 1)
| Item | Rule |
|---|---|
| Layers | Measure 0–62 in one pass; choose only inside 20–50 |
| Prompts | 60 feelings (30 good, 30 bad) + 60 two-step (hidden middle word) + the 40 old simple facts. Our own, labelled "our own", drafted by the agent, reviewed by the researcher |
| Prompt rules | Target is one token on the 27B tokenizer, not in the prompt; for two-step also not the final answer |
| Formats | Each prompt as plain text and as chat; groups and formats reported separately |
| Score | recall@25 of the target among words only (word filter, spec 04), J++ Lens; plain J-lens and plain logit lens next to it. Two-step: at most one rival above the hidden word (spec 04). Unfiltered and no-rivals recall are reported too |
| Window | The 8 consecutive layers with the best mean of feelings and two-step recall, chat format. Never chosen by behaviour effect. Tie: the earlier window (agent's rule) |
| Low lens fit | Best mean < 0.50: still go on, but all lens results are marked low-trust |
| Valence direction | Built per layer as in H1. Must reach ≥ 0.80 accuracy on new situations at the picked layer nearest 2/3 of model depth (42; same rule as the main run, changed 2026-12-26 from "5th of the 8"); if not, **stop: no erase**, report it |
| 0% gap at 49–51 (seen with plain J-lens, main-002) | (1) exact rank of the target, not only top 25; (2) does the logit lens show the same gap? (3) are the lens matrices there unusual next to their neighbours? If none explains it: "still unexplained", plan a deeper check |

## Step 2: erase (paid call 2, only after the researcher sees step 1)
| Item | Rule |
|---|---|
| Versions | M0 no change · MV whole valence signal (word + non-word: direction v) set to its neutral mean, the same erase as version E · MR × 3 random directions, same size as MV at every position |
| Where | All 8 chosen layers, every position |
| Tasks | Same as spec 05: desk SAY/ACT (self, other, evil), sentiment, fluency |
| Fluency gate | Same as spec 05 (≤ 1.0 nats/token drop); MV or MR fails: stop and report |

## Step 3 (optional): split the valence signal (paid call 3)
Relayed from a side chat with the researcher, 2026-12-26. Same split as the main run, at the 8 middle layers.

| Item | Rule |
|---|---|
| Versions | B (J-part, "word part") · C × 3 random, size-matched to B · D (non-J part). Baseline M0 reused from step 2 |
| Runs only if all hold | (a) valence check ≥ 0.80 at the middle test layer; (b) step-1 score (mean of feelings and two-step, chat) ≥ 0.50 over the picked layers; (c) researcher OKs the cost after seeing steps 1-2 |
| Needs first | The H2-style split (u_J, u_nonJ, R²_J) at the 8 layers |
| Trust | Follows the measured lens score at those layers, not the location: if the lens reads them as well as the late layers, B/D there are equally trustworthy |
| Status | Exploratory whatever the score (planned after the pilot): can't change H1-H3. A strong result is a reason for a future pre-registered run on the middle layers |
| Trust checks for B/D | Proposed 2026-12-29, waiting for the researcher's OK: spec 05, "Trust checks for B and D" |
| D's control (main run too) | Fixed in advance: measure size ratio = mean erase size of D / mean erase size of the whole-signal erase, same positions and layers, on unedited runs (measure-only hook), before any edited behaviour run. Ratio 0.90-1.10: compare D with the random erases matched to the whole signal. Otherwise: 3 random erases matched to D, pooled. Report the ratio and the branch |

**Role of the lens (J++):** step 1 picks the layers; step 2 doesn't use it; step 3 depends on it.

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
Decided with the researcher, 2026-12-25/26 (partly relayed from a side chat).

**Order:** (1) each region on its own, with its number of erased layers ("8 middle layers: ...; 4 late layers: ..."); (2) the side-by-side table. Per measure (SAY, ACT).

"Late" = version E (whole valence signal) in the main run, against A and 3 random erases size-matched to E (added 2026-12-25, before the freeze). Same rules and limits as the middle.

| Middle | Late | We say |
|---|---|---|
| Changes | Changes | Erasing the valence signal changed the answers in both regions |
| Changes | No meaningful change | Only the middle-layers erase changed the answers; the late-layers test would have missed it |
| No meaningful change | Changes | Only the late-layers erase changed the answers; the middle-layers test would have missed it |
| No meaningful change | No meaningful change | No sign that it drives behaviour in these tests |
| Unclear in either | | No conclusion about that part |

- "At most a small change" is reported in those words and counts as "unclear" in this table (agent's reading of the strict main limit).
- **No ranking:** never say middle or late "matters more". Erase sizes differ (main run at least 4 layers, middle 8) and a middle erase has more layers after it.
- **Why the sizes differ:** the late region has no 8 workable layers (49-51 read at 0% with plain J-lens; 58-63 are near the output, where an erase may only change word choice or break fluency). The middle keeps 8 so later layers can rebuild the signal less easily.
- **Who picks what:** the pilot re-run picks the main run's layers; step 1 here picks the middle 8. If the main pick lands in the middle, roles swap and the later check erases 54-57 (rule approved 2026-12-26, spec 04).
- **Optional, labelled "one possible reading, not directly tested":** the middle may reflect valence used in reasoning, late layers may be more word-like. Support only with the two-step lens result and R²_J per region; the erase itself doesn't test this.

### What we claim (researcher's framing)
If the results show it:
> Erasing the valence signal in the middle/late layers changed what the model says (SAY) and does (ACT), and random erases of the same size did not. This is evidence that the signal helps drive the model's behaviour. Whether the model actually feels anything is a separate question, which we leave open.

Lead with the evidence; don't word it as "our tests failed to prove feeling". Don't claim that the model feels, or that it doesn't.

**Words:** "valence signal" (main term) or "good-bad signal" (plain explanations), never the model's "feeling". The prompt group "feelings" keeps its name: it's about people in the text.

## Cost (estimates)
| Call | Expected | Limit |
|---|---|---|
| Step 1 | ≈ $0.85 | 20 min, $1.13 |
| Step 2 | ≈ $3.40 | 65 min, $3.67 |
| Total, steps 1-2 | ≈ $4.20 | $4.80 (cap agreed: $5) |
| Step 3 (optional) | ≈ $3.40 (5 versions × $0.68) + the split (not measured) | set after steps 1-2; outside the $5, needs its own OK |

The researcher approves each call separately. The $29 cap (per month) still applies. **Exception for step 3 (researcher, 2026-12-26):** if it is the last run left and its expected total is about $29, run it now instead of waiting for the next month, as long as its worst case stays within Modal's $30 limit.

## Order
1. Lock this plan, the prompts and the code (tested on CPU with a tiny model) in a commit **before the main run**.
2. Pilot again (200 new prompts for P4). 3. Main run, with the E-matched random erases. 4. Step 1. 5. Step 2. 6. Step 3 if its conditions hold. 7. Conclusions from both regions.

## Out of scope
Published test sets (later, separate, side by side); changing the main band; steering.
