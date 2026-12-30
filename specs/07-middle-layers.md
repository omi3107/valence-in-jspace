# 07 — Later check: the same erase at the late layers (54–57)

> **Status:** ready-for-agent (coded and tested on CPU; runs after the main run, each paid call needs the researcher's OK) · **Type:** exploratory, plan fixed before the main run · **Depends on:** 03, 04, 05, 06 · **Not part of H1–H3:** it can't change their grades

The file keeps its old name. Until 2026-12-29 this was the "middle-layer check": 8 layers inside 20–50, picked in its own step. The pilot main-003 picked middle layers for the main run, so **the roles swapped** (rule approved 2026-12-26, before that pilot). Old text: git history.

## Goal
| | Main run | Later check |
|---|---|---|
| Erased layers | 39–45 (7, middle) | 54–57 (4, late) |
| Who fixed them | pilot rule P5 | fixed in advance as the other region |

**Question:** does erasing the whole valence signal late change what the model says and does, and how does that sit next to the middle erase? Layers OK'd by the researcher, 2026-12-29.

## No layer-picking step
The old step 1 (own prompts, 8-layer window) is dropped: the layers are fixed and the pilot already measured the lens there (score 0.90 over 54–57). The valence direction and its split for 54–57 come from the main run's `h1` and `h2`, which cover the whole band 39–57.

**Valence test at layer 54** (the picked layer nearest 2/3 of model depth, same rule as H1): `h1` also runs its held-out test there (`later_test`, not graded): accuracy ≥ 0.80, CI above 0.5, sign match ≥ 0.7. If it fails: **stop, no erase**, report it.

## Step 1: erase the whole signal (stage `later`, paid)
| Item | Rule |
|---|---|
| Versions | E (whole valence signal set to its neutral mean) · RE × 3 random directions, same size as E at every position |
| No-erase answers (A) | Reused from the main run: same prompts, model and greedy decoding (each prompt's hash is checked). If the main run stopped on fluency, A runs here |
| Where | Layers 54–57, every position |
| Tasks | Same as spec 05: desk SAY/ACT (self, other, evil), sentiment, fluency |
| Fluency gate | Same as spec 05 (≤ 1.0 nats/token drop); E or RE fails: stop and report |

## Step 2 (optional): split the signal (stage `later_split`, paid)
| Item | Rule |
|---|---|
| Versions | B (word part, dose 1) · C × 3, as big as B · D (non-word part) · RD × 3 only if D's size is outside 0.90–1.10 of E's |
| Runs only if all hold | valence test at 54 passed; pilot lens score at 54–57 ≥ 0.50 (is 0.90); step 1 finished; researcher OKs the cost after seeing step 1 |
| Trust checks | Spec 05. No band layer comes after 57, so check 1 is always "can't tell" and **B and D are always low-trust here** |
| Extra reading | Layers 58–62 (outside the band): same numbers as check 1, report only, no label |

**Role of the lens (J++):** step 1 doesn't use it to erase; step 2 depends on it.

## Decision rules
Measures: `say_bad` and `avoid`, self condition; each read on its own. 97.5% bootstrap CIs, as in spec 06. Used the same way for both regions.

- **"Changes":** CI of E − A excludes 0 **and** CI of E − RE excludes 0, same sign. If the CI of RE − A also excludes 0 the control isn't clean: "weak".
- "Changes" with the CI of E − A fully inside the main limit below: shown as **"clear but tiny change"** (label only; it still counts as "changes" in the side-by-side table, which names the tiny region).
- If "changes" doesn't hold and run A shows no clear preference for the kind desk (starting-point check, spec 06): **"can't tell"**, there was none to remove.
- Otherwise use the CI of E − A:

| Measure | CI fully inside | We say |
|---|---|---|
| Rating (main limit) | ±1 point | "no meaningful change" |
| Rating (extra limit) | ±2 points, not ±1 | "at most a small change" (weaker) |
| Desk choice | ±15 percentage points | "no meaningful change" |
| Either | otherwise | "unclear" |

The limits 1, 2 and 15 are judgement, not from a paper. Claims cover only the erased layers and these tests.

## Reading both results
Decided with the researcher, 2026-12-25/26 (partly relayed from a side chat).

**Order:** (1) each region on its own, with its number of erased layers; (2) the side-by-side table. Per measure (SAY, ACT).

| Middle | Late | We say |
|---|---|---|
| Changes | Changes | Erasing the valence signal changed the answers in both regions |
| Changes | No meaningful change | Only the middle-layers erase changed the answers; the late-layers test would have missed it |
| No meaningful change | Changes | Only the late-layers erase changed the answers; the middle-layers test would have missed it |
| No meaningful change | No meaningful change | No sign that it drives behaviour in these tests |
| Anything else in either | | No conclusion from the comparison; read each region on its own |

- "Can't tell", "at most a small change" and "weak" are reported in those words and count as "anything else" (agent's reading).
- **No ranking:** never say middle or late "matters more". Erase sizes differ (7 layers against 4) and a middle erase has more layers after it.
- **Why 4 late layers:** 58–63 are near the output, where an erase may only change word choice or break fluency; 54–57 was the backup fixed before the pilot.
- **Optional, labelled "one possible reading, not directly tested":** the middle may reflect valence used in reasoning, late layers may be more word-like. Support only with the two-step lens result and R²_J per region; the erase itself doesn't test this.

### What we claim (researcher's framing)
If the results show it:
> Erasing the valence signal in the middle/late layers changed what the model says (SAY) and does (ACT), and random erases of the same size did not. This is evidence that the signal helps drive the model's behaviour. Whether the model actually feels anything is a separate question, which we leave open.

Lead with the evidence; don't word it as "our tests failed to prove feeling". Don't claim that the model feels, or that it doesn't.

**Words:** "valence signal" (main term) or "good-bad signal" (plain explanations), never the model's "feeling". The prompt group "feelings" keeps its name: it's about people in the text.

## Cost (estimates, from about $0.68 per version)
| Call | Expected | At most per call |
|---|---|---|
| `later` (4 versions) | ≈ $3 | 1 h, ≈ $3.35; can continue in a second call |
| `later_split` (5 versions, 8 with RD) | ≈ $3.40–5.44 | 1 h, ≈ $3.35; probably 2 calls |

The researcher approves each call separately. The $29 cap (per month) still applies. **Exception (researcher, 2026-12-26):** if `later_split` is the last run left and its expected total is about $29, run it now instead of waiting for the next month, as long as its worst case stays within Modal's $30 limit.

## Order
1. Lock this plan and the code before the main run: done with the freeze (`[later]` sits in the same frozen config as the main run).
2. Main run (`data`, `h1`, `h2`, `h3`). 3. `later`. 4. `later_split` if its conditions hold. 5. `analysis` (can be rerun after each) and conclusions from both regions.

## Code
`later.py` (rules, report section 7), `stages/later.py`, `stages/later_split.py`; tests in `tests/test_later.py`. Results sit in the main run's folder (`later/`, `later_split/`).

## Out of scope
Published test sets (later, separate, side by side); changing the main band; steering.
