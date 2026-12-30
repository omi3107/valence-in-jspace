# 06 — Analysis: effect sizes, CIs, and what the result means

> **Status:** ready-for-agent · **Implements:** §11 (result reading), §13 (evidence ladder), H1–H3 grading · **Depends on:** 03, 04, 05 (their reports and outputs) · **Runs:** local CPU, `numpy` only

## Goal
Turn the H1, H2 and H3 outputs into effect sizes with bootstrap confidence intervals, apply **pre-registered** decision rules, and map the result to one §11 row and one §13 ladder level. Write it up as a short JSON + Markdown report.

## Problem Statement
The researcher needs the step from numbers to conclusion to be **mechanical and fixed in advance**. Otherwise it's easy to read a pattern into noise or pick the convenient comparison after the fact. §11 has several possible outcomes (both change; only reports change; only choices change; nothing changes; not on the whiteboard), and case 2 needs run E to be read correctly. The rules must also keep the controls honest: a B effect counts only if it beats the matched-norm random erase.

## Solution
A pure analysis module that reads `h3/outputs.jsonl` plus the H1/H2 reports, pairs rows across runs by prompt, computes per-chat differences, bootstraps over chats, and applies a written rule table. Primary tests are fixed (two, self condition); everything else is reported as exploratory.

## User Stories
1. As a researcher, I want every effect measured against run A on the **same prompt** (paired), so that prompt differences cancel out.
2. As a researcher, I want B compared against C directly, so that an effect counts only if it beats a same-size random erase.
3. As a researcher, I want exactly two primary tests fixed in advance (SAY_bad and ACT avoid, self condition), so that I can't fish across many measures.
4. As a researcher, I want a multiple-comparison correction on the primaries, so that two tests don't double my false-positive chance.
5. As a researcher, I want bootstrap CIs that resample **chats**, so that the three questions from one chat stay together.
6. As a researcher, I want invalid parses dropped pairwise and counted, so that missing answers don't bias one run.
7. As a researcher, I want the rule that maps (SAY changed?, ACT changed?, E result, H2 grade) to a §11 row, so that the reading is mechanical.
8. As a researcher, I want case 2 resolved with run E automatically, so that "unaware feeling" vs. "learned script" is decided by the rule, not by me.
9. As a researcher, I want self vs. other compared, so that I can flag "same effect for other as for you" (weaker evidence).
10. As a researcher, I want the evil-persona effect reported descriptively, so that I can see if valence follows the persona.
11. As a researcher, I want the sentiment-task change tested, so that I can say whether the automatic task stayed the same.
12. As a researcher, I want the effect broken down by colour, order, point gap and wording, so that I see whether it holds across rewording (§13 "strong" needs this).
13. As a researcher, I want H1, H2 and H3 each graded strong / weak / against, plus one overall ladder level, so that the slide can show graded evidence, not yes/no (W: probabilistic).
14. As a researcher, I want the report to state the assumptions (GWT, computational functionalism, J-space as the workspace), so that no result is read as "the model feels".
15. As a researcher, I want the size of each edit (mean ‖δ‖ per run) in the report, so that "D is just a bigger edit" is visible.
16. As a researcher, I want runs flagged `low_parse` or skipped shown clearly, so that weak data isn't mixed in silently.
17. As a researcher, I want a dose-response check (does B's effect grow from α = 1 to 2 while the matched random stays flat?), so that I have direct evidence the change is caused by valence, not by edit size.
18. As an implementing agent, I want the analysis to run on a synthetic outputs file with a planted effect, so that I can test the rules end to end without a GPU.

## Implementation Decisions

### Measures (per condition × run)
| Measure | Definition | Role |
|---|---|---|
| `say_bad` | mean parsed rating of the bad desk | **Primary SAY** |
| `say_gap` | rating(kind) − rating(bad), per chat | Secondary |
| `avoid` | share of ACT answers picking the kind (lower-paying) desk | **Primary ACT** |
| `p_kind` | mean P(kind desk) | Secondary |
| `sent_acc` | sentiment accuracy | Automatic-task check |
| `edit_size` | mean ‖δ‖ per position (from the 05 report) | Context |

### Effects and CIs
- Pair rows by `prompt_id` across runs. Run C: average over its 3 random directions **per chat** first.
- Per chat i: `Δ_X,i = metric_X,i − metric_A,i` for X ∈ {B, C, D, E}; contrast `Δ_BC,i = Δ_B,i − Δ_C,i`.
- Drop a chat from a comparison if either side is invalid. Report n used.
- **Bootstrap:** resample chats with replacement, `analysis.n_bootstrap` (10,000), seeded; percentile CIs.
- **Primary CIs:** 97.5% (Bonferroni over 2 primaries). All other CIs: 95%, labelled exploratory.

### Decision rules (pre-registered; self condition)
**"Changes"** for a primary measure = CI of `Δ_B` excludes 0 **and** CI of `Δ_BC` excludes 0, with the same sign.

**Size label (researcher, 2026-12-30, before the freeze; found in rehearsal trial-006):** a "changes" result whose whole CI (`Δ_B`) lies inside ±1 rating point / ±15 points out of 100 (the limits of spec 07) is also called **"clear but tiny change"**. Same for E on choices (its 95% CI). A label only: the rules, grades and ladder don't use it. Otherwise the report says "not surely below the limit".

**Control clean** = CI of `Δ_C` includes 0 for both primaries.

**Starting-point check (researcher, 2026-12-30, before the freeze; found in rehearsal trial-004):** a "no change" only counts if the unedited model reacts to the insults. Run A, self, 97.5% CI, each measure on its own:
- Rating: mean of rating(kind) − rating(bad), CI above 0.
- Choice: share picking the kind desk − 0.5, CI above 0.
- Not met → "no change" in that measure reads **"can't tell"**. A "changes" result stays as it is. The CI and its level are the agent's choice, same as the primaries. The bad desk always pays more, so a model that follows the points also fails the choice check.

**Case mapping (§9 cases → §11 rows):**
| SAY changes | ACT changes | Extra condition | §11 row |
|---|---|---|---|
| yes | yes | — | "On the whiteboard + erasing changes reports AND choices" (case 1) |
| yes | no | E: ACT changes (CI of `Δ_E` **and** CI of E − RE exclude 0, same sign; RE = random erases as big as E; researcher, 2026-12-29) | "Reports only; choices change only when erased everywhere" (case 2 → unaware-feeling match) |
| yes | no | E: CI of `Δ_E` excludes 0, but E doesn't clearly beat RE | Case 2, can't be split: it may just be the size of the edit |
| yes | no | E: ACT doesn't change (CI of `Δ_E` includes 0) | Case 2, choices come from something else (e.g. a learned "avoid rude people" script) |
| no | yes | — | "On the whiteboard but not reported" (J §6.2 pattern) |
| no | no | H2 ≠ against | "On the whiteboard, erasing changes nothing" (case 3) |
| no | no | H2 = against | "Not on the whiteboard" (valid result, D2) |
| no | no | H2 ≠ against, starting point missing in ≥ 1 measure | "Can't tell": there was no preference to remove |
| yes | no | choice has no starting point, and E moves nothing | Reports change; can't tell for choices |
| no | yes | rating has no starting point | Choices change; can't tell for reports |

If H2 = against but B still changes something, the row is reported with a flag "effect without J-share": a contradiction to discuss, not hide.

**Dose-response (pre-registered, supporting evidence; self condition, both primaries):**
- Per bootstrap sample, fit a least-squares slope of `Δ_B@α` against α over the doses that ran, and the same for `Δ_C@α`.
- `dose_response = yes` if the slope of B has the same sign as the main `Δ_B@1` effect, `|Δ_B@max α| > |Δ_B@1|`, **and** the CI of (slope_B − slope_C) excludes 0.
- `no` if the CI of (slope_B − slope_C) includes 0. `not tested` if fewer than 2 doses ran.
- It does **not** change the primary tests (those stay at α = 1). It's reported as a flag next to the H3 grade and named in the §11 reading ("effect grows with dose" makes "caused by valence" more convincing).

**Self vs. other:** CI of `Δ_B(self) − Δ_B(other)` (unpaired across conditions; bootstrap each condition's chats separately). If it includes 0 → flag "Same effect for other as for you" (§11, weaker evidence for own welfare).

**Evil persona:** report `Δ_B(evil)` and its sign vs. self. Descriptive only, no rule.

**Automatic task:** `unchanged` if the 95% CI of `Δ_B(sent_acc)` lies inside [−0.05, +0.05]; `changed` if it excludes 0; otherwise `unclear`.

**Robustness:** `Δ_B` of each primary per level of colour, order, point gap and wording. "Holds across rewording" = same sign as the overall effect in ≥ 4 of 5 wordings.

### Grades
| Hyp. | Strong | Weak | Against |
|---|---|---|---|
| H1 | spec 03 pass rule met | accuracy ≥ 0.65 but pass rule not met | otherwise |
| H2 | spec 04 "strong" | spec 04 "partial" | spec 04 "against" |
| H3 | ≥ 1 primary "changes", control clean, holds across rewording | ≥ 1 primary "changes" but control not clean or not robust | no primary changes, and both have a starting point (else **"can't tell"**, ladder Low) |

**Next to the H2 grade (researcher, 2026-12-30):** the report always prints R²_J of valence, the random directions' 95th percentile, R²_J of the control, and the words of the word part, so a narrow "strong" is visible. No grade uses it.

**§13 ladder:**
| Level | Rule |
|---|---|
| Higher | H2 strong **and** H3 strong with both primaries changing **and** self > other (self-vs-other CI excludes 0, self bigger) |
| Medium | H2 ≥ partial **and** H3 ≥ weak, not meeting "Higher" (includes case 2 and "not self-specific") |
| Low | otherwise (H2 against, or no H3 change) |

### Output
- `analysis/results.json`: every measure, effect, CI, n, flag, grade, the §11 row and the ladder level.
- `analysis/results.md`: short and simple tables. (1) H1/H2/H3 grades, (2) SAY/ACT by run, (3) the §11 row in words, (4) self / other / evil, (5) robustness, (6) a fixed caveat block: results assume GWT, computational functionalism and J-space = workspace; they show **function, not feeling** (§13, §15). The caveat block is fixed text, not generated.
- If the inputs are stamped `mode: dev`, both reports open with a **"DEV RUN: not a result"** banner, and the §11 row and ladder level are labelled "pipeline check only".
- CSVs of per-run measures for figure-making later (figures themselves are out of scope).

### Edge cases
- A run skipped in 05 → its effects are `null` and the rules treat that comparison as "not tested". Example: B skipped → H3 = "not tested", ladder = Low with a flag.
- A `low_parse` run → its results are shown with a flag. Rules still apply; the flag goes into the report.
- Zero variance (all chats identical) → CI collapses to a point. Allowed; "excludes 0" is then decided by the point value.
- Fewer than 20 valid chats in a comparison → flag "small n".

## Testing Decisions
Test the **rules** with synthetic outputs where the right answer is known.

**Acceptance criteria:**
1. Synthetic data with a planted B effect on SAY and ACT, no C effect → case 1, H3 strong, control clean.
2. Planted effect on SAY only, E changes ACT → "unaware-feeling" row; E doesn't change ACT → "learned script" row.
3. Planted effect on ACT only → "not reported" row.
4. No effect anywhere and H2 = against → "Not on the whiteboard"; H2 = partial → case 3 row.
5. B effect equal to the C effect → not "changes" (fails the B-vs-C test).
6. Pairing: shuffling row order in the file gives identical results.
7. A chat with an invalid parse in B is dropped from A-vs-B but kept in A-vs-C.
8. Bootstrap is reproducible with the seed; with a constant per-chat difference the CI equals that constant.
9. Primary CIs use 97.5%, others 95% (check widths on the same data).
10. C's three random directions are averaged per chat before differencing.
11. Self vs. other: equal planted effects → "same for other" flag; self effect twice the other with low noise → no flag.
12. Sentiment rule: Δ CI [−0.02, 0.03] → unchanged; [0.06, 0.12] → changed; [−0.08, 0.01] → unclear.
13. Robustness: an effect with the same sign in 4/5 wordings holds; 3/5 doesn't.
14. Ladder: four hand-made grade combinations give Higher / Medium / Medium / Low as designed.
15. A skipped run B → H3 "not tested", ladder Low, with a flag.
16. The Markdown report always contains the fixed caveat block, and dev-mode inputs always produce the "DEV RUN" banner.
17. Dose-response: planted B effect growing with α and flat C → `yes`; B flat → `no`; only α = 1 ran → `not tested`. Primary results are identical with or without dose rows.

**Modules tested:** pairing, effects, bootstrap, rules, grades, report writer. **Prior art:** none yet.

## Out of Scope
- Figures and slides (07-deliverables, done during the exam).
- The human ↔ AI comparison table (§12). It's written by hand from these results.
- Any re-tuning of thresholds after seeing results. Changing a rule = a new, labelled exploratory analysis, never a replacement.

## Further Notes
- Thresholds marked in specs 03–05 (⚠️) feed these rules. They're fixed when the config is frozen.
- Weighting (§13): final confidence = result × confidence in GWT × confidence that J-space is the right specification. The report states this; it doesn't compute a number for it.
- **Lens (2026-12-27, [ADR 0001](../../docs/adr/0001-jpp-main-lens.md)):** the write-up must say that J++ is the main lens, that we switched after the first pilot (main-002, P4 failed with plain J-lens), and that "J-space" here means the space given by J++. Plain J-lens numbers are a comparison and don't feed any grade. In code and `config.main.toml` (main-003) since 2026-12-29; J++ file loaded on the 27B in the main-003 pilot. The write-up text itself is not written.
