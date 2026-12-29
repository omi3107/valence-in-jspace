# 04 — J-lens, pilot, and H2: is valence on the whiteboard?

> **Status:** ready-for-agent · **Implements:** D2, D8, §9 Step 0 (pilot), Steps 2–3, H2 · **Depends on:** 01, 02 (static sets for the pilot; generated sets for H2), 03 (for H2) · **Used by:** 05, 06
> **Lens (researcher, 2026-12-27, [ADR 0001](../../docs/adr/0001-jpp-main-lens.md), replaces D8):** **J++ Lens is the main lens** for picking layers, the H2 readout and the H2 split. Plain J-lens runs on the same prompts, is reported as a comparison and never picks layers. In rules for coming runs below, "J-lens" / "lens" = J++; past results (dev-001, main-001, main-002) are plain J-lens. Thresholds unchanged. In code and `config.main.toml` (main-003) since 2026-12-29; J++ file loaded on the 27B in the main-003 pilot.

## Goal
Load the ready-made J++ Lens (main) and plain J-lens (comparison) for Qwen3.6-27B, prove in a pilot that it works on our setup (hook convention, workspace band, France→China swap), then split the valence direction into a **J-part** and a **non-J part** with gradient pursuit and measure how much of valence is on the whiteboard.

## Problem Statement
The whole design rests on the J-lens working on Qwen. Open-model results are weaker than on Claude (Zeisler 2026; Nanda). The lens file's format, layer list and hook point are **not yet known**. Before spending budget on H2/H3, the researcher needs proof that (1) the lens loads and matches the model, (2) a workspace band exists on Qwen, and (3) a known swap still works. Then H2 must turn "is valence in the J-space?" into numbers, because the J-space is **not a fixed subspace** (it's token directions plus a sparse solver).

## Solution
- **Lens (seam S2):** a loader that accepts the known file forms, checks every shape, and gives lens vectors and readouts per layer.
- **Pilot:** six checks with pre-registered pass rules. It writes a report and proposed config values (band, read layer, hook convention). The researcher approves them and sets `frozen = true`.
- **H2:** (a) gradient-pursuit split of v at each band layer, with a J-share compared against a random null and the control concept; (b) per-prompt ranks of valence tokens in the lens top-k, emotional vs. neutral texts, compared with control tokens.

## User Stories
1. As a researcher, I want the lens repo, file path and commit pinned in config, so that the exact lens file is fixed and recorded.
2. As a researcher, I want the loader to check shapes against the model and fail loudly, so that a wrong file never gives quiet nonsense.
3. As a researcher, I want the pilot to confirm which hook point the lens was fitted on, so that lens vectors line up with our residuals.
4. As a researcher, I want the pilot to confirm thinking is off on the real model, so that D10 is checked where it matters.
5. As a researcher, I want the workspace band found by a written rule, so that it isn't chosen to make results look good (J §9.1: band set post-hoc).
6. As a researcher, I want a France→China swap check with a random-swap control, so that I know the J-space is causal on Qwen before building on it.
7. As a researcher, I want the pilot to **stop** and report on any failed check, so that I don't waste budget on a broken setup.
8. As a researcher, I want the pilot to propose config values but not write the frozen config itself, so that freezing stays my decision.
9. As a researcher, I want lens vectors computed per layer on the GPU and not stored for all layers, so that memory stays inside 80 GB.
10. As a researcher, I want v split into a J-part and a non-J part with gradient pursuit, so that "how much valence is on the whiteboard" is a number (H2a).
11. As a researcher, I want the tokens and weights the pursuit picked, so that I can see **which** words carry valence on the whiteboard ("good", "bad", "hurt"?).
12. As a researcher, I want the J-share of valence compared with a null of random directions, so that I know whether it is more than chance.
13. As a researcher, I want the same split for the control concept, so that I can see whether valence is special (H2: "more than a control concept").
14. As a researcher, I want valence-token ranks in the lens top-k on emotional vs. neutral texts, so that I see whether valence shows up on the whiteboard per prompt (H2b).
15. As a researcher, I want the same rank test for control tokens on formal texts, so that the per-prompt test has a comparison too.
16. As a researcher, I want H2 graded strong / partial / against by a pre-registered rule, and "not on the whiteboard" reported as a valid result (D2).
17. As an implementing agent, I want gradient pursuit as a pure function on a dictionary matrix, so that I can test it on toy data with a known sparse answer.
18. As an implementing agent, I want unit vectors u_J and u_nonJ saved per layer, so that spec 05 builds its erases from saved files.

## Implementation Decisions

### Lens (seam S2)
**Maths (from J §2, paper-notes steps 5–7):**
- Per lens layer ℓ, a Jacobian `J_ℓ ∈ ℝ^{d×d}`.
- Readout: `lens_ℓ(h) = softmax(W_U · norm(J_ℓ h))`, with `W_U` the unembedding `[V, d]` and `norm` the model's final norm.
- Lens vector for token t: `u_{ℓ,t} = J_ℓᵀ W_U[t] ∈ ℝ^d` (row t of `W_U J_ℓ`). Unit-normalised copy `û_{ℓ,t}` used as a dictionary atom.

**Loader:**
- **Main file, J++ (2026-12-27, ADR 0001; not downloaded or loaded yet, config keys not decided):** repo `neuronpedia/jacobian-lens`, path `qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt`, revision `d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33`, sha256 `bbef480b41028e156c4aa3c334ad32d1b76a4017ef3a7245eecf776bf2b58f8f`. Documented as fp16, layers 0–62, `block_output`. Same documented layout as the plain file, so the same loader and safe-loading rules apply; the pilot checks this.
- **Comparison file, plain J-lens (pinned by the researcher, 2026-11-28; the only one the code loads today):**
  | Key | Value |
  |---|---|
  | `lens.repo_id` | `neuronpedia/jacobian-lens` |
  | `lens.filename` | `qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt` |
  | `lens.revision` | `d2527c3cdbaa60dd4b65cbca1604921f044e989a` (a fixed commit, so the file can't change under us) |
  The path suggests the lens was fitted on WikiText with 1,000 prompts (J used ~1,000). That's only a guess from the name; the pilot records what the file says.
- Downloads the pinned file with `hf_hub_download(repo_id, filename, revision)` into the volume cache (in the CPU `download` function).
- **Safe loading:** the file is a `.pt` (PyTorch pickle format). Load it only with `torch.load(path, weights_only=True, map_location="cpu")`, which refuses to run code hidden in the file. If that fails, **stop and report**. Never fall back to `weights_only=False`.
- The pilot records the file's top-level structure (keys, dtypes, shapes, any metadata such as layer list or fit settings) in `pilot/report.json` before mapping it to form A or B.
- Accepts **form A**: one `[d, d]` matrix per layer (Jacobians); or **form B**: per-layer `[V, d]` lens-vector matrices. Anything else → error listing the tensors and shapes it found.
- Checks: d equals the model's `d_model`; for form B, V equals the tokenizer's vocab size; layer indices are within `[0, n_layers)`. Lens layers are read from the file (J used 25 evenly spaced layers; ours may differ).
- Interface: `layers`, `vectors(ℓ) -> [V, d]` (computed on demand, cached for one layer at a time), `readout(h, ℓ) -> logits [.., V]`, `token_vector(ℓ, token_id) -> [d]`.
- The test lens: `J_ℓ = I` (identity → logit lens) or a random `J_ℓ`, on the tiny model.

### Lens in the dev run (Step 1, Colab)
Neuronpedia's lens fits only Qwen3.6-27B, so the small dev model has no real J-lens.
**Decision (researcher, 2026-11-28):** fit a real J-lens for the dev model with **`anthropics/jacobian-lens`**. This also rehearses the D8 fallback ("rebuild with `anthropics/jacobian-lens`") in case the Neuronpedia file fails on Modal.
- **New dev-only stage `fit_lens`** (on the Colab GPU, before the dev pilot): fits a lens for Qwen3-1.7B with the repo's own fitting code.
  - Install the repo at a **pinned commit** (`lens.fit_repo_commit`), recorded in the run folder. It's an extra dependency, justified because it is Anthropic's reference code and our D8 fallback. Check its requirements before installing; list anything beyond our allowed set in `05-env-setup/`.
  - Data: WikiText, to match the Neuronpedia file's fit corpus (`Salesforce-wikitext` in its path). ⚠️ **100 prompts × 128 tokens** (the repo README says ~100 is usable; J used 1,000). Layers: about 25 evenly spaced like J, or the repo's default.
  - Output: the repo's own file format, under `08-code/results/<run_id>/fit_lens/`. It then goes through the **same loader** as the 27B file, so the main-run loading path is rehearsed too. (The two formats may match, since both come from the same method; the loader checks rather than assumes.)
  - ⚠️ The repo's exact API, install method and output format aren't confirmed yet. Checked **when first needed** in the dev run (researcher, 2026-11-28), not before: read its README then and record the details. The loader adapts to the format; the stages don't change.
- **Identity stand-in** (`lens.kind = "identity"`, J_ℓ = I, i.e. the logit lens) stays for **unit tests** and as a fallback if the fit fails. Its numbers mean nothing scientifically.
- **Real file check on Colab (free):** download the pinned 27B lens file **without** the 27B model and run the loader's structure check (safe `torch.load`, keys, shapes, layer list, expected d). This catches a format surprise before any Modal hour is spent. `main`-only checks that need the model (d vs. `d_model`, hook convention) wait for the Modal pilot.

### Pilot (stage `pilot`, runs unfrozen)
| # | Check | Pass rule (pre-registered; ⚠️ thresholds need OK) |
|---|---|---|
| P1 | Thinking off: 5 chats generated; record the exact empty think block the template adds | No non-empty think block in prompts or outputs |
| P2 | Model facts: `n_layers`, `d_model`, vocab size, block types | Recorded (no pass rule) |
| P3 | Lens loads and shapes match | Loader succeeds |
| P4 | **Hook convention:** on `pilot_band`, compare lens top-1 at the last lens layer with the model's own top-1 next token, for both conventions (block output vs. block input) | Record the better convention (higher top-1) as `lens.hook`. **Pass if all three hold** (rule of 2026-12-03, decided before any 27B run): (1) its top-1 agreement beats the other convention's by ≥ ⚠️ `pilot.min_hook_margin` = 0.10 (skipped and recorded when the other has no value, e.g. block input at layer 0); (2) its top-1 ≥ the plain logit lens's top-1 at the same layer and convention; (3) its **top-5** agreement (model's top-1 in the lens top-5) ≥ ⚠️ `pilot.min_hook_agreement` = 0.80. Top-1 < 0.80 is reported as a **warning only** |
| P5 | **Band:** per lens layer, recall@25 = share of `pilot_band` prompts whose target token is in the lens top-25 at the last position | `band.start` = first lens layer with recall@25 ≥ ⚠️ 0.5; `band.end` = last lens layer ≤ 0.92 × (n_layers − 1) (J's ~L92 of 100 "motor" boundary). Fails if no layer reaches 0.5 |
| P6 | **Swap France→China** on `pilot_swap`: at the **first** layer of the first third of the band only (later layers carry it; swapping at every layer in turn undoes itself, see T11 dev-001), at all positions, `V = [u_France, u_China]`, `c = pinv(V) h`, `h' = h + α · V (swap(c) − c)`, α ∈ {1, 2}. Control: same formula with two random unit vectors of matched norm | Success = output has a China keyword and no France keyword. Pass if the best α succeeds on ≥ ⚠️ 10% of prompts **and** beats the control |

- Derived proposals written to `pilot/report.json`: `band.start`, `band.end`, `band.ablate_layers` (**every model layer** in the first third of the band's range, like J's L38–54; each one is mapped to the nearest lens layer at or below it, whose directions it uses), `h1.read_layer` (band layer nearest 2/3 of depth), `lens.hook`.
- Any failed check → the stage ends with a clear failure message. The researcher decides what to do.
- Dev run (T11, Qwen3-1.7B, lens fitted on 100 prompts): P4 failed, 0.475 < 0.8, and was **accepted by the researcher** (2026-12-03). Reason: the lens is not broken. The plain logit lens (no fitting) gets a similar 0.575, and both have the right token in their top-5 100% of the time, so the bar is strict for a small model with a small fit. Dev results are a pipeline check, not findings. Superseded for the main run by the 2026-12-03 P4 rule above (researcher decision, before any 27B run): the old top-1 ≥ 0.8 bar mixed "which convention" with "lens fit quality". Under the new rule dev-001 would still **fail**, on condition (2) only (lens 0.475 < logit lens 0.575; margin 0.275 and top-5 1.0 pass).
- **Rule for the pilot re-run (researcher, 2026-12-26; replaces the P4 prompts and the P5 row above, after seeing main-002: disclose):**
  - P4: 200 new facts (`pilot_facts`), same thresholds; both P4 results reported.
  - Lens (2026-12-27, ADR 0001): J++ picks the layers. Plain J-lens is scored on the same prompts and only reported.
  - **Two lenses in code (2026-12-28):** `[lens]` = main lens; `[lens_compare]` = plain J-lens (repo_id, filename, revision, optional sha256), loaded as `lens.compare`. Both read the same states. Reported as `compare_lens` in P3, P4, P5 (scores and the band it would give) and H2b; never picks or grades. H2a (the split) uses the main lens only. `download` records both sha256 and stops if one differs from the config.
  - P5: score = mean of J++ recall@25 on 60 feelings and 60 two-step prompts (target = the hidden middle word), chat format. Band = longest unbroken run of lens layers with score ≥ 0.50, at least `band.min_layers` (4) long, up to 0.92 depth (layer 57); tie: earlier run. No such run: `band.fallback` (54–57, picked with plain J-lens in main-002; stays, disclosed), P5 stays a fail.
  - **What counts as a hit (researcher, 2026-12-28, before any J++ result):** only the bold word (`target`), read at the last word of the prompt. **Two-step: at most one of its 9 rivals, the other hidden words of its kind, may rank as high or higher**: "some country word is likely" lifts all of them alike. One is allowed because some rivals are close relatives (wolf/dog, wrist/hand, paper/wood); it was "none" for a few hours, loosened the same day when the researcher asked for a test that is neither too hard nor too easy, before any result. The researcher asked for this for months, days, seasons and colours; the set has none of those (nearly all are in the J++ authors' files), so the agent applied it to every kind. It can only lower recall. Reported next to it: recall with no rival allowed above, and without the rival check.
  - **Is the test too easy or too hard? (reported, never changes the pick):** *wrong-word score* = how often a wrong word (two-step: the rivals; feelings: the words of the other side) is in the top 25; high means too easy. *Own answers* = share of prompts the model itself answers right; low means the prompts are too hard, not the lens. This is trust test 3.
  - **Two warnings (2026-12-28, limits are judgement, set before any result; `pilot.difficulty`):** per prompt group, *too hard* = the model itself answers < 80% right; *too easy* = wrong words are in the top 25 more than half as often as the right word (top 25 alone, mean over the used band). They only add a warning: no change to the pick or the bars.
  - **P5b, fresh check (researcher, 2026-12-28; `_p5b_fresh`, `pilot.fresh_rule`):** right after the pick, the 60 `pilot_fresh_*` prompts (other situations, words and style) are scored once, on the picked band's layers only, with the P5 hit rule; each two-step row carries its 9 rivals, fixed beforehand. Group score = mean over the band's layers. Pass: mean of feelings and two-step ≥ 0.40 and each ≥ 0.20 (lower than P5 because 60 prompts are noisy; a pass means "held up on new prompts", not "scores 50%"). Fail: no new pick, the pilot goes on, lens-based results are **exploratory**. Per-layer scores, plain J-lens, own answers and the two warnings are reported too.
  - **Two-step kinds:** 6 × 10 (country, animal, food, body part, object, material), so no kind carries the pick. No rival or final answer of the same kind appears in a prompt or as its answer.
  - **Plain-text instruction (researcher, 2026-12-29; P4, P5, P5b; `BAND_INSTRUCTION`):** "Complete this sentence in plain text, without bold or other formatting: ...". With the old wording the next token was usually the bold mark `**` (small model: 36 of 40 facts), so P4 would mostly test one token. main-001/002 used the old wording: their P4 results may be affected (not checked).
  - **Counting the model's own answers (researcher, 2026-12-29; only for the *too hard* warning and the "answered" score):** up to 20 tokens are generated and the first sentence counts. Feelings rows have `accepts`: other word forms (pride for proud) and other feelings that fit the situation, written blind to model answers, trimmed by the researcher (2026-12-29, removals only) and fixed before the 27B sees the prompts (`reviews/pilot-accepted-words.md`). Never used for the lens score or the pick. The report lists every answer marked wrong (`counted_wrong`); a form missed there is reported, not added afterwards.
  - **Prefill (checked on the 27B tokenizer and the tiny model, 2026-12-28):** the reply is started with the sentence itself, so the last token is the prompt's last word ("feels"), not a template token.
  - **Each group's own minimum (researcher, 2026-12-28, before any J++ result):** a layer also needs recall@25 ≥ `band.min_recall_each` (0.25; judgement, half the mean bar) on feelings **and** on two-step. A layer below it breaks the run. The rule stays even if no late layer passes: no run at all → backup 54–57.
  - **How to report a used backup:** as a finding with its numbers, e.g. "no block of layers met our lens bar; the main test used the backup layers fixed in advance". Always state that the bar was not met (P5 stays `passed: false`), and mark lens results there (H2, B, D) **low-trust**. The whole-valence erase (E) uses no lens direction, so it keeps its normal trust.
  - **Word filter (researcher, 2026-12-28):** tokens with no letter or digit are left out before ranking, the same for J++, plain J-lens and the logit lens (`word_filter.py`; J++ authors' rule; hides 5,890 of 248,077 tokens on the 27B tokenizer plus empty output rows, none of our targets). It can only raise recall, so it makes the 50% and 25% bars slightly easier: report unfiltered recall next to it. Used in P5, step 1 of spec 07 and H2b. **Not** used in P4 (compares with the model's own next token, which may be punctuation; agent's call) nor in the dose ceiling's reference erase (J-paper style; agent's call).
  - Erase the first third of the band, at least `band.min_layers` layers. Read layer as before.
  - Reported, never used to pick: plain J-lens, plain-text format, plain logit lens, median rank of the target, the band each prompt set alone gives; recall per kind, for any listed synonym, at the end of the clue, and on prompts the model itself answers right (its own first 8 tokens are saved); how many answers start with a filler word ("very", "a little") and recall without them; every target's rank per prompt and layer. No "answer with one word" instruction: it would change the prompt.
  - If most erased layers are in 20–50 (tie: middle), the main run is the middle test and the later check erases 54–57 (spec 07).
- Main pilot (T12, main-001, 2026-12-10): **P4 failed** (top-1 0.80 vs 0.75, margin 0.05 < 0.10; logit lens 0.85 > 0.80; top-5 1.0). Researcher accepted it as a **disclosed fail**, after seeing the result: thresholds unchanged, P4 stays failed, main-002 goes on to P5/P6 with `pilot.accepted_p4_hook = "block_output"`. A top-5 fail, or a fail of any other check, still stops.
- Note: J's France→China success was 76–101 of 192 prompts on Claude. The 10% bar is low on purpose, because open models are weaker.

### H2a: gradient-pursuit split (stage `h2`, per band layer)
**Gradient pursuit, non-negative** (Blumensath & Davies 2008 style; k ≤ ~25 from J):
```
input:  x (unit valence vector v_ℓ), atoms D = [û_{ℓ,1} … û_{ℓ,V}]  (d × V)
r = x; S = {}; c = 0 (length V); err_prev = ||x||²
repeat up to k_max times:
    g = Dᵀ r
    i = argmax g;  if g_i ≤ 0: stop
    S = S ∪ {i}
    g_S = g restricted to S
    step = (g_Sᵀ g_S) / ||D_S g_S||²
    c_S = max(0, c_S + step · g_S)
    r = x − D c
    if (err_prev − ||r||²) / ||x||² < tol: stop
    err_prev = ||r||²
output: c (sparse, ≥ 0), J-part p = D c, non-J part q = x − p
```
- **J-share** `R²_J = 1 − ||q||² / ||x||²` (fraction of v explained by the J-part).
- Save `u_J/<ℓ> = p/||p||`, `u_nonJ/<ℓ> = q/||q||`, plus `p`, `q`, selected token IDs, decoded tokens and coefficients.
- **Null:** `h2.n_random_null` (⚠️ 200) random directions `unit(a_i − a_j)` from random pairs of neutral-text activations (same kind of object as v: a difference of activations). Split each; record its R²_J distribution.
- **Control concept:** split `c_ℓ` (from 03) the same way.
- **Valence-token mass:** share of coefficient mass in `c` on `valence_tokens` words.

### H2b: per-prompt top-k ranks
- Texts: emotional = `heldout_generated` + `heldout_ai_only`; baseline = `neutral`; control = `formal_pairs` (formal side).
- Ranks are among words only (word filter of 2026-12-28, see the pilot rule above); unfiltered numbers are reported next to them, the grade uses the filtered ones. Changed after the pre-registration, before the freeze and any main result: disclose.
- For each text and band layer: lens readout at every text position from token `h1.skip_tokens` on (template tokens excluded; same span rule as H1, so all groups are read alike); best rank of any single-token `valence_tokens` word over positions. **Hit** = best rank ≤ `h2.topk` (25).
- **Valence lift** = hit rate (emotional) − hit rate (neutral). **Control lift** = hit rate of `control_tokens` on formal texts − on neutral texts.
- Bootstrap CI for each lift, resampling each group's texts separately (the groups are different texts, so they can't be paired).

### H2 grading (pre-registered, at `h1.read_layer`; all band layers reported)
| Part | Pass if |
|---|---|
| (a) | R²_J(valence) > 95th percentile of the null **and** > R²_J(control) |
| (b) | Valence lift CI excludes 0 (lift > 0) |

**Strong** = (a) and (b). **Partial** = one of them. **Against** ("not on the whiteboard") = neither. All three are valid results (D2). H3 runs in every case.

### Edge cases
- Pursuit picks no atom (all correlations ≤ 0) → `p = 0`: u_J undefined → save a flag; spec 05 skips run B for that layer and reports it.
- `||q||` ≈ 0 (v fully in J-space) → same flag for u_nonJ and run D.
- Ties in argmax → lowest token ID (deterministic).
- Max-over-positions favours longer texts → report mean text length per group; groups are length-matched by design (same generation lengths).
- Multi-token valence words → skipped in H2b, listed in the report (J §9.1).

## Testing Decisions
**Acceptance criteria:**
1. Loader, form A, toy file: shapes check passes; `vectors(ℓ)` equals `W_U J_ℓ`.
2. Loader, wrong d or unknown tensor names → error that lists what was found.
3. With `J = I`, `readout(h, last layer)` equals the tiny model's logits at that position (logit-lens identity; tolerance 1e-4). This also checks hook indexing.
4. Gradient pursuit, toy: dictionary of 500 random unit atoms in ℝ⁶⁴, x = a non-negative mix of 3 atoms → recovers exactly those 3, with R²_J > 0.99.
5. Gradient pursuit returns only non-negative coefficients and at most `k_max` non-zeros.
6. Gradient pursuit on x orthogonal to every atom's positive side (all correlations ≤ 0) → empty support, p = 0, flagged.
7. `p + q = x` exactly (tolerance 1e-6), and R²_J ∈ [0, 1].
8. Swap formula, toy: with h = 2·v_A + 0.5·v_B, swap gives h' = 0.5·v_A + 2·v_B plus the untouched rest.
9. Band rule on a toy recall curve: picks the first layer ≥ 0.5 and the last layer ≤ 0.92 depth; no layer ≥ 0.5 → pilot fails.
10. Hook-convention check picks the convention with higher agreement on a toy lens where only one convention is correct.
11. H2b: a toy readout that ranks " good" 3rd at one position → hit; ranked 40th everywhere → no hit; template positions are ignored.
12. Grading rule gives strong / partial / against correctly on four hand-made inputs.
13. The pilot writes proposals to its report and **does not** edit the config file.
14. Tiny-model + toy-lens run of `h2` writes `u_J/<ℓ>` and `u_nonJ/<ℓ>` for every band layer and a schema-valid report.
15. GPU (`@pytest.mark.gpu`, pilot): the real lens loads, P1–P6 run, and the report has every field.
16. Dev run: the lens fitted with `anthropics/jacobian-lens` loads through the same loader, then goes through P1–P6 and H2 end to end on Qwen3-1.7B; failed thresholds appear as warnings, not crashes.
17. Structure check of the pinned 27B lens file runs on Colab without loading the 27B model, and records keys, dtypes, shapes and layers.
18. `fit_lens` records the repo commit, corpus, prompt count and layers in its artifact, and refuses to run in `main` mode (D8: the main run uses the Neuronpedia file unless the researcher decides otherwise).

**Modules tested:** lens loader, readout, pursuit, swap, band rule, hook check, H2 metrics, grading. **Prior art:** `anthropics/jacobian-lens` has reference code; compare our pursuit to theirs on the same toy input if its license allows reading it. Our spec stays the contract.

## Out of Scope
- Re-fitting the lens for the **27B** model (old D8 fallback, plain J-lens). Only if the Modal pilot fails on the lens itself, and only after the researcher decides. (Fitting for the small dev model **is** in scope: stage `fit_lens`.)
- Broadcast-head ablation, good↔bad swap, objection test (extras, described only).
- Multi-token concepts (J Appendix A.9). Noted as a limit.

## Further Notes
- J++'s weights were tuned on labelled readout tasks that include multi-hop facts, so our two-step scores may flatter it. Say so in the write-up (ADR 0001).
- J-share on Claude was usually ≤ 10% of activation **variance** for J-space content generally. A small R²_J for v is not automatically "against"; the null comparison decides.
- menelly/vspace-jlens (2026, not peer-reviewed) measured something close to H2a on six open models. Read its README for pitfalls before implementing; don't copy its numbers into our claims.
