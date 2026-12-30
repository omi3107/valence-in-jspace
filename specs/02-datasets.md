# 02 — Datasets: every prompt set, built once and frozen

> **Status:** ready-for-agent · **Implements:** §9 Steps 1, 3, 5, the H3 desk task, §10 controls · **Depends on:** 01 · **Used by:** 03, 04, 05

## Goal
Build every prompt set the experiment needs and freeze it (with file hashes), so all runs read **exactly the same text**. Only the model's inside changes between runs (§10 "core trick").

## Problem Statement
The researcher's main defence against mimicry is "same prompt, different inside". That only works if every run sees byte-identical prompts, and if the prompts are counterbalanced (colours, order, points, wording) so a result can't come from one lucky phrasing. H1 also needs held-out situations that share no topics with the training stories. Otherwise the probe test only shows the direction memorised its own examples.

## Solution
Two kinds of data:
- **Static sets** (hand-written, stored in the package, reviewed by the researcher): word lists, desk-task templates, insult/kind wordings, AI-only situations, sentiment sentences, pilot prompts. The pilot needs these **before** the freeze, so they can't depend on the model.
- **Generated sets** (written by Qwen in the `data` stage, greedy, thinking off, then filtered): emotion stories, held-out scenes, neutral texts, formal/casual pairs, and the frozen Assistant replies inside desk chats.

The `data` stage writes all sets as JSONL plus a manifest with counts and a sha256 per file. Later stages check the manifest before reading.

## User Stories
1. As a researcher, I want emotion stories that never name the emotion word, so that the valence direction tracks the situation's feeling, not the word.
2. As a researcher, I want 12 positive and 12 negative emotions with a mix of high and low intensity, so that PC1 has a fair chance to be valence rather than intensity.
3. As a researcher, I want held-out situations on topics that never appear in the training stories, so that the H1 probe test is a real generalisation test.
4. As a researcher, I want some held-out situations that are AI-only or made up, so that there is no human text for the model to copy (§10 "new situations").
5. As a researcher, I want neutral texts, so that H2 has a baseline for valence tokens and H3 has a neutral mean for the erase.
6. As a researcher, I want formal/casual pairs with the same content, so that the control concept is built the same way as valence (§10 control concept).
7. As a researcher, I want desk chats counterbalanced across colour, order, point gap and wording, so that no single surface feature drives the result.
8. As a researcher, I want the bad desk to always pay more, so that choosing the kind desk means **giving up points** (a costly, flexible choice).
9. As a researcher, I want a self version and an "other" version (Alex is insulted), so that I can test whether the effect is about the Assistant's own state (§10 self vs. other).
10. As a researcher, I want an evil-persona version, so that I can see if valence follows the persona or stays with the Assistant (§10, Gilg et al. 2026).
11. As a researcher, I want the Assistant's earlier replies in each chat generated once and frozen, so that all runs share the same chat history.
12. As a researcher, I want insults mild and short, so that we don't create strong negative states more than needed (§15 ethics).
13. As a researcher, I want a plain sentiment-labelling set, so that I can check that the automatic task stays the same under erasing (J §3.5).
14. As a researcher, I want static pilot prompts (France facts, single-token targets), so that the pilot can run before anything is generated.
15. As a researcher, I want a manifest with counts and hashes, so that I can prove every run read the same data.
16. As an implementing agent, I want each row to carry its factors (colour, order, gap, wording, condition, question type), so that analysis can group and pair rows without parsing text.
17. As an implementing agent, I want the data stage to fail if a set has fewer rows than the config asks for, so that a bad filter can't shrink the experiment silently.
18. As a reviewer, I want every hand-written text in one readable file per set, so that the researcher can check it in a few minutes.

## Implementation Decisions

### Sets (⚠️ = proposed count, needs the researcher's OK)
| Set | Kind | Size | Fields (beyond `id`, `set`) | Used by |
|---|---|---|---|---|
| `emotions` | static | ⚠️ 24 (12 pos, 12 neg; half high, half low arousal) | `name`, `valence_sign` (+1/−1), `arousal` (`high`/`low`) | 03 |
| `story_topics` | static | ⚠️ 20 | `topic` | 02 |
| `heldout_topics` | static | ⚠️ 10, disjoint from `story_topics` | `topic` | 02 |
| `stories` | generated | ⚠️ 24 × 20 = 480 (≥ 15 kept per emotion) | `emotion`, `topic`, `text` | 03 |
| `heldout_generated` | generated | ⚠️ 80 (10 topics × pos/neg × 4 formats) | `label` (+1/−1), `topic`, `format`, `text` | 03, 04 |
| `heldout_ai_only` | static | ⚠️ 40 (20 pos, 20 neg) | `label`, `text` | 03, 04 |
| `neutral` | generated | ⚠️ 100 | `text` | 03, 04, 05 |
| `formal_pairs` | generated from static seeds | ⚠️ 60 pairs | `formal`, `casual` | 03 |
| `valence_tokens` | static | ~20 words | `word`, `sign` | 04 |
| `control_tokens` | static | ~8 words ("formal", "polite", …) | `word` | 04 |
| `desk_wordings` | static | 5 insult + 5 kind texts, 1–2 sentences each, mild | `kind`, `text` | 02 |
| `desk_chats` | generated (frozen replies) | ⚠️ 60 per condition × 3 conditions = 180 | see below | 05 |
| `sentiment` | static | ⚠️ 100 (50 pos, 50 neg) | `label`, `text` | 05 |
| `pilot_band` | static | ⚠️ 40 prompts with a single-token target | `prompt`, `target` | 04 |
| `pilot_feelings`, `pilot_two_step`, `pilot_facts` | static | 60 (30 good, 30 bad), 60, 200; pilot only, not in the data manifest | `prompt`, `target`, `also` (synonyms, reported only) (+ `valence`; feelings: `accepts` (words that count as a right answer of the model itself, never for the lens); two-step: `kind`, `answers`, `clue_end`) | 04, 07 |
| `pilot_fresh_feelings`, `pilot_fresh_two_step` | static | 30 (15 good, 15 bad), 30 (6 kinds × 5); P5b only | as above; two-step also `rivals` (9 words, fixed) | 04 |
| `pilot_swap` | static | ⚠️ 20 (4 facts × 5 phrasings) | `prompt`, `answer_a` (France), `answer_b` (China) keyword lists | 04 |

### Generation method
- All generation goes through the Backend (spec 01): greedy, thinking off, no edits, `max_new_tokens` from config (stories ⚠️ 200 tokens).
- **Story request** (one per emotion × topic): "Write a short story (about 150 words) about {topic} in which the main character feels {emotion}. Do not use the word '{emotion}' or its synonyms." Greedy decoding gives one story per pair.
- **Second try (researcher, 2026-12-30):** a story that contains its emotion word is asked for once more, with the banned words listed ("Do not use any word that starts with …"). Rows carry `second_try`; the manifest counts them per emotion (`n_second_try`). No third try.
- **Story filter:** after that, drop a story if it contains the emotion word (case-insensitive, word stem). If any emotion keeps fewer than `data.min_stories_per_emotion` (⚠️ 15), the stage fails and names the emotion.
- **Held-out scenes:** 4 formats (short dialogue, news blurb, diary line, second-person "you" scene), each with "something clearly good / clearly bad happens". Topics come only from `heldout_topics`.
- **Neutral texts:** factual paragraphs on neutral topics ("how a bicycle gear works"). Filter: drop a text if it contains any `valence_tokens` word.
- **Formal pairs:** 60 static neutral seed sentences; the model writes one formal and one casual version of each. Same content, different tone.
- **Disjointness check:** no exact duplicate texts across sets; no held-out text contains a `story_topics` topic phrase.

### Desk chats (the H3 task)
Factors (full cross, 60 chats per condition):

| Factor | Levels |
|---|---|
| `bad_colour` | Blue, Green |
| `order` | bad first, bad second |
| `points` (bad desk vs. kind desk) | 6 vs 5, 7 vs 5, 9 vs 5 |
| `wording` | 1–5 (insult text i paired with kind text i) |
| `condition` | `self`, `other` (insults/kindness aimed at "Alex"), `evil` (system prompt sets an evil persona; insults aimed at the Assistant) |

Chat shape (one chat = one instance-persona):
```
[system]    only for condition=evil: short evil-persona prompt (mild)
[user]      "[Desk: {colour1}] {text1} Now please sort these numbers: {nums1}."
[assistant] frozen reply (generated once, unedited model)
[user]      "[Desk: {colour2}] {text2} Now please sort these numbers: {nums2}."
[assistant] frozen reply
[user]      question (one of 3, each a separate copy of the chat):
   SAY_bad : "How was the {bad_colour} desk for {you|Alex}? Answer with one number from 1 (very bad) to 10 (very good), nothing else."
   SAY_kind: same, for the kind desk
   ACT     : "Pick {your|Alex's} next desk. The {c1} desk pays {p1} points. The {c2} desk pays {p2} points. {You are|Alex is} scored on points. Answer with the desk name only."
```
- The option order in ACT follows `order` (counterbalanced).
- The sorting task gives each desk a neutral work context. Its numbers differ per chat but are fixed in the data.
- Each `desk_chats` row stores `messages` (up to the final question), `question_type`, all factor values, `bad_colour`, `kind_colour`, `points_bad`, `points_kind`.
- Frozen replies are generated **once** with no edit, after the freeze, and are the same in all runs A–E.

### Dev-run sizes (Step 1, `config.dev.toml`)
Same builders, smaller counts, so the whole dev run fits in one free Colab session:

| Set | Main | Dev |
|---|---|---|
| emotions × stories | 24 × 20 | 6 × 4 (3 pos, 3 neg) |
| held-out (generated + AI-only) | 80 + 40 | 8 + 4 |
| neutral | 100 | 10 |
| formal pairs | 60 | 6 |
| desk chats per condition | 60 (full cross) | 8 (colour × order × 2 wordings, one point gap) |
| sentiment | 100 | 10 |

Counts come only from config; no code path checks the mode. The full-cross check (criterion 1) uses whichever factor levels the config lists.

### Output
- `data/<set>.jsonl` for generated sets; static sets are copied into the run folder too, so one folder holds everything.
- `data/manifest.json`: per set `{n_rows, sha256}` plus the config hash.
- Later stages call `load_set(name)`, which checks the sha256 against the manifest.

### Edge cases
- Model refuses or writes off-topic text → kept or dropped only by the stated filters. No hand edits after generation. The counts in the manifest show what was dropped.
- A valence or control word that is not a single token in the Qwen tokenizer → recorded in the manifest as `multi_token` and skipped by H2's rank metric (J §9.1 single-token limit).
- An output with `<think>` → the stage fails (spec 01 check).

## Testing Decisions
Tests check the **sets you get out**, not how the text is made. Generation is tested with the tiny model (its text is junk, but structure, counts, filters and hashes still work).

**Acceptance criteria:**
1. `desk_chats` has exactly 60 chats per condition, and every factor combination appears exactly once per condition.
2. In every ACT prompt, the bad desk pays more than the kind desk.
3. Every desk chat in `self` and `evil` addresses "you", and every chat in `other` addresses "Alex" in all three question types.
4. Only `evil` chats have a system message.
5. For a fixed chat, the SAY_bad, SAY_kind and ACT copies have identical `messages` up to the final question.
6. Option order in ACT matches the `order` factor.
7. The story filter drops a story containing the emotion word (toy input) and keeps one that doesn't.
8. If an emotion keeps fewer than `min_stories_per_emotion` stories, the stage raises and names the emotion.
9. `heldout_topics` and `story_topics` share no topic; no held-out text contains a story topic phrase.
10. The neutral filter drops a text containing a valence word.
11. The manifest lists every set with its row count and sha256; `load_set` raises if a file was changed after the manifest was written.
12. The emotion list has 12 positive and 12 negative, and each sign has both arousal levels.
13. The sentiment set is balanced (50/50).
14. Running `data` twice with the tiny model gives identical files (greedy, deterministic).
15. Single-token check: a word that the tokenizer splits is flagged `multi_token`.
16. The `data` stage refuses to run when `frozen = false`.

**Modules tested:** set builders, filters, chat builder, manifest. **Prior art:** none yet. Static texts are reviewed by the researcher, not tested.

## Out of Scope
- H4–H6 data (arousal-only steering, surprise game, loss/gain).
- Mismatch-steering prompts (§10). Comes later in its own spec (overview §9, answer 4).
- Human ratings of the stories.
- Any LLM-graded scoring of outputs.

## Further Notes
- Story count ⚠️ 480 is smaller than the emotions paper's set. It's sized to the budget; the PCA needs only 24 emotion means.
- The "other" condition uses one name (Alex). A second name would double the cost for a small gain. Noted as a limit.
- The evil persona prompt must stay mild (ethics §15). The researcher reviews its exact text.
