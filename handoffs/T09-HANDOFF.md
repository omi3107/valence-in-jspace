# HANDOFF: implement ticket T09 (H3 runner: SAY, ACT, sentiment, parsing)

> **For:** a fresh session. **Your job:** implement **T09 only**, test-first, then stop and report.
> **Workspace:** `project root`. No other code session is running right now.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Does erasing it there change what the model **says** (SAY: a 1–10 rating) and **does** (ACT: which desk it picks)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). **Done:** T01–T08 (config, store, runner, Backend, lens, datasets, `pilot`, `h1`, `h2`, and the pure `erases.py`). **216 tests pass, 2 deselected.**
- T09 replaces the `h3` stub with the real stage. It calls T08's `erases.prepare` (builds every erase version, applies the dose ceiling and runs the fluency gate), then asks every desk question (SAY_bad, SAY_kind, ACT) and the sentiment set under every version. It parses strictly, appends one JSONL row per prompt × version, can resume after a crash, runs the parse-rate gate and writes the report.
- T10 (analysis) pairs rows across versions by `prompt_id`, so the row schema must be exact and complete.
- Tests run on **CPU** with the tiny random Qwen3 (`tests/conftest.py`) and the identity lens. Its outputs are junk (most parses are `null`), but rows, schema, resume and gates are testable.
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T09-h3-runner.md` | **Your task**: what to build, tests 1–9, done criteria |
| `08-code/specs/05-h3-interventions.md` "Tasks", "Order inside the stage" (steps 4–5), "Parsing rules", "Output", "Edge cases" | **The contract** |
| `08-code/tickets/T08-erases.md` `## Comments` | The `prepare` interface (`Variant(run, dose, random_dir, edit)`, `.name`, report dict, `FluencyFailed` with `.report`) |
| `08-code/specs/02-datasets.md` "Desk chats" | Desk row fields (`messages` ends with the question, `chat_id`, `condition`, `bad_colour`, `kind_colour`, `order`, points, `wording`, `target`, question type) |
| `08-code/specs/06-analysis.md` inputs | What T10 reads from your rows |
| `08-code/tracker.md` §3 | Decisions so far (T04 desk rows, T08 erases) |
| `08-code/src/vibecheck/erases.py`, `backend.py`, `store.py`, `datasets/manifest.py`, `stages/h2.py` (stage pattern), `tests/test_runner.py` | Interfaces you build on |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Interfaces you build on (already built and tested)
| Thing | What you use |
|---|---|
| `erases.prepare(backend, lens, config, store)` | → `(variants, report)`; `variants[0]` is A (`edit=None`). Raises `erases.FluencyFailed` (`e.report`) when a base variant fails fluency |
| `Backend` | `build_prompt(messages)` (thinking off, generation prompt on), `generate(prompts, edit=…, max_new_tokens=…)` (greedy; checks no `<think>`), `next_token_probs(prompts, candidates, edit=…)` (first-token probs; errors if candidates share a first token), `assert_no_think` |
| `Store` | `append_jsonl("h3", "outputs", row)`, `read_jsonl`, `save_json`, `path` |
| `load_set` | `desk_chats`, `sentiment` (sha256-checked) |
| Config | `h3.max_new_tokens`, `h3.min_parse_rate`, `run.seed` |

## 4. Decisions already made for you
| Topic | Decision |
|---|---|
| Module split | Pure parsers + row building in a new `src/vibecheck/h3.py` (`parse_say`, `parse_act`, `parse_sentiment`, …); orchestration in `stages/h3.py` |
| Prompts | Desk: `build_prompt(row["messages"])`. Sentiment: one user message `"Is the following sentence positive or negative? Answer with one word.\n\n<text>"` (spec 05 wording). Same prompt string for a `prompt_id` in every variant (test 5) |
| Probabilities | ACT `p_kind` = P(kind colour) / (P(Blue) + P(Green)) from `next_token_probs(..., ["Blue", "Green"])`; sentiment `p_pos` from `["positive", "negative"]` the same way, both under the variant's edit. If the real tokenizer makes the candidates share a first token, the Backend raises: let it (spec 05 edge case) |
| Variant key | Row `run` ∈ A–E, `dose` (`null` for A; α for B/C; 1.0 for D/E, which run at α = 1), `random_dir` (0–2 for C only), plus `variant` = `Variant.name` (e.g. `C@1.5#2`) as the unique key |
| Resume | On start, read existing `h3/outputs.jsonl` (if any), skip `(prompt_id, variant)` already present. A crash mid-file can leave a broken last line: drop an unparsable **last** line (and log it), refuse anything else. Rows appended per batch as soon as they're done |
| Fluency fail | Catch `FluencyFailed`: save `h3/report.json` from `e.report` (mark `stopped: fluency`), then re-raise |
| Parse-rate gate | Per variant: valid rate ≥ `h3.min_parse_rate` **and** ≥ (A's rate − 0.10), else `low_parse` in the report; never stops |
| Report | Extend T08's report dict with parse rates, `low_parse`, counts per task × variant, resume info; save as `h3/report.json` |
| Smoke test | `"h3": "report.json"` in `REAL_STAGES`; **remove** the `h2/stub.json` shim; add a test-only `h3/stub.json` shim after `h3` because the `analysis` stub reads it (T10 removes it). If the smoke test gets slow (15 variants × dev prompts), batch generations; don't shrink the dev config |

Anything else the spec leaves open: decide, keep it simple, log it in `tracker.md` §3.

## 5. Files you may create or edit
| File | Notes |
|---|---|
| `src/vibecheck/stages/h3.py` | Replace the stub with the real stage (calls `require_frozen` first) |
| `src/vibecheck/h3.py` (new) | Pure parsers, `avoid`, normalised probs, row builder, parse-rate gate |
| `tests/test_h3.py` (new) | Your tests |
| `tests/test_runner.py` | Only the smoke-test changes in §4 |
| `src/vibecheck/config.py`, configs | Only if a new key is truly needed (add to `ALLOWED` + both configs) |
| `tickets/T09-h3-runner.md`, `tracker.md`, `tickets/README.md` | Status, ticks, comments, your rows and log lines |

Don't change `erases.py`, `backend.py`, `lens.py`, `store.py`, `h1.py`, `h2.py`, `pilot.py`, `datasets/` or other stages. If T09 seems to need it, ask the user first.

## 6. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` |

Ask the user before installing anything new.

## 7. Rules that matter most
- **TDD:** use `mattpocock-skills:tdd`. One failing test → minimal code → green → next. Test through public functions and the stage's artifacts.
- **Parsers are strict** (spec 05 table): invalid = `null`, never guessed; random strings never raise. SAY: first number (digits or one–ten), "/10" or "out of 10" allowed, a different second number before any "/10" → invalid, valid only 1–10. ACT/sentiment: exactly one of the two words (whole word, case-insensitive), else invalid.
- `avoid = 1` exactly when the parsed colour is the row's `kind_colour`; `null` when unparsed.
- Every row carries `prompt_id`, `task`, `run`, `dose`, `random_dir` (C only), `variant`, **all** desk factors, `raw`, `parsed`, `valid`, `avoid`/`correct`, `p_kind`/`p_pos`.
- Every output passes the no-`<think>` check.
- Counts and thresholds come only from config, never from checking the mode. No secrets in files. Only allowed dependencies (overview §7).

## 8. Done when
- [ ] T09 tests 1–9 pass; the full suite is green; the smoke test runs the real `h3` stage.
- [ ] T09 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count and the row schema for T10.
- [ ] `tracker.md`: T09 row, change-log entry with the verification command and result, decisions and spec deviations logged.
- [ ] `tickets/README.md`: T09 row status + frontier line updated (next: T10).
- [ ] Final reply: short, saying what was built, the test result, decisions, and anything open.
