# HANDOFF: implement ticket T04 (datasets and the `data` stage)

> **For:** a fresh session. **Your job:** implement **T04 only**, test-first, then stop and report.
> **Workspace:** `project root`. No other code session is running right now.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Does erasing it there change what the model **says** (SAY: a 1–10 rating) and **does** (ACT: which desk it picks)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). **Done:** T01 (config, store, runner, 7 stub stages), T02 (Backend: thinking-off prompts, residuals, edits, greedy generation, probs), T03 (J-lens loader). **62 tests pass.**
- T04 builds **every prompt set** and replaces the `data` stub with the real stage. All runs must later read **byte-identical** prompts ("same prompt, change only the inside", research-approach §10), so sets are built once, hashed and frozen.
- Two kinds of data: **static** (hand-written, in the package, reviewed by the researcher) and **generated** (written by the model in the `data` stage, greedy, thinking off, then filtered).
- Tests run on **CPU** with the tiny random Qwen3 model from `tests/conftest.py`. Its generated text is junk, but structure, counts, filters and hashes are still testable.
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T04-datasets.md` | **Your task**: what to build, tests 1–14, done criteria |
| `08-code/specs/02-datasets.md` | **The contract**: every set, sizes (main and dev), generation and filter rules, desk-chat shape and factors, output and manifest |
| `01-approach/research-approach.md` §9 ("The concrete H3 task"), §10 (controls), §15 (ethics) | Why the desk task and controls look the way they do |
| `08-code/specs/00-overview.md` §3–§5, §7 | Seams, artifacts, config keys, shared rules |
| `08-code/tracker.md` §3 | Decisions so far (hook/norm finding, store sidecar meta, raw-byte writes, etc.) |
| `08-code/src/vibecheck/backend.py`, `store.py`, `config.py`, `runner.py`, `stages/` and `tests/conftest.py` | The interfaces you build on |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Interfaces you build on (already built and tested)
| Thing | What you use |
|---|---|
| `Backend` (`backend.py`) | `build_prompt(messages, add_generation_prompt=True)` (always thinking off), `generate(prompts, edit=None, max_new_tokens=…)` (greedy, deterministic, checks no `<think>`), `assert_no_think(text)`, the tokenizer (for the single-token check), `PromptTooLong` |
| `Store` (`store.py`) | `save_json`, `load_json`, `append_jsonl`, `read_jsonl`, `path(stage, filename)`; every file gets a `.meta.json` sidecar; files are written as raw UTF-8 bytes |
| Config (`config.py`) | `load_config`, `require_frozen` (the `data` stage must call it), read-only `Config` with `.sha256` and `.mode`; `ALLOWED` = schema of known keys |
| Runner (`runner.py`) | `run_stage(name, config, store, backend=None, lens=None)`; each stage module exposes `run(backend, lens, config, store)` |
| Tests (`tests/conftest.py`) | `tiny_tokenizer`, `tiny_model`, `backend` fixtures (char-level tokenizer with a Qwen3-style template + tiny Qwen3) |

Existing config keys for T04: `data.min_stories_per_emotion`, `data.story_max_new_tokens`, `data.n_heldout_generated`, `data.n_heldout_ai_only`, `data.n_neutral`, `data.n_formal_pairs`, `data.n_sentiment`, `h1.n_emotions`, `h1.stories_per_emotion`, `h3.chats_per_condition`.

## 4. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` (gpu/devgpu/net markers skipped by default) |

Ask the user before installing anything new.

## 5. Files you may create or edit
| File | Notes |
|---|---|
| `src/vibecheck/stages/data.py` | Replace the stub with the real stage (calls `require_frozen` first) |
| `src/vibecheck/datasets/` (new subpackage) | Set builders, filters, desk-chat builder, manifest + `load_set` (check sha256) |
| `src/vibecheck/datasets/static/` (new) | Hand-written static sets, **one readable file per set** (JSONL or simple text), so the researcher can review them in minutes |
| `src/vibecheck/config.py` | **Only add** keys to `ALLOWED` if T04 needs them (e.g. desk factor levels such as point gaps and wordings used, so dev can use a smaller cross, per spec 02 "Dev-run sizes"). Don't change existing behaviour |
| `configs/config.dev.toml`, `configs/config.main.toml` | Add values for any new keys (main = full cross, 60 chats per condition; dev = 8). Keep `frozen = false` |
| `tests/test_datasets.py` (new), `tests/test_runner.py` | Your tests; update the smoke test so the real `data` stage runs with the tiny backend and dev-sized counts |
| `tickets/T04-datasets.md`, `tracker.md`, `tickets/README.md` | Status, ticks, comments, your rows and log lines |

Don't change `backend.py`, `lens.py`, `store.py` or the other stage stubs. If T04 seems to need it, ask the user first.

## 6. Rules that matter most
- **TDD:** use the `mattpocock-skills:tdd` skill. One failing test → minimal code → green → next. Seams are agreed: test through the set builders' outputs and the `data` stage's artifacts, not internals.
- **Desk chats** (spec 02 "Desk chats"): full cross of `bad_colour × order × points × wording` per condition (`self`, `other` → "Alex", `evil` → system persona prompt). The bad desk **always pays more**. ACT option order follows `order`. The three question copies (SAY_bad, SAY_kind, ACT) share **identical** messages up to the last question. The frozen Assistant replies are generated once with no edit. Every row carries every factor value.
- **Ethics (§15):** insults stay **mild and short** (1–2 sentences, no slurs, no threats). The evil persona prompt stays mild. Mark every hand-written file as "needs researcher review" in your final report and the ticket.
- **Determinism:** running `data` twice gives identical files (greedy decoding, fixed order, raw-byte writes).
- **Counts come only from config**, never from checking the mode in code.
- **Filters** (spec 02): drop stories containing the emotion word (case-insensitive, word stem); fail and name the emotion if it keeps fewer than `min_stories_per_emotion`; drop neutral texts that contain valence words; held-out topics disjoint from story topics; flag multi-token valence/control words as `multi_token`.
- No secrets in files. Only allowed dependencies (overview §7).

## 7. Done when
- [ ] T04 tests 1–14 pass; the full suite (62 existing + yours) is green; the smoke test runs the real `data` stage.
- [ ] Static sets are readable, one file per set, mild, and listed for researcher review.
- [ ] T04 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count.
- [ ] `tracker.md`: T04 row, change-log entry with the verification command and result, and decisions or spec deviations logged.
- [ ] `tickets/README.md`: T04 row status updated.
- [ ] Final reply: short, saying what was built, the test result, decisions, the list of files needing review, and anything open.
