# HANDOFF: implement ticket T02 (model backend)

> **For:** a fresh session. **Your job:** implement **T02 only**, test-first, then stop and report.
> **Workspace:** `project root`.
> **Runs in parallel with:** a T03 session (J-lens loader) in the same folder. Stay inside your files (§4).

## 1. Context in 5 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). T01 (walking skeleton) is **done**: config, artifact store, plain runner, 7 stub stages, 31 tests passing.
- T02 builds the **Backend** = the only code that touches a model (seam S1): thinking-off chat prompts, read residuals, apply edits through hooks, greedy generation, next-token probs, log-probs. It also adds **tensor saving** to the store (moved from T01).
- Tests run on **CPU** with a **tiny random-weight Qwen3 model** (never the 27B model).
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T02-backend.md` | **Your task**: what to build, tests to write first (1–12), done criteria |
| `08-code/specs/01-foundation.md` → "Backend (seam S1)", "Artifact store", "Edge cases", "Testing Decisions" | Exact interface and rules |
| `08-code/specs/00-overview.md` §3 (seams), §7 (shared rules) | Seams and dependency rules |
| `08-code/tracker.md` | Code tracker: decisions and environment so far |
| `08-code/src/vibecheck/config.py`, `store.py`, `runner.py` and `tests/` | Existing code and test style to follow |
| `docs/agents/issue-tracker.md` | How tickets/status are recorded |

## 3. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` (gpu/devgpu/net markers skipped by default) |
| Tiny model that works | `Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16)` → `Qwen3ForCausalLM`, gives `hidden_states` of length n_layers+1 |

- Ask the user before installing anything new (state the package and why). The T03 session shares this venv.
- The tiny model needs a tokenizer with a chat template for `build_prompt` tests. Pick a simple local approach (e.g. a tiny tokenizer built in the test, or a template string). Don't download big files. Test 11 (`@pytest.mark.net`) uses the real Qwen3.6-27B **tokenizer only** and is skipped by default.

## 4. Files you own (T03 owns `lens.py` / `test_lens.py`; don't touch those)
| You may create/edit | Notes |
|---|---|
| `08-code/src/vibecheck/backend.py` (new) | The Backend |
| `08-code/src/vibecheck/store.py` | Only **add** `save_tensors` / `load_tensors` (safetensors + sidecar meta). Don't change existing behaviour |
| `08-code/tests/test_backend.py` (new), `tests/test_store.py` (append tensor tests), `tests/conftest.py` (new, if you need a shared tiny-model fixture) | |
| `08-code/tickets/T02-backend.md` | Status, ticks, `## Comments` |
| Shared: `08-code/tracker.md`, `08-code/tickets/README.md` | **Only your T02 row** plus your own change-log/decision lines. **Re-read the file right before each edit**, because the T03 session edits these files too |

Don't edit `config.py`, `runner.py` or the stage stubs. If T02 seems to need it, ask the user first.

## 5. How to work
- Use the **`mattpocock-skills:tdd`** skill: one failing test → minimal code → green → next. Seams are already agreed (S1 Backend); test only through the Backend's public interface.
- Follow spec 01 exactly: layer ℓ = output of block ℓ = `hidden_states[ℓ+1]`; edits at **every position**, including generated tokens; hooks always removed (context manager); edit maths in float32; left padding + attention masks; greedy decoding; `assert_no_think` accepts only the template's empty think block; prompts longer than the max length raise.
- Read `n_layers`, `d_model` and `vocab_size` from the model config. Never hard-code them.
- No secrets in files. Only allowed dependencies (overview §7).

## 6. Done when
- [ ] T02 tests 1–12 pass (11 is marked `net` and skipped by default); the full suite, including T01's 31 tests, is green.
- [ ] T02 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count.
- [ ] `08-code/tracker.md`: T02 row updated, change-log entry with the verification command and result, and any decisions or spec deviations logged.
- [ ] `08-code/tickets/README.md`: T02 row status updated.
- [ ] Final reply to the user: short, saying what was built, the test result, decisions, and anything open.
