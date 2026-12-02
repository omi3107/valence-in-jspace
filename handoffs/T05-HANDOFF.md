# HANDOFF: implement ticket T05 (H1: valence direction + held-out test)

> **For:** a fresh session. **Your job:** implement **T05 only**, test-first, then stop and report.
> **Workspace:** `project root`. T06 (pilot) may run in another session at the same time: see §5 for shared files.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Does erasing it there change what the model **says** (SAY) and **does** (ACT)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). **Done:** T01 (config, store, runner, stubs), T02 (Backend), T03 (J-lens loader), T04 (all datasets + real `data` stage). **82 tests pass, 1 deselected.**
- T05 replaces the `h1` stub. It builds the valence direction **v** per band layer with the **emotions-paper method** (D3): story activations → emotion means → emotion vectors (mean − equal-weight overall mean) → PC1 (SVD), sign fixed so positive emotions score higher. Plus a control direction (formal − casual) and a held-out test at one pre-registered layer.
- v is used by H2 (T07) and H3 (T08), so it must be correct, unit-norm float32, and saved per band layer.
- Tests run on **CPU**: pure functions on **toy tensors with a planted answer**, plus one tiny-model stage run (tiny random Qwen3 in `tests/conftest.py`; its numbers are junk, shapes and files are not).
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T05-h1-valence.md` | **Your task**: what to build, tests 1–12, done criteria |
| `08-code/specs/03-h1-valence.md` | **The contract**: inputs/outputs, method steps 1–6, H1 test, pass rule, edge cases |
| `08-code/specs/00-overview.md` §4–§5, §7 | Artifacts, config keys, shared rules |
| `08-code/specs/02-datasets.md` | Row shapes of `stories`, `emotions`, `heldout_generated`, `heldout_ai_only`, `formal_pairs` |
| `08-code/tracker.md` §3 | Decisions so far (hook/norm finding, T04 data decisions, the smoke-test shim) |
| `08-code/src/vibecheck/backend.py`, `store.py`, `config.py`, `runner.py`, `datasets/manifest.py`, `stages/`, `tests/conftest.py`, `tests/test_runner.py` | Interfaces you build on |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Interfaces you build on (already built and tested)
| Thing | What you use |
|---|---|
| `Backend` | `build_prompt(messages, add_generation_prompt=False)` (thinking off), `residuals(prompts, layers, positions)`: `"all"` → per-prompt `[L, tokens, d]`; `[(start, end), …]` → mean over a token span per prompt. Reads block outputs by forward hook (correct even at the last layer). Tokenizer for finding the story's token span |
| `datasets.manifest.load_set` | Loads a `data` set and **checks its sha256** against the manifest. Use it, not raw file reads |
| `Store` | `load_json`, `save_json`, `save_tensors` (safetensors + sidecar meta), `path` |
| Config | `require_frozen` (h1 must call it first), `config["h1"][…]`, `config["band"][…]`, `config["lens"]["layers"]`, `analysis.n_bootstrap`, `run.seed` |

## 4. Decisions already made for you
| Topic | Decision |
|---|---|
| Band layers ℒ | `[ℓ for ℓ in lens.layers if band.start ≤ ℓ ≤ band.end]`, all from config (set after the pilot). If any key is missing → clear error naming the key. h1 does **not** need the lens object |
| Read layer | `h1.read_layer` from config; must be in ℒ, else error |
| Story span | Story = user message, `build_prompt(..., add_generation_prompt=False)`. Average only the story's own tokens from token `skip_tokens` on; template tokens excluded. Story shorter than `skip_tokens` → use all its tokens and count it in the report |
| Ties | Score == θ → predict −1 |
| Smoke test | Patch `lens.layers`, `band.start`, `band.end`, `h1.read_layer` into the frozen dev config copy for the tiny model (same trick as `dev_config_frozen`). **Remove** T04's `data/stub.json` shim. The `h2` stub reads `h1/stub.json`, so add a test-only shim writing `h1/stub.json` after `h1` (T07 removes it). Add `"h1": "report.json"` to `REAL_STAGES` |
| Pass rule | accuracy ≥ `probe_min_accuracy` **and** CI lower bound > 0.5 **and** sign correlation ≥ `min_sign_corr` (spec 03) |

Anything else the spec leaves open: decide, keep it simple, log it in `tracker.md` §3.

## 5. Files you may create or edit
| File | Notes |
|---|---|
| `src/vibecheck/stages/h1.py` | Replace the stub with the real stage |
| `src/vibecheck/h1.py` (new, or a `valence/` module) | Pure functions: story mean, emotion vectors, PC1 + sign, explained variance, control direction, threshold, accuracy, bootstrap CI, pass rule |
| `tests/test_h1.py` (new) | Your tests |
| `tests/test_runner.py` | **Only** the smoke-test changes in §4. T06 may also edit this file: re-read it right before each edit and change only h1 lines |
| `src/vibecheck/config.py`, configs | Only if a new key is truly needed (add to `ALLOWED` + both configs). Don't add `read_layer`/band values to the configs: the pilot sets them |
| `tickets/T05-h1-valence.md`, `tracker.md`, `tickets/README.md` | Your rows and log lines only; re-read before each edit (T06 may edit them too) |

Don't change `backend.py`, `lens.py`, `store.py`, `datasets/` or other stages. If T05 seems to need it, ask the user first.

## 6. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` |

Ask the user before installing anything new.

## 7. Rules that matter most
- **TDD:** use `mattpocock-skills:tdd`. One failing test → minimal code → green → next. Test through public functions and the stage's artifacts.
- **Method = spec 03 exactly** (D3). No logistic-regression probe; the "probe" is projection + threshold.
- θ uses **training stories only**; changing held-out data must not change θ.
- Bootstrap: seeded from `run.seed`, `analysis.n_bootstrap` resamples, reproducible.
- Directions saved unit norm (1e-5) and float32: `valence/<ℓ>`, `control/<ℓ>`, `emotion_vectors/<ℓ>` in `h1/directions.safetensors`; report in `h1/report.json` (spec 03 "Inputs / outputs"). Warn in the report if |cos(v, control)| > 0.5.
- Counts and thresholds come only from config, never from checking the mode.
- No secrets in files. Only allowed dependencies (overview §7).

## 8. Done when
- [ ] T05 tests 1–12 pass; the full suite is green; the smoke test runs the real `h1` stage.
- [ ] T05 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count.
- [ ] `tracker.md`: T05 row, change-log entry with the verification command and result, decisions and spec deviations logged.
- [ ] `tickets/README.md`: T05 row status updated.
- [ ] Final reply: short, saying what was built, the test result, decisions, and anything open.
