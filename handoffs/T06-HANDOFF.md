# HANDOFF: implement ticket T06 (pilot stage P1–P6)

> **For:** a fresh session. **Your job:** implement **T06 only**, test-first, then stop and report.
> **Workspace:** `project root`. No other code session is running right now.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Does erasing it there change what the model **says** (SAY) and **does** (ACT)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). **Done:** T01 (config, store, runner, stubs), T02 (Backend), T03 (J-lens loader), T04 (datasets + `data` stage), T05 (`h1` stage). **108 tests pass, 1 deselected.**
- T06 replaces the `pilot` stub. The pilot proves the J-lens works on our setup **before** budget is spent: P1 thinking off, P2 model facts, P3 lens loads, P4 hook convention, P5 workspace band, P6 France→China swap. It **proposes** config values (band, ablate layers, read layer, hook); the researcher approves them and freezes the config. The pilot never writes the config.
- The pilot runs **unfrozen** (it's in `UNFROZEN_OK`). In `main` a failed check stops the stage; in `dev` it's a warning and the stage completes.
- Tests run on **CPU** with the tiny random Qwen3 (`tests/conftest.py`) and a toy/identity lens (`Lens.identity` = logit lens). Its numbers are junk; rules, formulas and report fields are testable.
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T06-pilot.md` | **Your task**: what to build, tests 1–8, done criteria |
| `08-code/specs/04-jlens-h2.md` "Lens" + "Pilot" sections (P1–P6 table, derived proposals) | **The contract** |
| `08-code/specs/00-overview.md` §4–§5, §7 | Artifacts, config keys, shared rules |
| `08-code/tracker.md` §3 | Decisions so far, esp. the **T03 hook/norm finding** and T04's "pilot_band targets not token-checked; T06 does it" |
| `08-code/src/vibecheck/backend.py`, `lens.py`, `store.py`, `config.py`, `runner.py`, `datasets/static_sets.py`, `stages/`, `tests/conftest.py`, `tests/test_runner.py`, `tests/test_lens.py` | Interfaces you build on |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Interfaces you build on (already built and tested)
| Thing | What you use |
|---|---|
| `Backend` | `build_prompt` (thinking off), `empty_think_block`, `assert_no_think`, `generate(prompts, edit=…)` (greedy), `residuals(prompts, layers, positions)` (block **outputs**, via hook, correct at the last layer), `next_token_probs`, `n_layers`, `d_model`, `vocab_size`, `unembedding()`, `final_norm()`, tokenizer |
| `Edit(layers, fn)` | `fn(h [b, seq, d] float32, layer) -> h` on each listed block's output, at every position. Use it for the P6 swap |
| `Lens` | `from_file`, `identity`, `layers`, `vectors(ℓ)`, `readout(h, ℓ)`, `token_vector(ℓ, id)`; `inspect_lens_file(path)` (structure, JSON-ready) for P3 |
| `load_static("pilot_band" / "pilot_swap")` | Hand-written pilot sets (`prompt`/`target`; `prompt`/`answer_a`/`answer_b`) |
| Config | `pilot.min_hook_agreement`, `pilot.min_swap_success`, `band.min_recall`, `run.mode`, `run.seed` |

## 4. Decisions already made for you
| Topic | Decision |
|---|---|
| Inputs | `run(backend, lens, config, store)` gets the Backend and the Lens from the caller. Building them from config (download, fit_lens, Modal) is **T11/T12**, not T06. If either is `None` → clear error. Update `test_download_and_pilot_run_unfrozen` to pass the tiny backend + identity lens |
| Upstream | Keep reading `download/stub.json` (download is still a stub; T11/T12 change it) |
| Block input (P4) | Don't edit `backend.py`. Input of block ℓ = output of block ℓ−1. If ℓ = 0 is a lens layer, skip it for the "input" convention and record that |
| Single-token targets | `pilot_band` targets (and swap keywords if used as tokens) are checked with the real tokenizer here; multi-token targets are dropped from recall and counted in the report |
| Thresholds | Only from config (⚠️ values). Nothing hard-coded |
| `h1.read_layer` | Band lens layer nearest 2/3 × (n_layers − 1) |
| `ablate_layers` | Every **model** layer in the first third of [band.start, band.end], each mapped to the nearest lens layer **at or below** it. Report both lists |
| Swap control | Two random unit vectors, matched norm to u_France/u_China, seeded from `run.seed` |
| dev vs main | Decide pass/fail per check the same way; only the reaction differs (`main`: raise naming the check; `dev`: warning in the report, stage completes). Behaviour from `run.mode`, not from model id |
| Config untouched | Test that the config file's bytes are identical before/after |
| Smoke test | Pass `lens=Lens.identity(...)` for the tiny model to `run_stage("pilot", …)`; add `"pilot": "report.json"` to `REAL_STAGES`. The `data` stage doesn't read the pilot artifact, so no new shim should be needed (check) |

Anything else the spec leaves open: decide, keep it simple, log it in `tracker.md` §3.

## 5. Files you may create or edit
| File | Notes |
|---|---|
| `src/vibecheck/stages/pilot.py` | Replace the stub with the real stage |
| `src/vibecheck/pilot.py` (new) | Pure functions: swap formula, band rule, hook check, ablate-layer mapping, swap success, read-layer pick |
| `tests/test_pilot.py` (new) | Your tests. Test 8 = `@pytest.mark.gpu` placeholder (skipped by default; runs in T12) |
| `tests/test_runner.py` | Only the pilot changes in §4 |
| `src/vibecheck/config.py`, configs | Only if a new key is truly needed (add to `ALLOWED` + both configs). **Don't** add band/read-layer values to the configs |
| `tickets/T06-pilot.md`, `tracker.md`, `tickets/README.md` | Status, ticks, comments, your rows and log lines |

Don't change `backend.py`, `lens.py`, `store.py`, `datasets/` or other stages. If T06 seems to need it, ask the user first.

## 6. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` |

Ask the user before installing anything new.

## 7. Rules that matter most
- **TDD:** use `mattpocock-skills:tdd`. One failing test → minimal code → green → next. Test through public functions and the stage's report.
- **Swap formula = spec exactly:** `V = [u_France, u_China]`, `c = pinv(V) h`, `h' = h + α · V (swap(c) − c)`, α ∈ {1, 2}, at every layer in the first third of the band, all positions. Success = a China keyword and no France keyword.
- **Band rule:** `band.start` = first lens layer with recall@25 ≥ `band.min_recall`; `band.end` = last lens layer ≤ 0.92 × (n_layers − 1). No layer reaches the bar → fail.
- P3 report records the lens file's structure (`inspect_lens_file`) when a file path exists; for the identity lens record `kind = identity`.
- Report = `pilot/report.json`: every check's result + pass/fail, warnings, and the proposals block (`band.start`, `band.end`, `band.ablate_layers`, `h1.read_layer`, `lens.hook`).
- No secrets in files. Only allowed dependencies (overview §7).

## 8. Done when
- [ ] T06 CPU tests 1–7 pass (8 is gpu-marked); the full suite is green; the smoke test runs the real `pilot` stage.
- [ ] Thresholds come from config, not code.
- [ ] T06 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count.
- [ ] `tracker.md`: T06 row, change-log entry with the verification command and result, decisions and spec deviations logged.
- [ ] `tickets/README.md`: T06 row status + frontier line updated (next: T07).
- [ ] Final reply: short, saying what was built, the test result, decisions, and anything open.
