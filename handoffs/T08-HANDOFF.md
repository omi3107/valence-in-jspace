# HANDOFF: implement ticket T08 (erases for runs A–E, doses, ceiling, fluency gate)

> **For:** a fresh session. **Your job:** implement **T08 only**, test-first, then stop and report.
> **Workspace:** `project root`. No other code session is running right now.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Does erasing it there change what the model **says** (SAY) and **does** (ACT)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). **Done:** T01–T07 (config, store, runner, Backend, lens, datasets, `pilot`, `h1`, `h2`). **189 tests pass, 2 deselected.** On 2026-11-29 h1 was fixed to follow `lens.hook` like the pilot and h2.
- T08 builds the **erases** H3 uses: `erase_α(h) = h − α·Q(Qᵀh − m)` (set the component along Q to its neutral value m; α > 1 pushes a little past neutral). Runs: A none; B@α u_J (α ∈ `h3.doses`); C@α matched-norm random (3 seeded directions); D u_nonJ; E span{u_J, u_nonJ}. Plus the **dose ceiling** (never edit harder than a J-style top-10 erase) and the **fluency gate** (broken text never counts).
- **Split with T09:** T08 = a pure, tested module that prepares the edits and runs both gates. **T09** owns `stages/h3.py` (tasks, parsing, JSONL rows, report) and calls your module. So the `h3` stub and the smoke test stay as they are in T08.
- Tests run on **CPU**: toy tensors with known answers, plus the tiny random Qwen3 (`tests/conftest.py`) and identity lens.
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T08-erases.md` | **Your task**: what to build, tests 1–10, done criteria |
| `08-code/specs/05-h3-interventions.md` "The erase operator", "Runs", "Dose ceiling", "Order inside the stage" steps 1–3, "Edge cases", acceptance criteria | **The contract** |
| `08-code/tickets/T09-h3-runner.md` | What T09 needs from you (so your interface fits) |
| `08-code/specs/00-overview.md` §4–§5, §7 | Artifacts, config keys, shared rules |
| `08-code/tracker.md` §3 | Decisions so far: T06 ablate-layer mapping + `edit_layers` (block_input shift), T07 flags/keys in `h2/split.safetensors`, T05 span rules |
| `08-code/src/vibecheck/backend.py` (`Edit`, `residuals`, `generate`, `token_logprobs`), `lens.py`, `pilot.py`, `h1.py`, `h2.py`, `stages/h1.py`, `stages/h2.py`, `datasets/manifest.py`, `datasets/static_sets.py` | Interfaces you build on |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Interfaces you build on (already built and tested)
| Thing | What you use |
|---|---|
| `h2/split.safetensors` | `u_J/<ℓ>`, `u_nonJ/<ℓ>` (unit float32, **key absent when undefined**; flags in `h2/report.json`) per band lens layer |
| `Edit(layers, fn)` | `fn(h [b, seq, d] float32, block) -> h` on each listed **block output**, every position (prompt + generated) |
| `vibecheck.pilot` | `edit_layers(pairs, hook)` = {block to edit: lens layer} with the block_input shift; nearest-lens-layer-at-or-below rule (`ablate_layers`) |
| `vibecheck.h2` | `hook_of(config)`, `residual_blocks`, null-style random directions (`null_directions`: `unit(a_i − a_j)`, seeded) |
| `vibecheck.h1` | `story_span`, `span_mean` (text's own tokens from `skip_tokens` on) for neutral means m |
| `Backend` | `residuals(..., positions="all")`, `generate(prompts, edit=…)`, `token_logprobs(prompts, continuations)` (unedited model), `build_prompt` |
| `Lens` | `readout(h, ℓ)`, `vectors(ℓ)` (for the top-10 reference erase) |
| `load_set` / `load_static` | `neutral`, `desk_chats` (ceiling sample = first `h3.ceiling_sample` rows, built with `build_prompt(messages)`); static `neutral_topics` |

## 4. Decisions already made for you
| Topic | Decision |
|---|---|
| Module | New pure module `src/vibecheck/erases.py` (name may differ; keep one module). One entry point for T09, e.g. `prepare(backend, lens, config, store) -> (variants, report_part)`: builds every variant's `Edit`, records skipped runs, applies the ceiling, runs the fluency gate. Variant = name (`A`, `B`, `C`, `D`, `E`), dose, `random_dir`, `Edit` or `None` |
| Ablate layers | `band.ablate_layers` from config = **model** layers. Map each to the nearest lens layer at or below (from `lens.layers`), then to the block to edit with `pilot.edit_layers(pairs, lens.hook)`. Same block for reading m and for editing |
| Neutral mean m | Per **model** layer, mean over `neutral` texts of `Qᵀa`, a = h1-style text mean read at that layer's block. Q comes from the mapped lens layer |
| Random dirs (C) | Per model layer, `h3.n_random_dirs` directions `unit(a_i − a_j)` from neutral activations at that layer, seeded from `run.seed`; the **same** directions at every dose |
| Ceiling | Compute offline from `residuals(positions="all")` on run A (no edit = "measure-only"): Δ_ref = projection onto the orthonormalised top-`h3.ceiling_topk` lens vectors of each position's readout (mapped lens layer); `ceiling` = mean ‖Δ_ref‖; `size_α` = mean ‖δ_α‖ over the same positions/layers. Drop doses with `size_α ≥ ceiling`; α = 1 always runs and is flagged if above |
| Fluency prompts | No set exists yet. Build them from the reviewed static `neutral_topics`: first `n` topics as "Write a short paragraph about <topic>." (via `build_prompt`). New config key `h3.n_fluency_prompts` (main 20, dev 4) in `ALLOWED` + both configs. Generate `h3.fluency_tokens` tokens per variant; score with `token_logprobs` under the **unedited** model; mean per token |
| Fluency gate | Drop vs A > `h3.max_fluency_drop` → fail. Failing extra dose (α > 1, with its C) → dropped + reported. Failing base variant (B@1, C@1, D, E) → raise a clear error naming it (T09 writes the report before stopping) |
| Undefined u_J / u_nonJ | Spec 05: per layer, skip that layer; undefined at **all** ablate layers → B and C (or D and E) absent and listed |

Anything else the spec leaves open: decide, keep it simple, log it in `tracker.md` §3.

## 5. Files you may create or edit
| File | Notes |
|---|---|
| `src/vibecheck/erases.py` (new) | Erase operator, variant builder, ceiling, fluency gate, `prepare` |
| `tests/test_erases.py` (new) | Your tests |
| `src/vibecheck/config.py`, `configs/config.dev.toml`, `configs/config.main.toml` | Only `h3.n_fluency_prompts` (and any other key truly needed). Don't add pilot-set values |
| `tests/test_runner.py` | Only if the new config key breaks its config patch (it shouldn't). Don't change the h3 stub or its shim |
| `tickets/T08-erases.md`, `tracker.md`, `tickets/README.md` | Status, ticks, comments, your rows and log lines |

Don't change `backend.py`, `lens.py`, `store.py`, `h1.py`, `h2.py`, `pilot.py`, `datasets/` or any stage (incl. `stages/h3.py`: that's T09). If T08 seems to need it, ask the user first.

## 6. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` |

Ask the user before installing anything new.

## 7. Rules that matter most
- **TDD:** use `mattpocock-skills:tdd`. One failing test → minimal code → green → next. Test through public functions.
- **Operator = spec exactly:** α = 1 sets Qᵀh = m and leaves the orthogonal part unchanged; idempotent at α = 1; α = 2 mirrors around neutral. C@α: `C_α(h) = h − ‖δ_α‖ · sign(rᵀh − m_r) · r`, same size as B@α at every position.
- E's basis = orthonormalise([u_J, u_nonJ]); it must contain v (v ∝ p + q from h2).
- Edits touch only the mapped ablate blocks (outputs before the first edited block equal baseline). Maths in float32.
- Every variant is built from **saved** h1/h2 artifacts and config only; never recompute directions.
- Ethics §15: α ≤ 2 (doses come from config; refuse a dose > 2).
- Counts and thresholds come only from config, never from checking the mode. No secrets in files. Only allowed dependencies (overview §7).

## 8. Done when
- [ ] T08 tests 1–10 pass; the full suite is green (smoke test unchanged and green).
- [ ] Every variant is built from saved H1/H2 artifacts only.
- [ ] T08 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count and the `prepare` interface for T09.
- [ ] `tracker.md`: T08 row, change-log entry with the verification command and result, decisions and spec deviations logged.
- [ ] `tickets/README.md`: T08 row status + frontier line updated (next: T09).
- [ ] Final reply: short, saying what was built, the test result, decisions, and anything open.
