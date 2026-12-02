# HANDOFF: implement ticket T07 (H2: gradient pursuit split + whiteboard metrics)

> **For:** a fresh session. **Your job:** implement **T07 only**, test-first, then stop and report.
> **Workspace:** `project root`. No other code session is running right now.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Does erasing it there change what the model **says** (SAY) and **does** (ACT)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). **Done:** T01 (config, store, runner, stubs), T02 (Backend), T03 (J-lens loader), T04 (datasets), T05 (`h1`: valence v + control c per band layer), T06 (`pilot`). **138 tests pass, 2 deselected.**
- T07 replaces the `h2` stub. H2 asks "how much of v is on the whiteboard?" (a) **gradient pursuit** splits v into a J-part p (sparse non-negative mix of ≤ `k_max` lens vectors) and a non-J part q; J-share R²_J vs. a random null and the control concept. (b) **top-25 hits**: do valence words show up in the lens readout of emotional texts more than neutral ones? Then grade **strong / partial / against** at `h1.read_layer`.
- H3 (T08) erases `u_J = p/‖p‖` and `u_nonJ = q/‖q‖`, so these must be correct, unit-norm float32, per band layer, with a flag where undefined.
- Tests run on **CPU**: pure functions on toy dictionaries/readouts with a planted answer, plus one tiny-model + identity-lens stage run (`tests/conftest.py`).
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T07-h2-pursuit.md` | **Your task**: what to build, tests 1–8, done criteria |
| `08-code/specs/04-jlens-h2.md` "H2a", "H2b", "H2 grading", "Edge cases" | **The contract**, incl. the pursuit pseudocode |
| `08-code/specs/05-h3-interventions.md` lines on u_J / u_nonJ flags | What T08 expects from your output |
| `08-code/specs/00-overview.md` §4–§5, §7 | Artifacts (`h2/split.safetensors`, `h2/report.json`), config keys, shared rules |
| `08-code/tracker.md` §3 | Decisions so far: T04 `flag_tokens` checks the **bare** word and leaves the space-prefixed form to T07; T05 span/skip rules; T06 hook convention handling |
| `08-code/src/vibecheck/h1.py`, `stages/h1.py`, `pilot.py`, `stages/pilot.py`, `lens.py`, `backend.py`, `datasets/manifest.py`, `tests/test_runner.py` | Interfaces you build on |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Interfaces you build on (already built and tested)
| Thing | What you use |
|---|---|
| `h1/directions.safetensors` | `valence/<ℓ>`, `control/<ℓ>` (unit, float32) per band layer; load with `store.load_tensors` |
| `vibecheck.h1` | `band_layers(config)`, `story_span`, `span_mean` (story's own tokens from `skip_tokens` on) — reuse for neutral-text activations (null) and H2b positions |
| `Lens` | `layers`, `vectors(ℓ) -> [V, d]` (rows of W_U·J_ℓ; one layer cached), `readout(h, ℓ) -> logits [.., V]`, `token_vector` |
| `Backend` | `build_prompt` (thinking off), `residuals(..., positions="all")` (block outputs), tokenizer |
| `vibecheck.pilot` | `edit_layers` / the block-input convention (lens layer ℓ reads block ℓ−1 when `lens.hook = "block_input"`) |
| `load_set` | `heldout_generated`, `heldout_ai_only`, `neutral`, `formal_pairs`, `valence_tokens`, `control_tokens` (sha256-checked) |
| Config | `h2.k_max`, `h2.tol`, `h2.n_random_null`, `h2.topk`, `h1.read_layer`, `h1.skip_tokens`, `lens.hook`, `analysis.n_bootstrap`, `run.seed` |

## 4. Decisions already made for you
| Topic | Decision |
|---|---|
| Pursuit | Exactly the spec pseudocode. Atoms = **unit-normalised** rows of `lens.vectors(ℓ)`. Ties in argmax → lowest token ID. Empty support → `p = 0`, flag `u_J_undefined`; `‖q‖ ≈ 0` (pick a tolerance, e.g. 1e-6 relative) → flag `u_nonJ_undefined` |
| Output | `h2/split.safetensors`: `u_J/<ℓ>`, `u_nonJ/<ℓ>` (unit float32; omit the key when undefined, flag it in the report), plus `p/<ℓ>`, `q/<ℓ>`. Report: per layer R²_J (valence, control, null distribution + 95th percentile), selected token IDs, decoded tokens, coefficients, valence-token mass, flags; H2b hit rates, lifts, CIs, multi-token words skipped, mean text length per group; grading at `h1.read_layer` |
| Residual reading | Respect `lens.hook` from config (`block_output` or `block_input`, same as T06). Missing key → clear error naming it |
| Token forms | A valence/control word counts via its single-token forms: bare (`good`) and space-prefixed (` good`). A word with no single-token form is skipped in H2b and listed. Same token-ID set for valence-token mass |
| Null | `n_random_null` directions `unit(a_i − a_j)` from random pairs (i ≠ j) of neutral-text activations (h1 averaging), seeded from `run.seed`, reproducible |
| Lift CI | Bootstrap over texts, resampling each group separately (groups are different texts); seeded; `analysis.n_bootstrap` |
| Cross-check vs `anthropics/jacobian-lens` | **Skip in T07** (no network installs). Record as open for T11, when that repo is first needed |
| Smoke test | Add `hook = "block_output"` under `[lens]` in the dev-config patch, add `"h2": "report.json"` to `REAL_STAGES`, **remove** the `h1/stub.json` shim, add a test-only `h2/stub.json` shim after `h2` because the `h3` stub reads it (T08/T09 remove it) |

Anything else the spec leaves open: decide, keep it simple, log it in `tracker.md` §3.

## 5. Files you may create or edit
| File | Notes |
|---|---|
| `src/vibecheck/stages/h2.py` | Replace the stub with the real stage |
| `src/vibecheck/h2.py` (new) | Pure functions: pursuit, split/R²_J, null builder, top-k hit, lift + CI, grading |
| `tests/test_h2.py` (new) | Your tests |
| `tests/test_runner.py` | Only the smoke-test changes in §4 |
| `src/vibecheck/config.py`, configs | Only if a new key is truly needed (add to `ALLOWED` + both configs). Don't add pilot-set values (`lens.hook`, band, read layer) to the shipped configs |
| `tickets/T07-h2-pursuit.md`, `tracker.md`, `tickets/README.md` | Status, ticks, comments, your rows and log lines |

Don't change `backend.py`, `lens.py`, `store.py`, `h1.py`, `pilot.py`, `datasets/` or other stages. If T07 seems to need it, ask the user first.

## 6. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` |

Ask the user before installing anything new.

## 7. Rules that matter most
- **TDD:** use `mattpocock-skills:tdd`. One failing test → minimal code → green → next. Test through public functions and the stage's artifacts.
- **Grading = spec exactly:** (a) R²_J(valence) > null 95th percentile **and** > R²_J(control); (b) valence-lift CI excludes 0 with lift > 0. Strong = both, partial = one, against = neither. All three are valid results; never raise on "against".
- H2b: lens readout at every **text** position (template tokens excluded, same span rule as h1), best rank over positions, hit = rank ≤ `h2.topk`.
- Memory: lens vectors are `[V, d]`; compute one layer at a time (the 27B has V ≈ 150k, d ≈ 5k).
- Counts and thresholds come only from config, never from checking the mode.
- No secrets in files. Only allowed dependencies (overview §7).

## 8. Done when
- [ ] T07 tests 1–8 pass; the full suite is green; the smoke test runs the real `h2` stage.
- [ ] Cross-check vs `anthropics/jacobian-lens`: recorded as skipped → open item for T11 in `tracker.md` §5.
- [ ] T07 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count.
- [ ] `tracker.md`: T07 row, change-log entry with the verification command and result, decisions and spec deviations logged.
- [ ] `tickets/README.md`: T07 row status + frontier line updated (next: T08).
- [ ] Final reply: short, saying what was built, the test result, decisions, and anything open.
