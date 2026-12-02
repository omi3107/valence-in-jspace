# HANDOFF: implement ticket T10 (analysis: effects, CIs, rules, report)

> **For:** a fresh session. **Your job:** implement **T10 only**, test-first, then stop and report.
> **Workspace:** `project root`. No other code session is running right now.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Does erasing it there change what the model **says** (SAY: a 1–10 rating) and **does** (ACT: which desk it picks)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). **Done:** T01–T09 (every stage is real except `download` and `analysis`). **273 tests pass, 2 deselected.**
- T10 replaces the `analysis` stub. It is the **mechanical, pre-registered** step from numbers to conclusion. It pairs H3 rows by prompt, computes per-chat effects vs. run A and B − C, and bootstraps over chats (97.5% CIs for the 2 primaries, 95% for the rest). Then it applies the fixed rules: "changes", control clean, the §11 case row (run E for case 2), self vs. other, evil (descriptive), the automatic task, robustness, dose-response, the H1–H3 grades and the §13 ladder. Output: `results.json`, a short `results.md` and CSVs.
- No thresholds may be tuned after seeing results; rules come from spec 06 exactly.
- Tests run on **CPU**, numpy only, mostly on **synthetic** `h3/outputs.jsonl` rows with a planted answer. The smoke test then runs the whole pipeline on the tiny model end to end.
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T10-analysis.md` | **Your task**: what to build, tests 1–13, done criteria |
| `08-code/specs/06-analysis.md` | **The contract**: measures, effects/CIs, decision rules, case table, dose-response, grades, ladder, output, edge cases, acceptance criteria 1–17 |
| `08-code/tickets/T09-h3-runner.md` `## Comments` | **Row schema** of `h3/outputs.jsonl` and the `h3/report.json` keys |
| `01-approach/research-approach.md` §11, §13, §15 | Why the rows, the ladder and the caveat block read as they do |
| `08-code/tracker.md` §3 | Decisions so far (esp. T07 grading keys, T08 ceiling/size keys, T09 rows) |
| `08-code/src/vibecheck/stages/h1.py`, `h2.py`, `h3.py`, `store.py`, `tests/test_runner.py` | Report shapes you read; stage pattern |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Inputs (already produced by earlier stages)
| Artifact | What you read |
|---|---|
| `h3/outputs.jsonl` | Rows: `prompt_id`, `task`, `run`, `dose`, `random_dir`, `variant`, `valid`, `parsed`, `avoid`, `p_kind`, desk factors (`chat_id`, `condition`, `bad_colour`, `kind_colour`, `order`, `points_bad`, `points_kind`, `wording`, `target`), sentiment `label`/`correct`/`p_pos` |
| `h3/report.json` | `skipped`, `ceiling` (incl. sizes per dose), `parse_gate.low_parse`, `stopped`, `outputs.counts` |
| `h1/report.json` | `test.passed`, `test.accuracy` (H1 grade) |
| `h2/report.json` | `grading` at `h1.read_layer` (strong / partial / against) |
| Config | `analysis.n_bootstrap`, `run.seed`, `run.mode` |

## 4. Decisions already made for you
| Topic | Decision |
|---|---|
| Module split | Pure functions in a new `src/vibecheck/analysis.py` (pairing, per-chat metrics, effects, bootstrap, rules, grades, ladder, report text); orchestration in `stages/analysis.py` |
| Unit of resampling | A **chat** = (`condition`, `chat_id`). Its three questions stay together. SAY_bad/SAY_kind/ACT metrics are per chat; C is averaged over `random_dir` per chat **before** differencing (per dose) |
| Primaries | Self condition, α = 1: `say_bad` and `avoid`, B@1 vs A and B@1 − C@1. Dose rows never change them (test 12) |
| CIs | Percentile bootstrap, numpy `default_rng(run.seed)`, `analysis.n_bootstrap`; primaries 97.5%, rest 95% (labelled exploratory) |
| Fixed constants | Spec-06 definitions stay **module constants** (not config) and are echoed in `results.json`: H1 weak accuracy 0.65, sentiment band ±0.05, robustness share ≥ 4/5 of wordings present, small-n < 20 chats |
| Dev banner | If `run.mode == "dev"` **or** any input's sidecar meta says `mode: dev` → banner "DEV RUN: not a result" at the top of both reports, §11 row and ladder labelled "pipeline check only" |
| Caveat block | Fixed text constant (GWT, computational functionalism, J-space = workspace; function, not feeling; §13 weighting). Always in `results.md` |
| Text/CSV writing | `Store` has no text writer. You **may add** `Store.save_text(stage, filename, text)` (raw UTF-8 bytes + the same sidecar meta), with one test in `tests/test_store.py`. Use it for `results.md` and the CSVs |
| Skipped / stopped | A skipped run → its effects `null`, rules say "not tested". `h3.stopped == "fluency"` → analysis still writes a report saying H3 was not run |
| Smoke test | `"analysis": "results.json"` in `REAL_STAGES`; **remove** the `h3/stub.json` shim. All shims gone; only `download` stays a stub |

Anything else the spec leaves open: decide, keep it simple, log it in `tracker.md` §3.

## 5. Files you may create or edit
| File | Notes |
|---|---|
| `src/vibecheck/stages/analysis.py` | Replace the stub with the real stage (calls `require_frozen` first) |
| `src/vibecheck/analysis.py` (new) | Pure functions |
| `tests/test_analysis.py` (new) | Your tests (synthetic rows builder in the test file) |
| `src/vibecheck/store.py`, `tests/test_store.py` | **Only** the `save_text` addition above |
| `tests/test_runner.py` | Only the smoke-test changes in §4 |
| `tickets/T10-analysis.md`, `tracker.md`, `tickets/README.md` | Status, ticks, comments, your rows and log lines |

Don't change other modules or stages. If T10 seems to need it, ask the user first.

## 6. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` (full suite ≈ 1 min) |

Ask the user before installing anything new. **numpy only** for the statistics (no scipy/pandas).

## 7. Rules that matter most
- **TDD:** use `mattpocock-skills:tdd`. One failing test → minimal code → green → next. Test the rules with synthetic data where the right answer is known.
- **"Changes"** = CI of Δ_B excludes 0 **and** CI of Δ_BC excludes 0, same sign. **Control clean** = CI of Δ_C includes 0 for both primaries. Case table, dose-response, self vs. other, automatic task, robustness, grades and ladder = spec 06 exactly.
- Invalid parses are dropped **pairwise** per comparison, and n used is reported.
- Shuffling the row order gives identical results.
- "Not on the whiteboard" and every other row are valid results; never raise on them. "Effect without J-share" is flagged, not hidden.
- No secrets in files. Only allowed dependencies (overview §7).

## 8. Done when
- [ ] T10 tests 1–13 (and spec 06 criteria 1–17) pass; the full suite is green; the smoke test runs the **full real pipeline** (all shims removed).
- [ ] T10 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count.
- [ ] `tracker.md`: T10 row, change-log entry with the verification command and result, decisions and spec deviations logged.
- [ ] `tickets/README.md`: T10 row status + frontier line updated (next: T11, the dev run on Colab, `ready-for-human`).
- [ ] Final reply: short, saying what was built, the test result, decisions, and anything open.
