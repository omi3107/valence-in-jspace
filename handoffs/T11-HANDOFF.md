# HANDOFF: T11, the dev run on Colab driven from Antigravity (Step 1)

> **For:** a fresh session. **Your job:** get every stage running end to end on **Qwen/Qwen3-1.7B** (fp16, Colab T4) **with the researcher**, fixing bugs test-first. Then stop and report.
> **Workspace:** `project root`. The code is a **local git repo in `08-code/`** (no remote). No other code session is running.
> **Status `ready-for-human`:** the researcher runs the Colab runtime from the IDE. You prepare code, notebook and instructions, check results, and fix bugs. You **cannot** run the GPU yourself.

## 1. Context in 6 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space, from Anthropic's Jacobian lens)? Does erasing it there change what the model **says** (SAY) and **does** (ACT)? Core = H1–H3.
- Two-step path: **Step 1 = this dev run** (small real model, free Colab, results are a pipeline check, never findings); Step 2 = Modal A100 on Qwen3.6-27B (T12/T13).
- **Done:** T01–T10 + code-review fixes. Stages: `download` (still a stub) → `pilot` → `data` → `h1` → `h2` → `h3` → `analysis`. **326 tests pass on CPU** (tiny random model + identity lens). Nothing has run on a real model yet.
- T11 adds what a real run needs: building the Backend and Lens from config, a dev-only `fit_lens` stage (fit a real J-lens for Qwen3-1.7B with `anthropics/jacobian-lens`), the thin notebook, results copy-back, and the free structure check of the pinned 27B lens file.
- The real model will surface bugs the tiny model can't (tokenizer spans, single-token targets, chat-template details, answer formats, memory). Expect several fix → re-run loops.
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T11-dev-run.md` | **Your task**: steps 1–5, tests, done criteria |
| `08-code/specs/01-foundation.md` "Plain runner", "Edge cases" | Notebook, results location, token rules, dev model |
| `08-code/specs/04-jlens-h2.md` "Lens in the dev run", "Pilot" | `fit_lens`, identity fallback, 27B structure check, P1–P6 |
| `08-code/specs/00-overview.md` §3, §5–§7 | Two-step path, config/freeze rules, run order, shared rules |
| `08-code/tracker.md` §3–§6 | Decisions so far; **§5 open items for T11** (jacobian-lens cross-check, `lens.path` for P3, pilot texts on a real tokenizer) |
| `08-code/reviews/2026-11-29-T01-T10.md` | What the review changed |
| `08-code/configs/config.dev.toml`, `config.main.toml` | Dev values; the 27B lens `repo_id`/`filename`/`revision` live **only** in main |
| `08-code/src/vibecheck/runner.py`, `backend.py` (`from_pretrained`), `lens.py` (`from_file`, `identity`, `inspect_lens_file`), `stages/` | What you extend |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. What is missing today (you build it)
| Gap | Notes |
|---|---|
| Backend + Lens from config | `runner.main` calls `run_stage` with no backend/lens. Add a small factory (e.g. `vibecheck/setup.py`): Backend via `Backend.from_pretrained(model.id, model.dtype, …)`; Lens by `lens.kind`: `fitted` → the `fit_lens` output, `file` → the pinned file, `identity` → fallback. Set the lens file path so pilot P3 can record its structure (tracker §5 item) |
| `fit_lens` stage (dev only) | Spec 04: pinned `lens.fit_repo_commit`, WikiText ⚠️ 100 × 128 tokens, ~25 evenly spaced layers or the repo default; output under `results/<run_id>/fit_lens/`; loads through the **same** loader; refuses `main`; records commit, corpus, prompt count, layers. Add to `STAGES` before `pilot` and to `UNFROZEN_OK` |
| `download` stage | Still a stub that the pilot reads. Replace it now (prefetch model, record ids/revisions/sizes) or keep it and say why; your call, log it |
| Notebook | `08-code/notebooks/dev_run.ipynb`: thin, one cell per stage calling the same `run_stage`; no stage logic; no token; clear outputs before saving |
| Copy-back | Every stage's files must land in `08-code/results/<run_id>/` in the project folder (same layout as Modal); a stage counts as done only then; hashes match the runtime copy (ticket test 3) |
| Freeze rehearsal | After the dev pilot, show the researcher the proposals (`band.*`, `lens.layers`, `lens.hook`, `h1.read_layer`); **they approve**, then write them into `config.dev.toml` and set `frozen = true` (dev rehearses the real procedure). Never freeze on your own |

## 4. Order of work
1. **Connection check (with the researcher):** how code reaches the runtime (private copy only: package folder or zip, never a public repo), how results come back, how a token would be passed (Qwen3-1.7B is public, so likely no token is needed; if one is, env var or the runtime's secret store, never in a cell/file/output). Record it in `05-env-setup/` (create a short note).
2. **jacobian-lens check:** read the `anthropics/jacobian-lens` README (web), record install method, fitting API, output format, requirements and the commit to pin in `05-env-setup/`. Anything beyond the allowed set (overview §7) → list it and ask the researcher.
3. **Build offline, test-first on CPU** (`mattpocock-skills:tdd`): factory, `fit_lens` (with a fake/mocked fitter for CPU tests), download decision, notebook, copy-back + hash check. Add the `@pytest.mark.devgpu` test from the ticket. Full suite green.
4. **27B lens structure check:** ask the researcher first, stating the file size; download only the file (no model), run `inspect_lens_file`, save the report in the dev run folder.
5. **Dev run with the researcher:** `fit_lens` → pilot → (approve + freeze) → data → h1 → h2 → h3 → analysis. After each stage read the artifacts in `08-code/results/`; any bug → failing CPU test first, fix, re-run that stage.
6. **Close out:** parse rates and run times per stage (for the Modal budget), the Qwen3-4B limitation note for the appendix, tracker §5 items answered.

## 5. Files you may create or edit
| Area | Notes |
|---|---|
| `08-code/src/vibecheck/` | New factory module, `stages/fit_lens.py`, `stages/download.py`, `runner.py` (stage list, CLI building backend/lens). Fix real-model bugs anywhere, **test-first**, and log each in `tracker.md` |
| `08-code/tests/` | New tests; extend existing ones for bugs you fix |
| `08-code/notebooks/dev_run.ipynb` | New |
| `08-code/configs/config.dev.toml` | `lens.fit_repo_commit`, fit settings; pilot proposals **only after the researcher approves**; never copy the 27B lens keys from main |
| `08-code/pyproject.toml` | Only with the researcher's OK (e.g. `datasets` for WikiText or the jacobian-lens repo as a dev extra) |
| `05-env-setup/` | Connection, token, jacobian-lens notes |
| `08-code/tickets/T11-dev-run.md`, `tracker.md`, `tickets/README.md`, `specs/*` (only to record decided facts) | Status, ticks, comments, log lines |

`08-code/results/` is git-ignored (large); keep it that way.

## 6. Environment
| Item | Value |
|---|---|
| Local | Python 3.15.0, venv `08-code/.venv` (torch 2.15.0+cpu, transformers 5.24.1, numpy 2.5.5, safetensors, accelerate, huggingface_hub, pytest 9.2.0). Exact list: `08-code/requirements-lock.txt` |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` (~2 min; gpu/devgpu/net skipped by default) |
| Runtime | Colab free T4 (fp16, ~15 GB GPU), driven by the researcher from Antigravity via the Colab extension. Its Python/torch versions may differ: `pyproject.toml` lower bounds are the tested versions; check they install there or adjust with the researcher's OK |
| Git | Local repo in `08-code/`, branch `main`. **Commit after each green step** with a clear message (e.g. `feat(T11): build Backend and Lens from config`, `fix(T11): …`), ending with the attribution line the system gives you. Never add a remote, never push |

Ask the researcher before installing anything new locally or downloading anything large.

## 7. Rules that matter most
- **Never** put a token in code, notebook, output or file. **Never** push or upload code to a public place.
- Dev results are a **pipeline check only**: reports must carry `mode: dev` and the "DEV RUN" banner; never describe them as findings.
- Failed pilot thresholds in dev → warnings, not crashes (ticket test 4).
- Same stage functions as Modal will use: no stage logic in the notebook.
- Freezing is the researcher's decision.
- Don't change pre-registered rules or thresholds to make the dev run "pass".
- TDD for every bug: failing CPU test first, then fix.

## 8. Done when
- [ ] Every stage completes on Qwen3-1.7B; reports carry `mode: dev` and the banner; files are in `08-code/results/<run_id>/` with matching hashes.
- [ ] Parse rates and per-stage run times recorded (tracker or `05-env-setup/`).
- [ ] `05-env-setup/` has the connection, token and jacobian-lens notes; 27B lens structure report saved.
- [ ] Tracker §5 T11 items answered (pursuit cross-check vs jacobian-lens, `lens.path`, pilot texts on the real tokenizer).
- [ ] Appendix note drafted: Qwen3-4B preferred for realism but needs more compute and time.
- [ ] T11 ticket resolved with a `## Comments` line; `tickets/README.md` updated (next: T12); tracker change log entries; local commits made.
- [ ] Final reply: short. What ran, what broke and how it was fixed, run times/parse rates, anything open for T12.
