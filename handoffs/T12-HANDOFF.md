# HANDOFF: T12, the Modal app and the main pilot on Qwen3.6-27B (Step 2 starts)

> **For:** a fresh session. **Your job:** build the Modal app test-first, then run `download` and `pilot` on Modal **with the researcher**, copy the pilot report back, and hand the proposals to the researcher. Then stop and report. **Do not run `data`/`h1`/`h2`/`h3`** (that is T13, after the freeze).
> **Workspace:** `project root`. Code = **local git repo in `08-code/`** (branch `main`, no remote).
> **Status `ready-for-human`:** the researcher owns the Modal account, the secret and the credit. You write the app and the commands; **ask before each Modal call that spends credit or downloads** (state what it runs, GPU or CPU, and the expected time).

## 1. Context in 6 lines
- Independent research: is a model's valence (good/bad signal) on its global workspace (J-space, Anthropic's Jacobian lens)? Does erasing it there change what the model **says** (SAY) and **does** (ACT)? Core = H1–H3.
- Two-step path: Step 1 (T11, Colab dev run on Qwen3-1.7B) is **done**: every stage ran, bugs fixed. Step 2 = Modal A100-80GB on **Qwen/Qwen3.6-27B, bf16**: T12 (app + pilot) → researcher freeze → T13 (main run).
- Stages: `download` → `pilot` → `data` → `h1` → `h2` → `h3` → `analysis` (local). `fit_lens` is dev only (main uses the pinned lens file).
- Suite: **378 passed, 3 deselected** on CPU (`gpu`/`devgpu`/`net` marks skipped by default).
- Budget: ~$30 ≈ **10 A100-80GB hours**. Plan: pilot ~1 h, whole main run ~5.5 h. Every function has a timeout.
- The user wants short, simple language (first-year CS level), tables, concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T12-modal-pilot.md` | **Your task**: build, tests 1–4, done criteria |
| `08-code/specs/01-foundation.md` "Modal app", "Edge cases" | Image, volume, secret, functions, timeouts, entrypoint |
| `08-code/specs/04-jlens-h2.md` "Pilot" | P1–P6 and the proposals |
| `08-code/specs/00-overview.md` §5–§7 | Freeze rules, run order + budget + stop rules, allowed packages |
| `08-code/tracker.md` §3–§6 | Decisions; **P4 new rule (2026-12-03)**; P6 first-layer swap; §5 open items |
| `05-env-setup/T11-colab-connection-and-jlens.md` | What T11 learned (token, timings, copy-back with `sync unpack`) |
| `08-code/src/vibecheck/runner.py`, `setup.py`, `sync.py`, `stages/download.py`, `stages/pilot.py`, `pilot.py` | What the Modal wrappers call |
| `08-code/configs/config.main.toml` | Main config (unfrozen) |
| `docs/agents/issue-tracker.md` | How ticket status is recorded |

## 3. Already in place (reuse, don't rebuild)
| Thing | Notes |
|---|---|
| `vibecheck.setup` | Builds Backend + Lens from config (`lens.kind = "file"` → pinned file) |
| `runner.run_stage` / `STAGES` | Same stage functions Colab used; Modal wrappers must call these (spec 01) |
| `stages/download.py` | Real since T11 (prefetch model + lens, records ids/revisions/sizes). Must run on a **CPU** Modal function |
| `vibecheck.sync` | Results manifest + `python -m vibecheck.sync unpack <zip> --root results` (hash check). Use it (or an equivalent hash check) for the copy-back from the volume |
| Pinned lens | `neuronpedia/jacobian-lens`, `qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt`, revision `d2527c3c…` (in main config only). Structure check report from T11 is in the dev results |
| `[modal]` config | `gpu = "A100-80GB"`, `timeout_s = 3600`, `h3_timeout_s = 7200`; `run_id = "main-001"`, `mode = "main"`, `frozen = false` |

## 4. What you build / decide
| Item | Notes |
|---|---|
| Modal app module | e.g. `src/vibecheck/modal_app.py`: one app; image = debian-slim + allowed packages pinned to `requirements-lock.txt` versions (GPU torch build); local package added to the image; volume `model-cache` at `/cache` (HF cache `/cache/hf`, results `/cache/results`); secret `huggingface`. `download` CPU (1 h); `pilot`, `data`, `h1`, `h2`, `h3` on GPU with timeouts from config; each ends with `volume.commit()` |
| Local entrypoint | `--stage <name> --config <path>`, exactly **one** stage per call; `analysis` refused (local only) |
| Tests (CPU, test-first) | Ticket tests 3–4: one stage per call; every function declares a timeout; download has no GPU. Write them so they **don't need `modal` installed** (e.g. keep the function specs in a plain table/dict the app reads, test that) or skip cleanly if absent. Ticket tests 1–2 = `@pytest.mark.gpu`, run on Modal |
| `modal` package | **Not installed locally** (listed as an optional extra in `pyproject.toml`). Ask the researcher before installing; they also run `modal setup` / token login themselves |
| Results copy-back | Volume `/cache/results/main-001/` → `08-code/results/main-001/` (same layout), hashes checked. A stage counts as done only then |
| Usage log | Record GPU time per call (from logs/Modal dashboard, researcher reads it) in tracker or `05-env-setup/`: budget check vs ~10 h |

Anything the spec leaves open: decide, keep it simple, log it in `tracker.md` §3.

## 5. Order of work
1. Read §2. Install `modal` locally only with the researcher's OK; they create the `huggingface` secret and log in. Write a short `05-env-setup/T12-modal.md` (account, secret name, how to run, no token values).
2. Build the app + CPU tests (TDD, `mattpocock-skills:tdd`). Full suite green. Commit.
3. **Ask**, then run `download` (CPU). Check sizes/revisions in its report.
4. **Ask**, then run the gpu tests (ticket 1–2) if cheap, and `pilot` (A100). Copy `pilot/report.json` back, hash-checked.
5. If **any** pilot check fails (incl. P4 under the new rule): **stop**, report numbers, no further Modal stages.
6. If it passes: show the researcher a table of proposals (`band.*`, `band.ablate_layers`, `lens.layers`, `lens.hook`, `h1.read_layer`) and the ⚠️ numbers. **They** approve; only then write them into `config.main.toml`. Setting `frozen = true` is **their** call (you may edit the line only when they explicitly say so).
7. Close out: usage logged, ticket/tracker/README updated, commit.

## 6. Rules that matter most
- **Token:** only via Modal secret `huggingface` → `HF_TOKEN` env var. Never in code, files, logs or output.
- **Never** push, add a remote, or upload code anywhere public. Code reaches Modal only through the image build from local files.
- **Ask before spending credit** (each Modal run) or downloading anything large. Stop on any failed check; never retry blindly in a loop.
- **P4 rule (pre-registered 2026-12-03):** better hook's top-1 beats the other by ≥ `pilot.min_hook_margin` (0.10; skipped if one convention has no value); its top-1 ≥ plain logit-lens top-1 at that layer; its top-5 ≥ `pilot.min_hook_agreement` (0.80). Top-1 < 0.8 = warning only. **In main mode a fail stops the pilot.** Don't change thresholds or rules to make the pilot pass.
- Same stage functions as Colab/CPU: no stage logic in Modal wrappers.
- Model stays `bfloat16`, thinking off (`enable_thinking = false`).
- TDD for every bug: failing CPU test first, then fix; log in `tracker.md`.
- `08-code/results/` stays git-ignored.

## 7. Environment
| Item | Value |
|---|---|
| Local | Python 3.15.0, venv `08-code/.venv` (torch 2.15.0+cpu, transformers 5.24.1, …; exact list `requirements-lock.txt`). No `modal` yet |
| Tests | from `08-code/`: `.venv/Scripts/python -m pytest -q` (~2+ min; run in background) |
| Git | Commit after each green step, clear messages (`feat(T12): …`, `fix(T12): …`, `docs(T12): …`), ending with the attribution line the system gives you. `core.autocrlf false` is set; keep it |
| Note | Before any **new Colab dev run** (not this ticket): rebuild `dist/vibecheck-code.zip` and use a new run_id (tracker §5). Not needed for Modal |

## 8. Done when
- [ ] Modal app built; CPU tests (ticket 3–4) pass; full suite green; committed.
- [ ] `download` ran on CPU; `pilot` ran on A100; `pilot/report.json` copied to `08-code/results/main-001/` with matching hashes.
- [ ] Proposals + ⚠️ numbers shown to the researcher; config written only after their approval; freeze is theirs.
- [ ] Modal GPU time per call recorded; budget left vs ~10 h stated.
- [ ] Any failed pilot check → stopped and reported, nothing further run.
- [ ] T12 ticket `## Comments` line + status; `tickets/README.md` frontier (next: freeze → T13); tracker change log; `05-env-setup/T12-modal.md`.
- [ ] Final reply: short. What ran, pilot pass/fail per check, proposals, GPU hours used/left, anything open for T13.
