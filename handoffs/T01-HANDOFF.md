# HANDOFF: ticket T01 (walking skeleton). ✅ Done, kept for the record

> **Status:** resolved on 2026-11-28 in the specs session (not a separate session). This file was added afterwards, so every ticket has a handoff in the same shape.
> **Workspace:** `project root`.

## 1. Context in 5 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout).
- T01 builds the **walking skeleton**: config with freeze gate and dev/main modes, artifact store, plain runner, and all 7 stages as **stubs**, plus a CPU end-to-end smoke test. Every later ticket replaces one stub while the smoke test stays green.
- No model and no torch needed: pytest only.
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first
| File | Why |
|---|---|
| `08-code/tickets/T01-skeleton.md` | Task, tests 1–8, done criteria |
| `08-code/specs/01-foundation.md` → "Config", "Artifact store", "Plain runner" | Rules |
| `08-code/specs/00-overview.md` §3–§5 | Seams, artifacts, config keys |

## 3. Environment used
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` (created for T01, user OK) |
| Installed for T01 | pytest 9.2.0 only (torch/transformers were added later, before T02/T03) |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` |

## 4. Files created
| File | What |
|---|---|
| `pyproject.toml` | Package + pytest config (`gpu`/`devgpu`/`net` markers skipped by default) |
| `src/vibecheck/config.py` | TOML load, required + known keys, thinking-off rule, dev/main rules, read-only, sha256, `require_frozen` |
| `src/vibecheck/store.py` | Run folder, config lock, sidecar `.meta.json`, JSON/JSONL (tensor saving added later by T02) |
| `src/vibecheck/runner.py` | `STAGES`, freeze gate, `run_stage`, CLI |
| `src/vibecheck/stages/*.py` | One stub per stage (`_stub.py` factory) |
| `configs/config.dev.toml`, `configs/config.main.toml` | Example configs (PROPOSED values marked) |
| `tests/test_config.py`, `test_store.py`, `test_runner.py` | 31 tests |
| `.gitignore` | `.venv`, caches, `results/`, secrets |

## 5. Outcome
- **31 tests passed** in about 0.2 s; secret scan clean.
- Decisions and the one spec deviation (tensor saving moved to T02) are logged in `08-code/tracker.md` §3–§4.
- Ticket `T01-skeleton.md` is marked `resolved` with a comment.
