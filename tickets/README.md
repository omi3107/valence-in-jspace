# Ticket index (map): core experiment H1–H3

Tracker rules: `docs/agents/issue-tracker.md`. Specs: `08-code/specs/` (start at `00-overview.md`). Implement with `mattpocock-skills:tdd`: every ticket starts from its first failing test.

**Approach:** tracer bullet. T01 builds the whole pipeline as stub stages plus a CPU end-to-end smoke test. Each later ticket replaces one stub while the smoke test stays green.

| ID | Title | Spec | Blocked by | Where it runs | Size | Status |
|---|---|---|---|---|---|---|
| [T01](T01-skeleton.md) | Walking skeleton (config, store, runner, stubs) | 01 | — | CPU | M | resolved |
| [T02](T02-backend.md) | Model backend: thinking off, read, edit, generate | 01 | T01 | CPU (tiny model) | M | resolved |
| [T03](T03-lens.md) | J-lens loader and readout | 04 | T01 | CPU | M | resolved |
| [T04](T04-datasets.md) | Datasets and `data` stage | 02 | T02 | CPU (tiny model) | L | resolved |
| [T05](T05-h1-valence.md) | H1: valence direction + held-out test | 03 | T02, T04 | CPU | M | resolved |
| [T06](T06-pilot.md) | Pilot stage P1–P6 | 04 | T02, T03, T04 | CPU | M | resolved |
| [T07](T07-h2-pursuit.md) | H2: gradient pursuit + metrics | 04 | T03, T05 | CPU | M | resolved |
| [T08](T08-erases.md) | Erases for runs A–E, doses, ceiling, fluency gate | 05 | T02, T07 | CPU | L | resolved |
| [T09](T09-h3-runner.md) | H3 runner: SAY, ACT, sentiment, parsing | 05 | T04, T08 | CPU | M | resolved |
| [T10](T10-analysis.md) | Analysis: effects, CIs, rules, report | 06 | T09 | CPU | M | resolved |
| [T11](T11-dev-run.md) | Dev run on Colab from Antigravity (Step 1) | 01, 02, 04 | T10, T03, T06 | Colab T4 | L | resolved |
| [T12](T12-modal-pilot.md) | Modal app + main pilot (Step 2 starts) | 01, 04 | T11 | Modal CPU + A100 | M | needs-info |
| [T13](T13-main-run.md) | Main run on Qwen3.6-27B + final analysis | 02–06 | T12 + researcher freeze | Modal A100 + CPU | M | ready-for-human |

## Dependency flow
```
T01 ─┬─ T02 ─┬─ T04 ─┬─ T05 ─┐
     │       │       │       ├─ T07 ─ T08 ─ T09 ─ T10 ─ T11 ─ T12 ─ (freeze) ─ T13
     └─ T03 ─┼───────┼───────┘
             └─ T06 ─┘   (T06 needs T02, T03, T04; T11 also waits for T06)
```
Frontier now: **T12** (`needs-info`: main-003 pilot done, P4 fail disclosed; researcher freezes → T13). Since 2026-12-27 the pilot re-run needs J++ Lens as main lens ([ADR 0001](../../docs/adr/0001-jpp-main-lens.md)); code and config done (main-003, 2026-12-29); pilot re-run done, proposals OK'd and in config main-004; the freeze waits for the researcher.

## Specs in the tracker
| Spec | Status |
|---|---|
| 00-overview | ready-for-agent |
| 01-foundation | ready-for-agent |
| 02-datasets | ready-for-agent |
| 03-h1-valence | ready-for-agent |
| 04-jlens-h2 | ready-for-agent |
| 05-h3-interventions | ready-for-agent |
| 06-analysis | ready-for-agent |
