# T11: Dev run on Colab from Antigravity (Step 1)

**Spec:** [01-foundation](../specs/01-foundation.md) (Plain runner, dev run), [04-jlens-h2](../specs/04-jlens-h2.md) (Lens in the dev run), [02-datasets](../specs/02-datasets.md) (dev sizes), overview §3 two-step path
**Blocked by:** T10 (all stages exist), T03, T06 (pilot stage)
**Status:** resolved
**Type:** task · **Size:** L · **Runs on:** Colab free GPU (T4), connected from Antigravity

## What to build
A full rehearsal on a small real model before any Modal hour: a thin notebook in the project's notebooks folder, connected to a Colab GPU runtime through the Colab extension in Antigravity. It installs the package from a private copy, fits the dev lens (`fit_lens`), runs pilot → data → h1 → h2 → h3 → analysis on **Qwen/Qwen3-1.7B** in fp16 with the dev config, and copies every artifact back into the project's results folder.

## Steps (in order)
1. **Connection check:** confirm how code gets onto the runtime, how results come back to the project folder, and how the HF token is supplied (env var or the runtime's secret store, never in a cell or file). Record in `05-env-setup/`.
2. **jacobian-lens check (now, when first needed):** read the `anthropics/jacobian-lens` README; record install method, fitting API, output format and the pinned commit; check its requirements.
3. **`fit_lens`:** fit the Qwen3-1.7B lens on WikiText (⚠️ 100 × 128 tokens); load it through the same loader.
4. **Structure check of the pinned 27B lens file** (not done in T03): download the file only (no model; ask the researcher first, stating size) and run the loader's structure check. Read `lens.repo_id`, `lens.filename` and `lens.revision` from **`config.main.toml`**. Don't copy them into the dev config (researcher, 2026-11-28: one source of truth). Save the report in the dev run folder.
5. **Full dev run** of every stage; fix bugs with failing tests first (TDD), then re-run.

## Tests to write first
1. *(`@pytest.mark.devgpu`)* Qwen3-1.7B loads in fp16, accepts `enable_thinking=False`, and 5 generations have no `<think>`.
2. `fit_lens` records repo commit, corpus, prompt count and layers, and refuses `main` mode.
3. After each stage, artifacts exist in the project results folder and hashes match the runtime copies.
4. Failed pilot thresholds show as warnings, not crashes.

## Done when
- [x] Every stage completes on Qwen3-1.7B; reports carry `mode: dev` and the "DEV RUN" banner.
- [x] Parse rates and run times recorded (to sanity-check the Modal budget).
- [x] `05-env-setup/` has the connection, token and jacobian-lens notes.
- [x] Appendix note drafted: Qwen3-4B was preferred for realism but needs more compute and time.
- [x] No token in any notebook, output or file; nothing pushed anywhere public.

## Comments
- 2026-12-03: Done. `dev-001`: fit_lens (100 prompts, 7628 s), 27B lens structure check (63 layers, d 5120), pilot (P4 failed 0.475, accepted; P6 fixed to swap at the first edit layer only, then 0.75 vs control 0). Frozen `dev-002`: data → analysis all ran, parse rate 1.0 everywhere, every hash matched. Bugs fixed test-first: sync `.jsonl` growth, P6 double swap. Details: `tracker.md` (2026-12-03), `05-env-setup/T11-colab-connection-and-jlens.md`, appendix draft `07-deliverables/appendix-spec/dev-run-model-note.md`. Next: T12.
