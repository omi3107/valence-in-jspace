# T01: Walking skeleton (config, store, runner, stub pipeline)

**Spec:** [01-foundation](../specs/01-foundation.md) (Config, Artifact store, Plain runner), overview §3–§5
**Blocked by:** None (can start immediately)
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU

## What to build
A Python package with pytest that can load a config, refuse to run unfrozen stages, write artifacts with metadata, and run the **whole pipeline** (download, pilot, data, h1, h2, h3, analysis) as **stub stages** from the plain runner. Each stub writes a placeholder artifact. Later tickets replace one stub each while the end-to-end smoke test stays green.

## Tests to write first (red → green → refactor)
1. A config with `model.enable_thinking = true` fails to load.
2. A missing required key raises an error that names the key.
3. `require_frozen` raises when `frozen = false`; `data`, `h1`, `h2`, `h3` call it; `download` and `pilot` don't.
4. `mode = "main"` with a non-Qwen3.6-27B model, or a dtype other than bf16, raises; `mode = "dev"` with Qwen3.6-27B raises.
5. Writing into a run folder whose recorded config hash differs raises.
6. Every artifact carries `run_id`, `stage`, `mode`, `config_sha256`.
7. Reading a missing upstream artifact raises an error naming the stage to run first.
8. **Smoke test:** the plain runner runs every stub stage in order on CPU, and each stage's placeholder artifact exists.

## Done when
- [x] All tests above pass with `pytest` on CPU in seconds.
- [x] `config.dev.toml` and `config.main.toml` examples exist with every key from overview §5 (⚠️ values as proposed).
- [x] Only allowed dependencies are used (overview §7).
- [x] No secrets anywhere.

## Comments
- 2026-11-28: Done. 31 tests pass on CPU (`pytest -q` from `08-code/` with the project venv). Tensor saving (safetensors) moved to T02, because it needs torch. Details in `08-code/tracker.md`.
