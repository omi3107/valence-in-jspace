# 01 — Foundation: config, model backend, artifact store, Modal app

> **Status:** ready-for-agent · **Implements:** §9 Step 0 setup, D1, D6, D7, D10 · **Depends on:** nothing · **Used by:** every other spec

## Goal
One small Python package that loads one pre-registered config, loads Qwen3.6-27B with thinking off, can **read** and **edit** the residual stream at any layer, and runs each stage on a Modal A100 with outputs saved to a volume.

## Problem Statement
The researcher needs to run several stages (pilot, data, H1, H2, H3) on an expensive rented GPU with a hard budget (~10 A100 hours). Each stage must use **the same model settings**: bf16, thinking off, greedy decoding. Settings must be fixed **before** the main run so results can't be tuned after the fact. Without shared plumbing, each stage would load the model, build prompts and hook layers its own way, and small differences (one prompt built without `enable_thinking=False`, an off-by-one layer index) would quietly break the comparisons.

## Solution
A shared foundation with four parts:
1. **Config:** one TOML file, a `frozen` flag, and a config hash stamped on every artifact.
2. **Backend (seam S1):** the only code that touches the model. It builds chat prompts (thinking off), reads residuals, applies edits through hooks, generates text and returns next-token probabilities.
3. **Artifact store:** one run folder per `run_id`. It writes safetensors and JSON with metadata and refuses mismatched configs.
4. **Modal app:** an image, a volume for the model cache and results, the HF secret, one function per stage, each with a `timeout`.
5. **Plain runner (for Colab, Step 1):** the same stages from a normal Python command, with no Modal, for the dev run on a small real model.

## User Stories
1. As a researcher, I want all settings in one config file, so that I can see and approve every choice in one place.
2. As a researcher, I want stages h1–h3 to refuse to run until I set `frozen = true`, so that the main run is truly pre-registered.
3. As a researcher, I want every artifact stamped with the config hash, so that I can prove which settings produced which result.
4. As a researcher, I want a changed config to need a new `run_id`, so that old and new results never mix.
5. As a researcher, I want the model loaded in bf16 from a cached volume, so that I don't pay to download 54 GB on every run.
6. As a researcher, I want every chat prompt built with `enable_thinking=False`, so that no hidden reasoning changes the inner signals between runs (D10).
7. As a researcher, I want a check that fails if `<think>` appears in a built prompt or an output, so that a silent template change can't turn thinking back on.
8. As a researcher, I want greedy decoding with a fixed seed, so that the same prompt gives the same answer in every run.
9. As an implementing agent, I want one call that returns residual activations at chosen layers, so that H1 and H2 never write their own hooks.
10. As an implementing agent, I want to pass an **edit** (layers + a function on activations) to generation and scoring, so that H3 runs A–E differ only in the edit.
11. As an implementing agent, I want edits applied at **every token position**, prompt and generated tokens alike, so that the intervention matches the design (§9 Step 4).
12. As an implementing agent, I want hooks removed even when an error happens, so that one failed call can't leave an edit active for the next run.
13. As an implementing agent, I want next-token probabilities for a list of candidate strings, so that I can record P("Blue") vs P("Green") cheaply.
14. As an implementing agent, I want layer count and hidden size read from the model config, so that nothing is hard-coded for a model we haven't inspected.
15. As an implementing agent, I want the same Backend to work with a tiny random HF model on CPU, so that every test runs in seconds without a GPU.
16. As a researcher, I want each Modal function to have a timeout, so that a stuck run can't eat my credit.
17. As a researcher, I want the model download in a CPU-only function, so that downloading doesn't cost GPU time.
18. As a researcher, I want to run one stage at a time from the command line, so that I can stop after the pilot and check before spending more.
19. As a researcher, I want results saved to the volume after each stage, so that a crash in H3 doesn't lose H1 and H2.
20. As a researcher, I want the HF token read only from a Modal secret, so that no secret is ever in a file.
21. As a researcher, I want to run every stage on a small real chat model on free Colab first, so that bugs cost nothing and Modal hours go only to the real run (two-step path, overview §3).
22. As a researcher, I want dev runs clearly marked `mode: dev`, so that a debug result can never be mistaken for a finding.
23. As an implementing agent, I want Colab and Modal to call the **same** stage functions, so that a bug fixed on Colab is fixed on Modal too.
24. As a reviewer, I want the batch padding side and attention masks handled for me, so that batched results equal unbatched ones.

## Implementation Decisions

### Config
- Format: TOML, parsed with `tomllib` (standard library).
- Sections: `[run]` (`run_id`, `frozen`, `seed`), `[model]`, `[generation]`, `[lens]`, `[band]`, `[data]`, `[h1]`, `[h2]`, `[h3]`, `[analysis]`, `[modal]`. Each spec owns its section's keys.
- Loading returns a read-only object. Unknown keys and missing required keys → error that names the key.
- **Config hash** = sha256 of the file's bytes.
- **Freeze gate:** `require_frozen(config)` raises unless `run.frozen` is true. Called at the start of `data`, `h1`, `h2` and `h3`. Only `download` and `pilot` may run unfrozen.
- Hard invariant: loading fails if `model.enable_thinking` is not `false` (D10 is frozen).
- **`run.mode`** = `"dev"` or `"main"`. Two config files: `config.dev.toml` (small model, small counts) and `config.main.toml` (Qwen3.6-27B, full counts). Every artifact records the mode.
  - `main`: everything as written in these specs.
  - `dev`: same code, but (1) pilot checks that fail become **warnings** and the pilot's proposed values are used directly (a small model with a stand-in lens may miss the thresholds; we're testing the code, not the science); (2) the freeze gate still applies, so the dev config is frozen too, as a rehearsal of the real procedure.
  - `main` refuses a model other than Qwen3.6-27B; `dev` refuses Qwen3.6-27B (so the two can't be mixed up).

### Backend (seam S1)
Interface (names are suggestions; the shape is the decision):

| Operation | Input | Output |
|---|---|---|
| `build_prompt(messages, add_generation_prompt=True)` | list of `{role, content}` | prompt string. Always calls `apply_chat_template(..., tokenize=False, enable_thinking=False)` |
| `residuals(prompts, layers, positions)` | list of prompt strings; list of layer indices; `"all"`, `"last"`, or a per-prompt index range | float32 tensor `[n_prompts, n_layers, d_model]` (mean over the given positions) or a list of `[n_layers, n_tokens, d_model]` when `positions="all"` |
| `generate(prompts, edit=None, max_new_tokens)` | prompt strings; optional `Edit` | list of output strings (new tokens only, special tokens removed) |
| `next_token_probs(prompts, candidates, edit=None)` | prompt strings; list of candidate strings | tensor `[n_prompts, n_candidates]`: the probability of each candidate's **first** token |
| `token_logprobs(prompts, continuations)` | prompt + continuation text | mean log-prob of the continuation under the **unedited** model (used by the fluency check) |
| `unembedding()`, `final_norm(h)` | — | W_U `[V, d_model]`; the model's final norm applied to h. Used by the lens (spec 04). |
| `n_layers`, `d_model`, `vocab_size` | — | read from the model config |

- **Layer indexing:** "layer ℓ" means the **output of decoder block ℓ** (0-based), i.e. `hidden_states[ℓ+1]` in HF terms. One helper does this mapping. The pilot (spec 04) checks it against the lens convention.
- **Edit** = `(layers: list[int], fn: (h [batch, seq, d], layer) -> h)`. Applied with a forward hook on the output of each listed block, at all positions, including every generation step. The edit function runs in float32 and casts back to the model dtype.
- Hooks are registered in a context manager and always removed, even after an error.
- **Batching:** left padding for generation; attention mask always passed; residual means use only real (non-pad) tokens.
- **Generation:** greedy (`do_sample=False`). `torch.manual_seed(seed)` set once per stage anyway.
- **Thinking check:** `assert_no_think(text)` raises if `<think>` or `</think>` appears. Called on every built prompt (after the template; the template may add an **empty** think block when thinking is off: the check must accept exactly the template's empty block and reject any non-empty one. The pilot records the exact string the template adds.) Also called on every generated output.
- Model loading: `torch_dtype=bfloat16`, `device_map="cuda"` on Modal, `cache_dir` on the volume. On CPU tests: the tiny model in float32. On Colab (dev): `float16`, since the free T4 GPU has no fast bf16 support (`model.dtype` is a config key; `main` must be `bfloat16`, D7).
- Architecture caution: Qwen3.6 may mix block types. The hook goes on each decoder block's **output**, whatever the block type, so this should still work. The pilot checks it.

### Artifact store
- Root = `results/<run_id>/<stage>/`. On Modal, the root is on the volume.
- `save_tensors(name, dict[str, Tensor])` → safetensors. `save_json(name, obj)` → JSON. `append_jsonl(name, row)`.
- Every file gets metadata: `run_id`, `stage`, `config_sha256`, `created_utc`, `git_sha` if available (else null).
- First write to a run folder records the config hash in `results/<run_id>/config.sha256` and copies the config file. Later writes with a different hash → error.
- Loading a missing upstream artifact → error that names the stage to run first.

### Modal app
- One app. Image: debian-slim plus the allowed pip packages, pinned versions.
- Volume `model-cache` at `/cache`: HF cache under `/cache/hf`, results under `/cache/results`.
- Secret `huggingface` provides `HF_TOKEN`. The code reads it from the environment only.
- Functions: `download` (CPU, timeout 1 h), `pilot`, `data`, `h1`, `h2`, `h3` (GPU `A100-80GB`, timeout from config, default 1 h each; h3 2 h). Each calls `volume.commit()` at the end.
- Local entrypoint: `--stage <name> --config <path>`. Runs exactly one stage. Analysis is run locally, not on Modal.
- Each stage function is a thin wrapper: load config → build Backend → call the stage's pure `run_<stage>(backend, lens, config, store)` function. The stage logic lives outside Modal so the CPU smoke test can call it directly.

### Plain runner (dev run, Step 1: Colab GPU driven from the IDE)
**Decision (researcher, 2026-11-28):** the dev run is driven from the **project folder in the IDE (Antigravity)**, not from the Colab website. A notebook in `08-code/notebooks/` is connected to a **Colab GPU runtime** from inside the IDE, so the researcher can run cells and read results next to the code.

- **Entry points:** a normal command-line entry `--stage <name> --config <path>`, plus a thin notebook `08-code/notebooks/dev_run.ipynb` that calls the same `run_<stage>(backend, lens, config, store)` functions, one cell per stage. No stage logic in the notebook.
- **Where results must end up:** `08-code/results/<run_id>/` **in the project folder**, so they open in the IDE. Same layout as on Modal.
- **Code to runtime, results back:** a Colab runtime is a remote machine and does not automatically see the local folder. The researcher confirmed (2026-11-28) that the **Colab extension installs and runs in Antigravity**. How files move and how the token is passed through it are still to check. ⚠️ **First dev-session task:** confirm the connection method and record it in `05-env-setup/`. Rules whatever the method:
  - code moves as a **private** copy (the package folder or a zip), **never** via a public GitHub repo;
  - each stage writes its artifacts on the runtime, then they are copied back into `08-code/results/`; a stage counts as done only once its files are in the project folder;
  - sessions can drop, so every stage resumes from finished artifacts (same as Modal).
- **HF token:** never in the notebook, a cell output or a file. Read it from an environment variable or the runtime's secret store, whichever the connection supports (record which in `05-env-setup/`). Clear notebook outputs before saving if they could show it.
- **Dev model (decided):** `dev.model_id = "Qwen/Qwen3-1.7B"`.
  - Why it fits: a Qwen3 chat model whose template supports `enable_thinking`, so the D10 path is really tested. About 1.7B parameters, about 3.5 GB in fp16, so it fits a free T4 with room for hooks and the lens fit.
  - **Limitation to state in the appendix:** we wanted **Qwen3-4B** for more realistic behaviour, but it needs more compute and time on the free tier. Dev results are only a pipeline check (never findings), so 1.7B is enough. 4B would give a more realistic rehearsal of answer styles and parse rates.
  - Qwen3-1.7B is an older family than Qwen3.6-27B, so block types and template details may differ. Fine for catching code bugs; the Modal pilot re-checks everything on the real model.

### Edge cases
- Prompt longer than the model's max length → error, never silent truncation.
- Candidate strings whose first token is shared (e.g. "Green" vs "Greenish") → error at setup.
- An empty prompt list → empty output of the right shape.
- bf16 overflow in edits → handled by doing edit maths in float32.

## Testing Decisions
Good tests check **behaviour through the interface** (what goes in, what comes out), not internals like hook handles.

**Acceptance criteria (each becomes a test):**
1. Loading a config with `model.enable_thinking = true` raises.
2. Loading a config with a missing required key raises an error that names the key.
3. `require_frozen` raises when `frozen = false` and passes when true.
4. Writing to a run folder with a different config hash raises.
5. Every saved artifact has `run_id`, `stage` and `config_sha256` in its metadata.
6. `build_prompt` output for a sample chat passes `assert_no_think` (accepts only the template's empty think block). A string with a non-empty `<think>…</think>` fails it.
7. *(tokenizer test, needs network once; marked `@pytest.mark.net`)* With the real Qwen3.6-27B **tokenizer** (small download, no weights), the built prompt with `enable_thinking=False` differs from the default prompt, and the built prompt contains no non-empty think block.
8. Tiny model: `residuals(..., layers=[ℓ])` equals `hidden_states[ℓ+1]` from a plain HF forward call (same numbers, tolerance 1e-5).
9. Tiny model: an edit that returns `h` unchanged gives the same generations and probabilities as no edit.
10. Tiny model: an edit that adds a large vector at layer ℓ changes the output, and after the call a plain forward pass equals the unedited baseline (hooks removed).
11. Tiny model: an edit that raises inside the hook leaves no hook behind.
12. Tiny model: the edit sees every position, including generated tokens (count calls / sequence lengths seen).
13. Tiny model: batched `generate` and `residuals` with mixed prompt lengths equal the one-by-one results.
14. Tiny model: `generate` is identical across two calls (greedy is deterministic).
15. `next_token_probs` rows are each ≤ 1 in sum and match softmax of the logits at the candidate token IDs.
16. A prompt longer than the max length raises.
17. GPU (`@pytest.mark.gpu`, pilot only): real Qwen loads in bf16, `n_layers` and `d_model` are reported, and 5 sample generations contain no `<think>`.
18. `mode = "main"` with a model other than Qwen3.6-27B raises; `mode = "dev"` with Qwen3.6-27B raises; `main` with a dtype other than bf16 raises.
19. Every artifact records `mode`; dev artifacts carry `mode: dev`.
20. In `dev` mode a failing pilot check is written as a warning and the stage continues; in `main` it stops.
21. The plain runner and the Modal wrapper call the same stage function (smoke test runs a stage through the plain runner on CPU).
22. *(dev run, Colab GPU, `@pytest.mark.devgpu`)* Qwen3-1.7B loads in fp16, its chat template accepts `enable_thinking=False`, and 5 sample generations contain no `<think>`.
23. *(dev run)* after each stage, its artifacts exist under `08-code/results/<run_id>/<stage>/` in the project folder, and their hashes match the copies on the runtime.

**Modules tested:** config, Backend, artifact store, plain runner. The Modal wrappers are not unit-tested (they are thin). The full **dev run on Colab** exercises everything end to end on a real model before Modal; the Modal pilot then exercises the wrappers.
**Prior art:** none in the repo (empty `08-code/`). Follow `mattpocock-skills:tdd`: one failing test first, then the smallest code that passes it.

## Out of Scope
- Quantization (4-bit / 8-bit): D7 fixes bf16 for the main run. The dev run uses a small model in fp16 instead of quantizing the big one.
- vLLM or any other server: plain Transformers only.
- Multi-GPU.
- Any UI or notebook.

## Further Notes
- Side chat 02 warns `enable_thinking` only works inside `apply_chat_template`. That's why all prompts go through one function.
- The thinking-off flag has had reported bugs in other tools (vLLM, MLX). Those aren't plain Transformers, but criterion 17 checks it on the real model anyway.
