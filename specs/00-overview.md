# 00 — Overview: core experiment H1–H3

> **Status:** ready-for-agent · **Written:** 2026-11-27 · **Source of truth:** `01-approach/research-approach.md` (v3, frozen). If a spec and the approach file disagree, the approach file wins. Raise the conflict, don't guess.
> **Lens (2026-12-27, [ADR 0001](../../docs/adr/0001-jpp-main-lens.md)):** J++ Lens is the main lens, plain J-lens the comparison (replaces D8). "J-lens" / "J-space" in our own tests now mean J++ unless a line says plain. In code and `config.main.toml` (main-003) since 2026-12-29; J++ file loaded on the 27B in the main-003 pilot.
> **Scope:** H1–H3 only (D4). H4–H6 and the extras are **not** built.

## 1. The question in one flow
```
Pilot (Step 0): does the J-lens work on Qwen? Find the workspace band. Freeze the config.
     ↓
Data: make and freeze all prompt sets (stories, held-out, controls, desk chats)
     ↓
H1: find the valence direction v (emotions-paper method) → does it work on new situations?
     ↓
H2: split v into a J-part + a non-J part (gradient pursuit) → is valence on the whiteboard?
     ↓
H3: erase valence from the J-space only (runs A–E) → do SAY and ACT change?
     ↓
Analysis (CPU, local): effect sizes + bootstrap CIs → map to §11 result rows and the §13 ladder
```

## 2. Specs (6 + this overview)
| Spec | Covers | Implements | Old T-numbers (HANDOFF §4) |
|---|---|---|---|
| [01-foundation](01-foundation.md) | Config + pre-registration, model backend (loader, chat template, hooks, generation), artifact store, Modal app | §9 Step 0 setup, D1, D6, D7, D10 | T01, T02, T10 |
| [02-datasets](02-datasets.md) | Every prompt set: emotion stories, held-out situations, neutral texts, control concept, desk chats (counterbalanced, self/other, evil persona), sentiment task, swap-check prompts | §9, §10 | T03 |
| [03-h1-valence](03-h1-valence.md) | Emotion vectors → valence = PC1, control-concept direction, held-out probe | D3, H1 | T04 |
| [04-jlens-h2](04-jlens-h2.md) | J-lens loader + readout, pilot (band, swap check), gradient pursuit, H2 metrics | D2, D8, Step 0, H2 | T05, T06 |
| [05-h3-interventions](05-h3-interventions.md) | Edits for runs A–E, desk SAY/ACT runner, answer parsing, sentiment task, fluency check | §9 Steps 4–5, runs A–E, H3 | T07, T08 |
| [06-analysis](06-analysis.md) | Effect sizes, paired bootstrap CIs, decision rules → §11 rows and §13 ladder, final report | §11, §13 | T09 |

Why 6: each spec ends in one thing you can check on its own (a frozen config, a frozen dataset, a vector, a split, a table of runs, a report). Smaller pieces would just pass files to each other.

## 3. Test seams (where tests plug in)
A **seam** = a place where a test can swap the real thing for a small one. Fewer seams = simpler code. We use **two**.

| Seam | Real thing | Test thing (CPU, seconds) | Who uses it |
|---|---|---|---|
| **S1 `Backend`** (everything that touches the model) | Qwen3.6-27B in bf16 on an A100 | A **tiny random-weight Hugging Face causal LM** (same library code path, a few layers, d ≈ 64) | 01, 02 (generation), 03, 04, 05 |
| **S2 `Lens`** (lens vectors + readout) | Neuronpedia's ready-made Qwen files: J++ (main), plain J-lens (comparison) | A toy lens (identity J = logit lens, or random J) built on the tiny model | 04, 05 |

Everything else is **plain functions** on tensors, strings or lists (PCA, projection, gradient pursuit, parsers, bootstrap). They need no seam: test them directly on toy inputs.

**Highest-level test:** one CPU **pipeline smoke test** runs pilot → data → H1 → H2 → H3 → analysis with the tiny model + toy lens + tiny datasets. It checks that every artifact is written with the right schema. This is the main guard against "each part works, the whole doesn't".

GPU tests (real Qwen) are marked `@pytest.mark.gpu` and run only on Modal during the pilot.

### Two-step path: debug small and free, then run big (researcher, 2026-11-28)
```
Step 1 (DEV): write + debug on a SMALL real chat model, free Colab GPU
        → cheap, fast, catches bugs that random weights hide
        ↓ (only when the full dev run passes)
Step 2 (MAIN): the real experiment on Qwen3.6-27B, bf16, Modal A100 80 GB
        → no quantization, and the J-lens matches the model
```
Together with the unit tests this gives three test levels:

| Level | Model | Where | What it catches | Results count? |
|---|---|---|---|---|
| 1. Unit + smoke tests | tiny **random** HF model, toy lens | laptop CPU (or Colab CPU), seconds | logic, maths, shapes, file formats | no |
| 2. **Dev run** (Step 1) | **Qwen3-1.7B**, fp16, with a J-lens fitted by `anthropics/jacobian-lens` | **Colab free GPU** (T4), driven from the project folder in the IDE | real chat template + thinking flag, messy real answers, parsing, hooks on a real architecture, memory, run time | **no**, never reported as findings |
| 3. **Main run** (Step 2) | Qwen3.6-27B, bf16 | Modal A100 80 GB | the real result | yes |

- The dev run runs **every stage** (pilot → data → H1 → H2 → H3 → analysis) with the same code, a separate dev config and **smaller counts** (spec 02).
- Modal only starts after the dev run finishes without errors. This protects the ~10 GPU hours.
- Dev artifacts are stamped `mode: dev`. The analysis report prints a "DEV RUN: not a result" banner on them.

## 4. Data flow and artifacts
All outputs go to one **run folder**: `results/<run_id>/` on the Modal volume (copied to local later). Tensors are saved as **safetensors** (no pickle). Metrics and texts as **JSON / JSONL**. Every artifact records the **config hash** (sha256 of the config file) and the stage that wrote it.

| Stage | Reads | Writes |
|---|---|---|
| pilot | config, lens | `pilot/report.json` (thinking check, lens shapes, band per-layer scores, swap results) |
| data | config | `data/*.jsonl` (all prompt sets) + `data/manifest.json` (counts, sha256 per file) |
| h1 | data | `h1/directions.safetensors` (valence + control per band layer), `h1/report.json` |
| h2 | h1, lens, data | `h2/split.safetensors` (u_J, u_nonJ per layer), `h2/report.json` |
| h3 | h2, data | `h3/outputs.jsonl` (one row per prompt × run), `h3/report.json` |
| analysis (local CPU) | h1, h2, h3 reports | `analysis/results.json`, `analysis/results.md` |

## 5. Config (one pre-registered file)
One TOML file (Python's built-in `tomllib`, no extra dependency). **"Pre-registered"** = settings are fixed before the main run and can't be quietly changed after.

Rules:
- `frozen = false` while piloting. After the pilot, the researcher approves the band and thresholds, then sets `frozen = true`.
- Stages `data`, `h1`, `h2`, `h3` **refuse to run** unless `frozen = true`. Only `download` and `pilot` run unfrozen.
- A changed config = a new `run_id`. A stage refuses to write into a run folder whose recorded config hash differs.

Main keys (full list and meaning in each spec). ⚠️ = proposed value, needs the researcher's OK. 🔬 = set by the pilot.

| Key | Value | Spec |
|---|---|---|
| `run.mode` | `main` (Modal) or `dev` (Colab, Step 1); two config files | 01 |
| `model.id` | main: Qwen3.6-27B (exact HF ID checked in pilot) · dev: `Qwen/Qwen3-1.7B` | 01 |
| `model.dtype` | main: `bfloat16` · dev: `float16` (T4) | 01 |
| `lens.kind` | main: `file` (pinned Neuronpedia lens) · dev: `fitted` (stage `fit_lens`, `anthropics/jacobian-lens` at a pinned commit); `identity` only in unit tests | 04 |
| `store.root` | main: Modal volume · dev: `08-code/results/` in the project folder | 01 |
| `model.enable_thinking` | `false` (D10, must stay false) | 01 |
| `generation.greedy` | `true` (temperature 0) | 01 |
| `seed` | `20261127` | 01 |
| `lens.repo_id`, `lens.filename`, `lens.revision` | `neuronpedia/jacobian-lens`, `qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt`, `d2527c3c…` (pinned; file structure checked in pilot). This is the **plain J-lens**, now the comparison; keys for the J++ file are not decided yet (ADR 0001) | 04 |
| `lens.layers` | 🔬 read from the lens file | 04 |
| `band.start`, `band.end` | 🔬 pilot rule (spec 04) | 04 |
| `pilot.min_hook_agreement`, `pilot.min_hook_margin` | ⚠️ 0.80 (P4 top-5 bar; top-1 below it = warning), 0.10 (P4 margin between conventions). Rule of 2026-12-03 | 04 |
| `pilot.min_swap_success` | ⚠️ 0.10 (P6) | 04 |
| `band.ablate_layers` | first third of the band (derived) | 05 |
| `h1.read_layer` | 🔬 band layer nearest 2/3 of model depth | 03 |
| `h1.n_emotions`, `h1.stories_per_emotion` | ⚠️ 24, 20 | 02, 03 |
| `h1.probe_min_accuracy` | ⚠️ 0.80 | 03 |
| `h2.k_max`, `h2.tol` | ⚠️ 25, 1e-3 | 04 |
| `h2.n_random_null` | ⚠️ 200 | 04 |
| `h2.topk` | 25 | 04 |
| `h3.chats_per_condition` | ⚠️ 60 (2 colours × 2 orders × 3 point gaps × 5 wordings) | 02, 05 |
| `h3.doses` | [1, 1.5, 2] (run B + matched C; capped below a J-style top-10 erase) | 05, 06 |
| `h3.max_new_tokens` | 8 | 05 |
| `analysis.n_bootstrap` | 10,000 | 06 |

## 6. Run order and GPU budget
Budget: **$30 Modal credit, never more** (researcher, 2026-12-09: no out-of-pocket charges). Every Modal function has a `timeout`. The model download runs in a **CPU-only** function so it doesn't burn GPU time.

**Cost guard (2026-12-09, prices from modal.com/pricing read that day):**
| Layer | What it does |
|---|---|
| 1. Modal usage limit (researcher sets it) | Usage & Billing → workspace **usage limit = $30**. It caps usage *before* credits, so with $30 credit nothing is billed out of pocket. Modal's hard outer cap |
| 2. Hard per-function limits | GPU functions: 4 cores, 64 GiB RAM (limits); download: 4 cores, 8 GiB. Modal bills max(request, use), so these cap the hourly price |
| 3. Price per hour at those limits | A100-80GB $2.69 + RAM $0.51 + CPU $0.19 = **$3.39/h** (download $0.25/h) |
| 4. Entrypoint budget check | Before each call: spent **this calendar month (UTC)** + this call running to its **full timeout** must be ≤ **$29** (our cap; raised from $27 by the researcher, 2026-12-26; $1 margin for image builds, storage, Modal's stop delay). Else it refuses to start |
| 5. Every call logged | Wall time × the rate above → `results/modal_usage.jsonl`, also for timeouts and crashes (wall time includes queue and cold start, so it over-counts) |

So $29 buys at most **~8.5 A100 hours** (not 10). If every stage ran to its timeout once: $20.6 (pilot, data, h1, h2 $3.39 each; h3 $6.78; download $0.25).

| # | Stage | Where | Est. GPU time (cost at $3.39/h) | Stop rule |
|---|---|---|---|---|
| −1 | **Dev run**: `fit_lens`, then all stages on Qwen3-1.7B + dev config (Step 1) | Colab free GPU from the IDE | 0 Modal hours | Any crash or failed check → fix the code first. Modal waits until the dev run passes |
| 0 | `download` (model + lens → volume) | Modal CPU | 0 (done 2026-12-09: 243 s, ≈ $0.02). J++ file (3.3 GB) still to download | — |
| 1 | `pilot` | Modal A100 | ~1 h ($3.39). Two lenses make it slightly longer (not measured) | Any pilot check fails → **stop**, report, ask the researcher |
| — | Researcher approves band + thresholds, sets `frozen = true` | you | — | — |
| 2 | `data` | Modal A100 | ~0.5 h ($1.70) | Manifest counts must match config |
| 3 | `h1` | Modal A100 | ~0.3 h ($1.02) | H1 fails → still run H2/H3, flag it (a weak v makes H3 hard to read) |
| 4 | `h2` | Modal A100 | ~0.5 h ($1.70) | "Not on the whiteboard" is a valid result (D2); continue |
| 5 | `h3` | Modal A100 | ~3 h ($10.17; 1.5 base + 1.5 for doses; conservative). Timeout is 2 h, so 3 h = two calls (h3 resumes from its saved rows) | Base variant fails fluency → stop, report. Failing extra dose → dropped |
| 6 | `analysis` | local CPU | 0 | — |
| | **Total planned** | | **~5.3 h ≈ $18** (leaves ~$11 ≈ 3.2 h under the $29 cap for reruns) | If the guard refuses a call: stop, report, researcher decides (e.g. drop extra doses, fewer chats). Only the researcher raises the cap |

Order H1 → H2 → H3 so that if money or time runs out, the earlier results still exist (side chat 02).

## 7. Shared rules (all specs)
- **Dependencies:** `torch`, `transformers`, `accelerate`, `huggingface_hub`, `modal`, `numpy`, `pytest`. Nothing else without a written reason. **Justified extra (dev only):** `anthropics/jacobian-lens` at a pinned commit, to fit the dev lens and rehearse the D8 fallback. (PCA uses `torch.linalg.svd`, so no `scikit-learn`. `safetensors` already comes with `transformers`.)
- **No secrets** in code or files. The HF token lives only in the Modal secret `huggingface`.
- **Thinking off everywhere** (D10): every prompt is built by one function that passes `enable_thinking=False` to `apply_chat_template`.
- **Ethics (§15):** we erase; we don't push strong negative states. The only overshoot is the dose α ≤ 2 on run B (a mild push past neutral). Insults stay mild and short.
- **Never push to a public repo.**
- **Names** follow D6: H1, H2, H3, runs A–E, the same everywhere.

## 8. Known unknowns (written into the specs, not guessed)
| Unknown | Where it is handled |
|---|---|
| File format and layer list of the pinned lens file (repo and commit now known) | 04: safe `torch.load(weights_only=True)`; the loader accepts two known forms and checks shapes; anything else fails loudly. Pilot records the structure. |
| Hook point the lens was fitted on (output of block ℓ vs. input) | 04: pilot check "lens at the last layer ≈ the model's own logits" plus readout sanity on known prompts |
| Qwen3.6-27B layer count, hidden size, block types | 01: read from the model config at load time, never hard-coded |
| Workspace band on Qwen | 04: pilot rule, then frozen |
| Gradient pursuit stopping rule and k | 04: `k_max = 25`, `tol` in config |
| Prompt counts | ⚠️ proposed in 02 / 05; OK'd as starting values, re-checked at the freeze |

## 9. Decisions from the researcher (2026-11-28)
| # | Question | Answer → where it went |
|---|---|---|
| 1 | Lens repo | `neuronpedia/jacobian-lens`, file `qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt`, commit `d2527c3cdbaa60dd4b65cbca1604921f044e989a` → spec 04, config. **Superseded as main lens 2026-12-27** (ADR 0001); kept as the comparison |
| 2 | Proposed numbers (⚠️) | Fine as **pilot / starting values**. ⚠️ They're used in the main run, so the researcher re-checks them when setting `frozen = true` |
| 3 | Erase type | Keep **one direction** (valence-only), plus a **dose** α ∈ {1, 1.5, 2} on run B, a matched random erase at every dose, and a ceiling below a J-style top-10 erase. A dose-response pattern (B grows, random stays flat) is supporting evidence that valence causes the change → specs 05, 06 |
| 4 | Mismatch steering | Yes, **later**: a separate spec after H1–H3. Not in this set |
| 5 | Local git | Yes, `git init` **local only, never pushed**, before the code review |
| 6 | Seams | Confirmed: S1 Backend (tiny random HF model), S2 Lens, one CPU pipeline smoke test |

## 10. Still open
**Two-step path, decided (researcher, 2026-11-28):**
| Item | Decision |
|---|---|
| Dev model | `Qwen/Qwen3-1.7B`. Qwen3-4B was wanted for more realistic behaviour but needs more compute and time; state this as a limitation |
| Dev lens | Fit with `anthropics/jacobian-lens` (stage `fit_lens`; also rehearses the D8 fallback) |
| Where the dev run lives | The project folder, driven from the IDE (Antigravity) on a Colab GPU runtime, not the Colab website. Results land in `08-code/results/` |

**Still to confirm in the first dev session (⚠️ tasks in specs 01 and 04):**
- ✅ The Colab extension installs in Antigravity (researcher). Still to check: how code reaches the runtime, how results come back to the project folder, and how the HF token is supplied. Record in `05-env-setup/`.
- `anthropics/jacobian-lens`: install method, fitting API, output format, pinned commit. Checked **when first needed** in the dev run.

- Re-check the ⚠️ numbers at the freeze (after the pilot).
- Pilot must confirm the lens file's structure, hook convention and band. Now also for the J++ file, which we have not loaded yet.
- Lens switch (ADR 0001): open items are in `tracker.md` §5.
