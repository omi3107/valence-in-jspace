# T12: Modal app and the main pilot (Step 2 starts)

**Spec:** [01-foundation](../specs/01-foundation.md) (Modal app), [04-jlens-h2](../specs/04-jlens-h2.md) (Pilot), overview §6
**Blocked by:** T11 (dev run passed)
**Status:** claimed (agent building the app; researcher launches Modal and approves the freeze)
**Type:** task · **Size:** M · **Runs on:** Modal (CPU for download, A100 80 GB for pilot)

## What to build
The Modal app: pinned image (allowed packages only), `model-cache` volume (HF cache + results), `huggingface` secret, a **CPU-only** `download` function (Qwen3.6-27B weights + the pinned lens file), and GPU wrappers with a `timeout` on every function that call the same stage functions. Then run `pilot` on Qwen3.6-27B in bf16 and hand the report to the researcher.

## Tests to write first
1. *(`@pytest.mark.gpu`)* Real Qwen loads in bf16; `n_layers`, `d_model` reported; 5 generations have no `<think>`.
2. *(`@pytest.mark.gpu`)* The pinned lens loads; P1–P6 run; the report has every field.
3. The local entrypoint runs exactly one stage per call.
4. Every function declares a timeout; download runs without a GPU.

## Done when
- [ ] `pilot/report.json` exists on the volume and is copied into the project results folder.
- [ ] Researcher reviews the proposals (band, ablate layers, read layer, hook) and the ⚠️ numbers, then sets `frozen = true` in `config.main.toml`.
- [ ] Modal usage after the pilot recorded (cost check against the $27 cap / $30 credit; see overview §6 cost guard).
- [ ] If any pilot check fails: stop and report; no further Modal stages.
