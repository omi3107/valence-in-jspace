# T12: Modal app and the main pilot (Step 2 starts)

**Spec:** [01-foundation](../specs/01-foundation.md) (Modal app), [04-jlens-h2](../specs/04-jlens-h2.md) (Pilot), overview §6
**Blocked by:** T11 (dev run passed)
**Status:** needs-info (pilot main-003 done, proposals OK'd and in config main-004; **frozen 2026-12-30** by the researcher; ticket close-out left)
**Type:** task · **Size:** M · **Runs on:** Modal (CPU for download, A100 80 GB for pilot)

## What to build
The Modal app: pinned image (allowed packages only), `model-cache` volume (HF cache + results), `huggingface` secret, a **CPU-only** `download` function (Qwen3.6-27B weights + the pinned lens file), and GPU wrappers with a `timeout` on every function that call the same stage functions. Then run `pilot` on Qwen3.6-27B in bf16 and hand the report to the researcher.

## Tests to write first
1. *(`@pytest.mark.gpu`)* Real Qwen loads in bf16; `n_layers`, `d_model` reported; 5 generations have no `<think>`.
2. *(`@pytest.mark.gpu`)* The pinned lens loads; P1–P6 run; the report has every field.
3. The local entrypoint runs exactly one stage per call.
4. Every function declares a timeout; download runs without a GPU.

## Done when
- [x] `pilot/report.json` exists on the volume and is copied into the project results folder.
- [x] Researcher reviews the proposals (band, ablate layers, read layer, hook) and the ⚠️ numbers (✅ both OK'd 2026-12-29, in config main-004), then sets `frozen = true` in `config.main.toml` (✅ 2026-12-30: "Yes, freeze it").
- [x] Modal usage after the pilot recorded (cost check against the $27 cap / $30 credit; see overview §6 cost guard).
- [ ] If any pilot check fails: stop and report; no further Modal stages.

## Comments
- 2026-12-10: app works on Modal; `download` ok. Pilot: P1, P3 pass; **P4 failed** (block_output 0.80, block_input 0.75, logit lens 0.85, top-5 1.0, n = 40); P5/P6 not run. Stopped. Report in `results/main-001/pilot/`. Spent ≤ $0.13. See tracker §2 and §5.
- 2026-12-10: researcher: P4 stays **failed**; re-test later with the P4 follow-up (200 new prompts, same thresholds). See tracker §3; budget question in §5.
- 2026-12-10: pilot can go on past the accepted P4 fail (`pilot.accepted_p4_hook`). Next: `download` (CPU, cached) + `pilot` as main-002, after researcher OK.
- 2026-12-10: main-002 pilot complete. P1, P3, P5, P6 pass; P4 fail (accepted, disclosed). Proposals: hook block_output, band 54–57, ablate 54–55, read layer 54, lens layers 0–62. Spent ≤ $0.25 of the $27 cap. `gpu` tests 1–2: covered by the real report, test itself still a placeholder.
- 2026-12-25 (relayed from a side chat with the researcher, 2026-12-25): main run uses the current settings, band 54–57. Run **not** started, config not edited, not frozen. See tracker §3.
- 2026-12-27 (researcher): the pilot re-run uses **J++ Lens** to pick layers; plain J-lens runs on the same prompts as a comparison only ([ADR 0001](../../docs/adr/0001-jpp-main-lens.md)). Thresholds unchanged; main-002 stays as a plain J-lens result. **To do before the re-run:** second lens in config and code (not implemented), download the J++ file (3.3 GB, not done), settle the open lens items in tracker §5.
- 2026-12-29 (researcher OK'd): `config.main.toml` set to **main-003**: J++ main lens (sha256 checked), plain J-lens compared, band ≥ 4 layers, mean ≥ 0.50, each group ≥ 0.25, fallback 54–57. `frozen` still false. Two-step 20 also accepts "egg". The to-do list of 2026-12-27 is done except the J++ download.
- 2026-12-29: main-003 pilot complete with J++. P1, P3, P5, P5b, P6 pass; P4 fails on the margin (0.965 vs 0.975, top-5 1.0), goes on per the agreed rule. Proposals: band 39–57, erase 39–45, read layer 42, hook block_output. Erase layers are in the middle, so roles swap: the later check erases 54–57. Spent at most $0.44 this month.
