# T03: J-lens loader and readout

**Spec:** [04-jlens-h2](../specs/04-jlens-h2.md) (Lens, seam S2; Lens in the dev run)
**Blocked by:** T01
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU (toy lens files); one optional download check

## What to build
A lens object that loads a lens file safely, maps it to Jacobians per layer (form A) or lens-vector matrices (form B), checks every shape, and gives `layers`, `vectors(ℓ)`, `readout(h, ℓ)` and `token_vector(ℓ, t)`. It also provides the identity stand-in lens (logit lens) for tests, and a **structure check** that reports a file's keys, dtypes, shapes and layers without needing the model.

## Tests to write first
1. A toy form-A file loads; `vectors(ℓ)` equals `W_U · J_ℓ`.
2. A toy form-B file loads; wrong V or d raises.
3. Unknown tensor names raise an error listing everything found.
4. Loading uses `torch.load(weights_only=True)`; a file that needs unsafe loading fails and is **not** retried unsafely.
5. With `J = I`, `readout(h, last layer)` equals the tiny model's logits (tol 1e-4). This also checks hook indexing.
6. `vectors(ℓ)` keeps at most one layer cached.
7. The structure check returns keys, dtypes, shapes and layer list for a toy file.

## Done when
- [x] All tests pass on CPU.
- [x] Pinned lens keys (`lens.repo_id`, `lens.filename`, `lens.revision`) are in the main config. *(Researcher decision, 2026-11-28: they stay **only** in `config.main.toml`, one source of truth. The dev config uses `kind = "fitted"`. T11's structure check reads the keys from the main config.)*
- [ ] Optional: the structure check runs on the real pinned 27B file (download only, no model) and its output is saved. Do it here or in T11, whichever has the disk space. *(→ T11; not downloaded here)*

## Comments
- 2026-11-28: Built `src/vibecheck/lens.py` + `tests/test_lens.py`. **12 tests** (ticket tests 1–7 plus wrong-d form A, layer out of range, J-before-norm permutation check), all green; full suite 59 passed. Hook/norm finding: `hidden_states[-1]` is already normed in HF Qwen3, so the last layer's residual must come from a block forward hook (tracker §3). Open: dev-config lens keys (tracker §5); real-file structure check → T11.
