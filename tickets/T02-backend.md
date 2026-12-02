# T02: Model backend: thinking-off prompts, read, edit, generate

**Spec:** [01-foundation](../specs/01-foundation.md) (Backend, seam S1)
**Blocked by:** T01
**Status:** resolved
**Type:** task · **Size:** M · **Runs on:** CPU (tiny random HF causal LM)

## What to build
The only code that touches a model. Given a model ID it builds chat prompts with `enable_thinking=False`, returns residuals at chosen layers (output of block ℓ), applies an **Edit** (layers + function) at every position, including generated tokens, generates greedily, and returns next-token probabilities and continuation log-probs. Works the same on a tiny random model (tests), Qwen3-1.7B (dev) and Qwen3.6-27B (main).

## Tests to write first
1. `build_prompt` output passes `assert_no_think`; a string with a non-empty think block fails it (only the template's empty block is accepted).
2. `residuals(layers=[ℓ])` equals `hidden_states[ℓ+1]` from a plain forward pass (tol 1e-5).
3. An identity edit gives the same outputs as no edit.
4. A large additive edit changes outputs; afterwards a plain forward pass equals baseline (hooks removed).
5. An edit that raises leaves no hook behind.
6. The edit sees every position, including each generated token.
7. Batched `generate` / `residuals` with mixed lengths equal one-by-one results.
8. Two `generate` calls give identical text (greedy).
9. `next_token_probs` matches softmax at the candidates' first tokens; shared first tokens raise.
10. A prompt longer than the max length raises.
11. *(`@pytest.mark.net`)* With the real Qwen3.6-27B **tokenizer** only, the built prompt has no non-empty think block and differs from the thinking-on prompt.
12. The artifact store saves and loads tensors as safetensors with the same sidecar metadata (moved here from T01, because it needs torch).

## Done when
- [x] All tests pass on CPU.
- [x] Layer count, hidden size and vocab are read from the model config, never hard-coded.
- [x] Edit maths runs in float32 and casts back.
- [x] The stub stages from T01 still pass the smoke test.

## Comments
- 2026-11-28: done test-first. `src/vibecheck/backend.py` (Backend, Edit, assert_no_think, PromptTooLong, ThinkingLeak), `store.save_tensors/load_tensors`, `tests/test_backend.py` (17 + 1 `net`), 2 tensor tests in `tests/test_store.py`, `tests/conftest.py` (tiny char-level tokenizer with a Qwen3-style template + tiny Qwen3). Full suite `.venv/Scripts/python -m pytest -q` → **62 passed, 1 deselected**; `-m net` (real Qwen3.6-27B tokenizer) → **1 passed**, template's empty block = `'<think>\n\n</think>\n\n'`.
- Last layer: read from a hook on the block output, not `hidden_states[-1]` (HF stores the post-final-norm tensor there). Test 2 checks blocks 0..n-2 against `hidden_states[ℓ+1]`; a separate test pins the last layer as pre-norm.
