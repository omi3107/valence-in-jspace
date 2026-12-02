"""T02 Backend (seam S1) on a tiny random Qwen3 model, CPU. Tests go through the public interface only."""

import pytest
import torch

from vibecheck.backend import Edit, ThinkingLeak, assert_no_think

CHAT = [{"role": "user", "content": "Is the sky blue?"}]


# 1 ------------------------------------------------------------------------
def test_built_prompt_passes_the_think_check_but_a_non_empty_think_block_fails(backend):
    prompt = backend.build_prompt(CHAT)

    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    backend.assert_no_think(prompt)  # the template's own empty block is accepted
    with pytest.raises(ThinkingLeak):
        backend.assert_no_think(prompt + "<think>let me reason</think>")
    with pytest.raises(ThinkingLeak):
        backend.assert_no_think("answer </think>")


def test_think_check_without_a_known_empty_block_rejects_any_think_tag():
    assert_no_think("plain answer")
    with pytest.raises(ThinkingLeak):
        assert_no_think("<think>\n\n</think>\n\n")


def _plain_hidden_states(model, tokenizer, prompt):
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return model(**ids, output_hidden_states=True).hidden_states


# 2 ------------------------------------------------------------------------
def test_sizes_come_from_the_model_config(backend, tiny_model):
    assert backend.n_layers == tiny_model.config.num_hidden_layers == 4
    assert backend.d_model == tiny_model.config.hidden_size == 64
    assert backend.vocab_size == tiny_model.config.vocab_size == 128


def test_residuals_at_layer_l_equal_hf_hidden_states_l_plus_1(backend, tiny_model, tiny_tokenizer):
    prompt = backend.build_prompt(CHAT)
    hs = _plain_hidden_states(tiny_model, tiny_tokenizer, prompt)
    inner = [0, 1, 2]  # every block except the last (see next test)

    full = backend.residuals([prompt], layers=inner, positions="all")
    assert len(full) == 1 and full[0].dtype == torch.float32
    assert full[0].shape == (3, hs[0].shape[1], 64)
    for i, layer in enumerate(inner):
        torch.testing.assert_close(full[0][i], hs[layer + 1][0], atol=1e-5, rtol=0)

    last = backend.residuals([prompt], layers=inner, positions="last")
    assert last.shape == (1, 3, 64)
    torch.testing.assert_close(last[0, 1], hs[2][0, -1], atol=1e-5, rtol=0)

    span = backend.residuals([prompt], layers=[1], positions=[(2, 5)])
    torch.testing.assert_close(span[0, 0], hs[2][0, 2:5].mean(0), atol=1e-5, rtol=0)


def test_last_layer_is_the_block_output_before_the_final_norm(backend, tiny_model, tiny_tokenizer):
    # transformers stores the final-norm output in hidden_states[-1]; layer n-1 is the raw block output.
    prompt = backend.build_prompt(CHAT)
    hs = _plain_hidden_states(tiny_model, tiny_tokenizer, prompt)
    raw = backend.residuals([prompt], layers=[3], positions="all")[0][0]
    torch.testing.assert_close(backend.final_norm(raw), hs[4][0], atol=1e-5, rtol=0)


def test_empty_prompt_list_gives_empty_outputs(backend):
    assert backend.residuals([], layers=[0, 1], positions="last").shape == (0, 2, 64)
    assert backend.residuals([], layers=[0], positions="all") == []


# 8 ------------------------------------------------------------------------
def test_generate_is_greedy_so_two_calls_give_the_same_text(backend):
    prompts = [backend.build_prompt(CHAT), backend.build_prompt([{"role": "user", "content": "Hi"}])]
    first = backend.generate(prompts, max_new_tokens=8)
    second = backend.generate(prompts, max_new_tokens=8)
    assert len(first) == 2 and all(isinstance(t, str) and t for t in first)
    assert first == second
    assert backend.generate([], max_new_tokens=8) == []


# 9 ------------------------------------------------------------------------
def test_next_token_probs_are_softmax_at_each_candidates_first_token(backend, tiny_model, tiny_tokenizer):
    prompt = backend.build_prompt(CHAT)
    probs = backend.next_token_probs([prompt, prompt], candidates=["Blue", "Green", "x"])

    ids = tiny_tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        logits = tiny_model(**ids).logits[0, -1]
    expected = torch.softmax(logits.float(), -1)[[ord("B") - 30, ord("G") - 30, ord("x") - 30]]
    assert tiny_tokenizer.convert_ids_to_tokens([ord("B") - 30]) == ["B"]  # char id = ord - 30
    assert probs.shape == (2, 3)
    torch.testing.assert_close(probs[0], expected, atol=1e-6, rtol=1e-5)
    assert (probs.sum(-1) <= 1).all()


def test_candidates_sharing_a_first_token_are_refused(backend):
    prompt = backend.build_prompt(CHAT)
    with pytest.raises(ValueError, match="first token"):
        backend.next_token_probs([prompt], candidates=["Green", "Greenish"])


# 3 ------------------------------------------------------------------------
def test_an_identity_edit_changes_nothing(backend):
    prompts = [backend.build_prompt(CHAT)]
    identity = Edit(layers=[0, 2], fn=lambda h, layer: h)

    assert backend.generate(prompts, edit=identity, max_new_tokens=6) == backend.generate(prompts, max_new_tokens=6)
    torch.testing.assert_close(
        backend.next_token_probs(prompts, ["a", "b"], edit=identity),
        backend.next_token_probs(prompts, ["a", "b"]),
        atol=0,
        rtol=0,
    )


# 4 ------------------------------------------------------------------------
def test_a_large_edit_changes_outputs_and_then_leaves_the_model_clean(backend):
    prompts = [backend.build_prompt(CHAT)]
    base_probs = backend.next_token_probs(prompts, ["a", "b", "c"])
    base_text = backend.generate(prompts, max_new_tokens=6)
    base_resid = backend.residuals(prompts, layers=[3], positions="last")
    push = torch.randn(backend.d_model, generator=torch.Generator().manual_seed(1)) * 100
    big = Edit(layers=[1], fn=lambda h, layer: h + push)

    assert not torch.allclose(backend.next_token_probs(prompts, ["a", "b", "c"], edit=big), base_probs)
    assert backend.generate(prompts, edit=big, max_new_tokens=6) != base_text

    torch.testing.assert_close(backend.next_token_probs(prompts, ["a", "b", "c"]), base_probs, atol=0, rtol=0)
    torch.testing.assert_close(backend.residuals(prompts, layers=[3], positions="last"), base_resid, atol=0, rtol=0)


def test_the_edit_runs_in_float32(backend):
    dtypes = []
    backend.next_token_probs([backend.build_prompt(CHAT)], ["a"], edit=Edit([0], lambda h, l: dtypes.append(h.dtype) or h))
    assert dtypes == [torch.float32]


# 5 ------------------------------------------------------------------------
def test_an_edit_that_raises_leaves_no_hook_behind(backend):
    prompts = [backend.build_prompt(CHAT)]
    base = backend.next_token_probs(prompts, ["a", "b"])

    def boom(h, layer):
        raise RuntimeError("edit failed")

    with pytest.raises(RuntimeError, match="edit failed"):
        backend.generate(prompts, edit=Edit([0, 1], boom), max_new_tokens=4)
    with pytest.raises(RuntimeError, match="edit failed"):
        backend.next_token_probs(prompts, ["a", "b"], edit=Edit([2], boom))

    torch.testing.assert_close(backend.next_token_probs(prompts, ["a", "b"]), base, atol=0, rtol=0)


# 6 ------------------------------------------------------------------------
def test_the_edit_sees_every_prompt_and_generated_position(backend, tiny_tokenizer):
    prompt = backend.build_prompt(CHAT)
    n_prompt = len(tiny_tokenizer(prompt, add_special_tokens=False)["input_ids"])
    seq_lens = {0: [], 2: []}

    def record(h, layer):
        seq_lens[layer].append(h.shape[1])
        return h

    text = backend.generate([prompt], edit=Edit([0, 2], record), max_new_tokens=5)[0]
    assert len(text) == 5  # char tokenizer: 5 new tokens, none hit EOS
    # first call = whole prompt, then one call per new token fed back (the 5th is never fed back)
    for layer in (0, 2):
        assert seq_lens[layer] == [n_prompt, 1, 1, 1, 1]


# 7 ------------------------------------------------------------------------
MIXED = [
    [{"role": "user", "content": "Hi"}],
    [{"role": "user", "content": "Tell me something nice about the weather today, please."}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Colour?"}],
]


def test_batched_results_with_mixed_lengths_equal_one_by_one(backend):
    prompts = [backend.build_prompt(m) for m in MIXED]
    layers = [0, 3]

    assert backend.generate(prompts, max_new_tokens=6) == [backend.generate([p], max_new_tokens=6)[0] for p in prompts]

    for positions in ("last", [(1, 4), (0, 10), (2, 3)]):
        batched = backend.residuals(prompts, layers=layers, positions=positions)
        singles = [
            backend.residuals([p], layers=layers, positions=positions if positions == "last" else [positions[i]])[0]
            for i, p in enumerate(prompts)
        ]
        torch.testing.assert_close(batched, torch.stack(singles), atol=1e-5, rtol=0)

    batched_all = backend.residuals(prompts, layers=layers, positions="all")
    for p, h in zip(prompts, batched_all):
        torch.testing.assert_close(h, backend.residuals([p], layers=layers, positions="all")[0], atol=1e-5, rtol=0)

    torch.testing.assert_close(
        backend.next_token_probs(prompts, ["a", "b"]),
        torch.cat([backend.next_token_probs([p], ["a", "b"]) for p in prompts]),
        atol=1e-6,
        rtol=1e-5,
    )


# 10 -----------------------------------------------------------------------
def test_a_prompt_longer_than_the_max_length_raises(backend):
    from vibecheck.backend import PromptTooLong

    long_prompt = backend.build_prompt([{"role": "user", "content": "a" * 300}])  # > 256 tokens
    for call in (
        lambda: backend.residuals([long_prompt], layers=[0]),
        lambda: backend.generate([long_prompt], max_new_tokens=2),
        lambda: backend.next_token_probs([long_prompt], ["a"]),
    ):
        with pytest.raises(PromptTooLong):
            call()
    fits = backend.build_prompt([{"role": "user", "content": "a" * 200}])
    with pytest.raises(PromptTooLong):  # fits alone, but not with the new tokens
        backend.generate([fits], max_new_tokens=50)


# token_logprobs (spec interface; used by the fluency check) -----------------
def test_token_logprobs_is_the_mean_log_prob_of_the_continuation(backend, tiny_model, tiny_tokenizer):
    prompts = [backend.build_prompt(CHAT), backend.build_prompt([{"role": "user", "content": "Hi"}])]
    conts = ["Yes.", "Hello there"]
    got = backend.token_logprobs(prompts, conts)

    assert got.shape == (2,)
    for i, (p, c) in enumerate(zip(prompts, conts)):
        p_ids = tiny_tokenizer(p, add_special_tokens=False)["input_ids"]
        c_ids = tiny_tokenizer(c, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = tiny_model(torch.tensor([p_ids + c_ids])).logits[0].float()
        logp = torch.log_softmax(logits, -1)
        want = torch.stack([logp[len(p_ids) - 1 + j, t] for j, t in enumerate(c_ids)]).mean()
        torch.testing.assert_close(got[i], want, atol=1e-5, rtol=0)


# 11 -----------------------------------------------------------------------
@pytest.mark.net
def test_real_qwen_tokenizer_builds_a_thinking_off_prompt():
    """Real Qwen3.6-27B TOKENIZER only (small download, no weights)."""
    from transformers import AutoTokenizer

    from vibecheck.backend import Backend

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")  # ID as in config.main.toml (confirmed in pilot)

    class _SizesOnly:  # Backend reads sizes from the model config; no weights needed here
        config = type("C", (), {"num_hidden_layers": 1, "hidden_size": 1, "vocab_size": 1, "max_position_embeddings": 1})()

        def eval(self):
            return self

    backend = Backend(_SizesOnly(), tok)
    prompt = backend.build_prompt(CHAT)
    thinking_on = tok.apply_chat_template(CHAT, tokenize=False, add_generation_prompt=True)

    backend.assert_no_think(prompt)  # no non-empty think block
    assert prompt != thinking_on
    print("template's empty think block:", repr(backend.empty_think_block))
