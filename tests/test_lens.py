"""T03: J-lens loader and readout (spec 04, Lens seam S2).

Everything runs on CPU with a tiny random Qwen3 model and toy lens files
built here (not shared with other test files).
"""

import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from vibecheck.lens import Lens, LensError, inspect_lens_file

V, D, N_LAYERS = 128, 64, 4


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=V, hidden_size=D, intermediate_size=128, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    m = Qwen3ForCausalLM(cfg).eval()
    # Random final-norm weight: with all-ones weight RMSNorm is (nearly) idempotent,
    # so "normed twice" would look the same as "normed once" and hide hook bugs.
    with torch.no_grad():
        m.model.norm.weight.uniform_(0.5, 1.5)
    return m


def make_lens(model, path, **kw):
    return Lens.from_file(
        path, unembed=model.lm_head.weight.detach(), norm=model.model.norm, n_layers=N_LAYERS, **kw
    )


def test_form_a_file_loads_and_vectors_are_unembed_times_jacobian(model, tmp_path):
    torch.manual_seed(1)
    jac = {0: torch.randn(D, D), 2: torch.randn(D, D)}
    path = tmp_path / "lens.pt"
    torch.save(jac, path)

    lens = make_lens(model, path)

    assert lens.layers == [0, 2]
    w_u = model.lm_head.weight.detach()
    for layer, j in jac.items():
        expected = w_u @ j  # row t = J^T W_U[t]
        torch.testing.assert_close(lens.vectors(layer), expected)
        torch.testing.assert_close(lens.token_vector(layer, 5), j.T @ w_u[5])


def test_form_b_file_loads_lens_vectors_as_given(model, tmp_path):
    torch.manual_seed(2)
    vecs = {1: torch.randn(V, D), 3: torch.randn(V, D)}
    path = tmp_path / "lens.pt"
    torch.save(vecs, path)

    lens = make_lens(model, path)

    assert lens.layers == [1, 3]
    torch.testing.assert_close(lens.vectors(3), vecs[3])
    torch.testing.assert_close(lens.token_vector(1, 7), vecs[1][7])


@pytest.mark.parametrize(
    "shape, needle",
    [
        ((V + 1, D), "vocab"),     # form B, wrong V
        ((V, D + 1), "d_model"),   # form B, wrong d
        ((D + 1, D + 1), "d_model"),  # form A, wrong d
    ],
)
def test_wrong_shape_raises(model, tmp_path, shape, needle):
    path = tmp_path / "lens.pt"
    torch.save({0: torch.randn(*shape)}, path)

    with pytest.raises(LensError, match=needle):
        make_lens(model, path)


def test_unknown_layout_raises_listing_every_tensor_found(model, tmp_path):
    path = tmp_path / "lens.pt"
    torch.save({"weird": torch.zeros(3, 5), "extra": {"bias": torch.zeros(7)}}, path)

    with pytest.raises(LensError) as err:
        make_lens(model, path)

    msg = str(err.value)
    assert "weird" in msg and "(3, 5)" in msg
    assert "extra.bias" in msg and "(7,)" in msg


class _RunsCodeOnUnpickle:
    """Unpickling this calls os.mkdir(marker): a stand-in for code hidden in a .pt file."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        import os
        return (os.mkdir, (self.marker,))


def test_file_needing_unsafe_loading_fails_and_is_not_retried_unsafely(model, tmp_path):
    marker = tmp_path / "code_ran"
    path = tmp_path / "evil.pt"
    torch.save({0: _RunsCodeOnUnpickle(marker)}, path)

    with pytest.raises(LensError, match="weights_only"):
        make_lens(model, path)

    assert not marker.exists(), "the hidden code ran: file was loaded unsafely"


def _block_outputs(model, ids):
    """Output of every decoder block (lens layer l = output of block l), plus the logits."""
    outs, hooks = {}, []
    for i, block in enumerate(model.model.layers):
        hooks.append(block.register_forward_hook(
            lambda mod, inp, out, i=i: outs.__setitem__(i, out[0] if isinstance(out, tuple) else out)
        ))
    try:
        with torch.no_grad():
            res = model(ids, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    return outs, res


def test_identity_lens_readout_at_last_layer_equals_model_logits(model):
    ids = torch.randint(0, V, (2, 6), generator=torch.Generator().manual_seed(3))
    outs, res = _block_outputs(model, ids)
    lens = Lens.identity(
        unembed=model.lm_head.weight.detach(), norm=model.model.norm, n_layers=N_LAYERS
    )
    last = N_LAYERS - 1

    with torch.no_grad():
        got = lens.readout(outs[last], last)

    assert lens.layers == list(range(N_LAYERS))
    torch.testing.assert_close(got, res.logits, atol=1e-4, rtol=1e-4)
    # Hook trap: block l's output is hidden_states[l + 1] except at the last block,
    # where HF hands back the already-normed tensor. Feeding that would norm twice.
    for layer in range(last):
        torch.testing.assert_close(res.hidden_states[layer + 1], outs[layer])
    with torch.no_grad():
        assert not torch.allclose(lens.readout(res.hidden_states[-1], last), res.logits, atol=1e-4)


def test_form_a_readout_applies_j_before_the_norm(model, tmp_path):
    # J = permutation P, so J h = h[perm]; P and P^T give different results.
    perm = torch.randperm(D, generator=torch.Generator().manual_seed(4))
    path = tmp_path / "lens.pt"
    torch.save({1: torch.eye(D)[perm]}, path)
    lens = make_lens(model, path)
    plain = Lens.identity(unembed=model.lm_head.weight.detach(), norm=model.model.norm, n_layers=N_LAYERS)
    h = torch.randn(3, D, generator=torch.Generator().manual_seed(5))

    with torch.no_grad():
        torch.testing.assert_close(lens.readout(h, 1), plain.readout(h[:, perm], 1))


def test_vectors_keep_at_most_one_layer_cached(model, tmp_path):
    path = tmp_path / "lens.pt"
    torch.save({0: torch.randn(D, D), 1: torch.randn(D, D)}, path)
    lens = make_lens(model, path)

    first = lens.vectors(0)
    assert lens.vectors(0) is first          # same layer again: served from cache
    other = lens.vectors(1)
    assert lens.vectors(1) is other
    assert lens.vectors(0) is not first      # layer 0 was dropped when layer 1 was cached


def test_structure_check_describes_file_without_the_model(tmp_path):
    path = tmp_path / "lens.pt"
    torch.save({3: torch.zeros(8, 8), 10: torch.zeros(8, 8, dtype=torch.bfloat16)}, path)

    info = inspect_lens_file(path)

    assert info["keys"] == ["3", "10"]
    assert info["tensors"] == {
        "3": {"dtype": "float32", "shape": [8, 8]},
        "10": {"dtype": "bfloat16", "shape": [8, 8]},
    }
    assert info["layers"] == [3, 10]
    json.dumps(info)  # goes into pilot/report.json as is


def test_layer_out_of_range_raises(model, tmp_path):
    path = tmp_path / "lens.pt"
    torch.save({N_LAYERS: torch.randn(D, D)}, path)

    with pytest.raises(LensError, match="layer"):
        make_lens(model, path)


# ---- T11: the anthropics/jacobian-lens file layout ------------------------------
def _jlens_file(path, jac):
    """What `JacobianLens.save` writes (jacobian-lens @ 581d398): J per source layer + metadata."""
    torch.save({"J": {k: v.half() for k, v in jac.items()}, "n_prompts": 100,
                "source_layers": sorted(jac), "d_model": D}, path)


def test_jacobian_lens_repo_file_loads_as_form_a_and_keeps_its_path(model, tmp_path):
    torch.manual_seed(2)
    jac = {0: torch.randn(D, D), 3: torch.randn(D, D)}
    path = tmp_path / "jacobian_lens.pt"
    _jlens_file(path, jac)

    lens = make_lens(model, path)

    assert lens.form == "A" and lens.layers == [0, 3]
    assert lens.path == path
    w_u = model.lm_head.weight.detach()
    torch.testing.assert_close(lens.vectors(3), w_u @ jac[3].half().float())


def test_structure_check_finds_layers_inside_a_jacobian_lens_repo_file(tmp_path):
    path = tmp_path / "jacobian_lens.pt"
    _jlens_file(path, {1: torch.zeros(D, D), 2: torch.zeros(D, D)})

    info = inspect_lens_file(path)

    assert info["layers"] == [1, 2]
    assert info["other"]["n_prompts"] == 100 and info["other"]["d_model"] == D
    assert info["tensors"]["J.1"] == {"dtype": "float16", "shape": [D, D]}


def test_jacobian_lens_file_with_wrong_d_model_metadata_raises(model, tmp_path):
    path = tmp_path / "jacobian_lens.pt"
    torch.save({"J": {0: torch.zeros(D, D)}, "n_prompts": 1, "source_layers": [0], "d_model": D + 1}, path)

    with pytest.raises(LensError, match="d_model"):
        make_lens(model, path)
