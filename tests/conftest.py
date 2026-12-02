"""Shared tiny model + tokenizer for Backend tests (CPU, random weights, built locally, no download)."""

import pytest
import torch
import transformers

# Simplified Qwen3-style chat template: thinking off adds an EMPTY think block, like the real one.
CHAT_TEMPLATE = r"""{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}
{{- '<think>\n\n</think>\n\n' -}}
{%- endif -%}
{%- endif -%}"""

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
MAX_LEN = 256


def make_tiny_tokenizer():
    """Character-level tokenizer: printable ASCII + newline + <unk> + 3 special tokens (100 ids < vocab 128)."""
    from tokenizers import Tokenizer, decoders, models

    chars = ["<unk>", "\n"] + [chr(c) for c in range(32, 127)]
    vocab = {ch: i for i, ch in enumerate(chars)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.decoder = decoders.Fuse()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        additional_special_tokens=SPECIALS[:1],
    )
    fast.chat_template = CHAT_TEMPLATE
    fast.model_max_length = MAX_LEN
    return fast


def make_tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=MAX_LEN,
        pad_token_id=None,
    )
    model = transformers.Qwen3ForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():  # all-ones RMSNorm is ~idempotent and would hide a double-norm bug
        model.model.norm.weight.uniform_(0.5, 1.5)
    return model


@pytest.fixture(scope="session")
def tiny_tokenizer():
    return make_tiny_tokenizer()


@pytest.fixture(scope="session")
def tiny_model():
    return make_tiny_model()


@pytest.fixture
def backend(tiny_model, tiny_tokenizer):
    from vibecheck.backend import Backend

    return Backend(tiny_model, tiny_tokenizer)


@pytest.fixture
def offline_download(monkeypatch, tmp_path):
    """Stage `download` without network: a fake HF snapshot folder (snapshots/<sha>/files)."""
    snap = tmp_path / "fake-hub" / "snapshots" / "fakesha"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("vibecheck.stages.download.snapshot_download", lambda **kw: str(snap))
    return snap
