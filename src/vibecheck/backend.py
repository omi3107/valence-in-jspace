"""Backend (seam S1): the only code that touches a model (spec 01, Backend).

Rules:
- Every prompt goes through `build_prompt`, which passes `enable_thinking=False` (D10).
- "Layer l" = the output of decoder block l (0-based), read and edited with a forward hook
  on that block.
- Edits run in float32, at every position (prompt and each generated token); hooks are
  always removed, even after an error.
- Batches use left padding, attention masks and matching position ids, so batched results
  equal one-by-one results.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import torch

_THINK_TAG = re.compile(r"</?think>")
_EMPTY_THINK = re.compile(r"<think>\s*</think>\s*")


class ThinkingLeak(AssertionError):
    """A `<think>` block that isn't the template's own empty block."""


def assert_no_think(text: str, allowed_empty: str | None = None) -> None:
    """Raise if `<think>` or `</think>` appears, except the exact `allowed_empty` block."""
    rest = text.replace(allowed_empty, "") if allowed_empty else text
    if _THINK_TAG.search(rest):
        raise ThinkingLeak(f"thinking tag found: {text[-200:]!r}")


class PromptTooLong(ValueError):
    """A prompt is longer than the model's max length (never truncated silently)."""


@dataclass(frozen=True)
class Edit:
    """Change the output of each listed block: `fn(h [batch, seq, d] float32, layer) -> h`."""

    layers: list[int]
    fn: Callable[[torch.Tensor, int], torch.Tensor]


Positions = str | list[tuple[int, int]]


class Backend:
    def __init__(self, model, tokenizer, max_length: int | None = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        cfg = getattr(model.config, "text_config", None) or model.config  # multimodal configs nest it
        self.n_layers: int = cfg.num_hidden_layers
        self.d_model: int = cfg.hidden_size
        self.vocab_size: int = cfg.vocab_size
        self.max_length: int = max_length or cfg.max_position_embeddings
        self.empty_think_block = self._find_empty_think_block()

    @classmethod
    def from_pretrained(cls, model_id: str, dtype: str, device_map: str | None = None, cache_dir: str | None = None):
        """Load a HF chat model + tokenizer. The HF token, if needed, comes from the environment only."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, dtype), device_map=device_map, cache_dir=cache_dir
        )
        return cls(model, tokenizer)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _decoder(self):
        return self.model.get_decoder()

    def _blocks(self):
        return self._decoder().layers

    # ---- reading ---------------------------------------------------------
    @torch.no_grad()
    def residuals(self, prompts: list[str], layers: list[int], positions: Positions = "last",
                  edit: Edit | None = None):
        """Block outputs at `layers`, float32, real (non-pad) tokens only; under `edit` if given.

        positions="all"  -> list of [n_layers, n_tokens, d] (one per prompt)
        positions="last" -> [n_prompts, n_layers, d] at the last prompt token
        [(start, end)]   -> [n_prompts, n_layers, d], mean over tokens start..end-1 of each prompt
        """
        if not prompts:
            return [] if positions == "all" else torch.zeros(0, len(layers), self.d_model)
        batch = self._encode(prompts)
        with self._hooks(capture=layers, edit=edit) as seen:
            self.model(**batch, use_cache=False)
        stacked = torch.stack([seen[layer][0] for layer in layers], dim=1)  # [b, L, seq, d]
        lengths = batch["attention_mask"].sum(-1).tolist()
        seq = stacked.shape[2]
        per_prompt = [stacked[i, :, seq - n :] for i, n in enumerate(lengths)]  # drop left pads
        if positions == "all":
            return per_prompt
        if positions == "last":
            return torch.stack([h[:, -1] for h in per_prompt])
        return torch.stack([h[:, a:b].mean(1) for h, (a, b) in zip(per_prompt, positions, strict=True)])

    # ---- generation ------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts: list[str], edit: Edit | None = None, max_new_tokens: int = 64) -> list[str]:
        """Greedy continuations (new tokens only, special tokens removed), `edit` at every step."""
        if not prompts:
            return []
        batch = self._encode(prompts, extra_tokens=max_new_tokens)
        batch.pop("position_ids")  # generate derives them from the attention mask
        with self._hooks(edit=edit):
            out = self.model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new = out[:, batch["input_ids"].shape[1] :]
        texts = self.tokenizer.batch_decode(new, skip_special_tokens=True)
        for text in texts:
            self.assert_no_think(text)
        return texts

    # ---- scoring ---------------------------------------------------------
    @torch.no_grad()
    def next_token_probs(self, prompts: list[str], candidates: list[str], edit: Edit | None = None) -> torch.Tensor:
        """[n_prompts, n_candidates]: probability of each candidate's FIRST token after each prompt."""
        first = self._first_tokens(candidates)
        if not prompts:
            return torch.zeros(0, len(candidates))
        batch = self._encode(prompts)
        with self._hooks(edit=edit):
            logits = self.model(**batch, use_cache=False).logits[:, -1]  # left padding: last = real
        return torch.softmax(logits.float(), dim=-1)[:, first].cpu()

    @torch.no_grad()
    def token_logprobs(self, prompts: list[str], continuations: list[str]) -> torch.Tensor:
        """[n]: mean log-prob of each continuation's tokens after its prompt, UNEDITED model."""
        if not prompts:
            return torch.zeros(0)
        tok = self.tokenizer
        p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        c_ids = [tok(c, add_special_tokens=False)["input_ids"] for c in continuations]
        if any(not c for c in c_ids):
            raise ValueError("empty continuation")
        batch = self._pad([p + c for p, c in zip(p_ids, c_ids, strict=True)])
        logp = torch.log_softmax(self.model(**batch, use_cache=False).logits.float(), dim=-1)
        width = batch["input_ids"].shape[1]
        out = []
        for i, c in enumerate(c_ids):
            # token at position t is predicted by the logits at t-1; continuation is the right end
            pred = logp[i, width - len(c) - 1 : width - 1]
            out.append(pred.gather(-1, torch.tensor(c, device=pred.device)[:, None]).mean())
        return torch.stack(out).cpu()

    def _first_tokens(self, candidates: list[str]) -> list[int]:
        first = [self.tokenizer(c, add_special_tokens=False)["input_ids"][0] for c in candidates]
        if len(set(first)) != len(first):
            names = [self.tokenizer.convert_ids_to_tokens(i) for i in first]
            raise ValueError(f"candidates share a first token: {list(zip(candidates, names))}")
        return first

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        norm = self._decoder().norm
        return norm(h.to(self.device, norm.weight.dtype)).float()

    def unembedding(self) -> torch.Tensor:
        """W_U [vocab, d_model], float32."""
        return self.model.get_output_embeddings().weight.detach().float()

    # ---- plumbing --------------------------------------------------------
    def _encode(self, texts: list[str], extra_tokens: int = 0) -> dict:
        """Tokenize as-is (the template already adds special tokens), left-pad, check length."""
        ids = [self.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
        return self._pad(ids, extra_tokens)

    def _pad(self, ids: list[list[int]], extra_tokens: int = 0) -> dict:
        """Left-pad to one batch. Raise if any sequence (+ `extra_tokens` to generate) exceeds max length."""
        longest = max(len(x) for x in ids)
        if longest + extra_tokens > self.max_length:
            raise PromptTooLong(
                f"prompt of {longest} tokens (+{extra_tokens} new) > max length {self.max_length}"
            )
        width = longest
        pad = self.tokenizer.pad_token_id
        input_ids = torch.tensor([[pad] * (width - len(x)) + x for x in ids])
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids])
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        dev = self.device
        return {"input_ids": input_ids.to(dev), "attention_mask": mask.to(dev), "position_ids": position_ids.to(dev)}

    @contextmanager
    def _hooks(self, edit: Edit | None = None, capture: list[int] = ()):
        """Hook block outputs: apply `edit` (float32, cast back) and record `capture` layers.

        Yields {layer: [tensor per forward call]}. Hooks are removed on exit, error or not.
        """
        edit_layers = set(edit.layers) if edit else set()
        seen: dict[int, list[torch.Tensor]] = {layer: [] for layer in capture}

        def make_hook(layer: int):
            def hook(_module, _inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                if layer in edit_layers:
                    h = edit.fn(h.float(), layer).to(h.dtype)
                if layer in seen:
                    seen[layer].append(h.detach().float())
                if layer in edit_layers:
                    return (h, *output[1:]) if isinstance(output, tuple) else h
                return None

            return hook

        blocks = self._blocks()
        handles = [blocks[layer].register_forward_hook(make_hook(layer)) for layer in sorted(edit_layers | set(seen))]
        try:
            yield seen
        finally:
            for handle in handles:
                handle.remove()

    # ---- prompts ---------------------------------------------------------
    def build_prompt(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
        self.assert_no_think(prompt)
        return prompt

    def assert_no_think(self, text: str) -> None:
        assert_no_think(text, self.empty_think_block)

    def _find_empty_think_block(self) -> str | None:
        """The exact empty think block the template adds with thinking off (None if it adds none)."""
        probe = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        match = _EMPTY_THINK.search(probe)
        return match.group(0) if match else None
