"""Readout word filter (researcher, 2026-12-28), the J++ Lens "Readout Filtering" rule: tokens with no
letter or digit (spaces, punctuation, empty output rows) are left out when lens words are ranked.

Same rule for J++, plain J-lens and the logit lens. Not used in P4 (it compares with the model's own next
token, which may be punctuation) nor in the dose ceiling's reference erase (J-paper style).
"""

from __future__ import annotations

import torch


def non_word_mask(tokenizer, n_rows: int) -> torch.Tensor:
    """[n_rows] bool, True = hidden. n_rows = rows of the output matrix, which can exceed the tokenizer."""
    n_tokens = len(tokenizer)
    return torch.tensor([i >= n_tokens or not any(ch.isalnum() for ch in tokenizer.decode([i]))
                         for i in range(n_rows)])


def words_only(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """A copy of logits [..., V] with the hidden tokens at -inf, so they take no place in the ranking."""
    return logits.masked_fill(mask.to(logits.device), float("-inf"))


def require_visible(ids, mask: torch.Tensor) -> None:
    hidden = [int(i) for i in ids if mask[int(i)]]
    if hidden:
        raise ValueError(f"looked-for token ids hidden by the word filter: {hidden}")
