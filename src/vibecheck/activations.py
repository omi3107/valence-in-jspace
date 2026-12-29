"""Texts fed as one user message, read over their own tokens (spec 03 step 1; used by h1, h2, erases)."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from vibecheck import h1

BATCH = 8  # prompts per forward pass; any value gives the same numbers (Backend batching is exact)


def text_residuals(backend, texts: list[str], blocks: list[int], skip: int,
                   edit=None) -> Iterator[tuple[torch.Tensor, h1.Span]]:
    """(residuals [n_blocks, tokens, d], the text's own span from `skip` on) for each text, in order."""
    for i in range(0, len(texts), BATCH):
        chunk = texts[i : i + BATCH]
        prompts = [backend.build_prompt([{"role": "user", "content": t}], add_generation_prompt=False) for t in chunk]
        spans = [h1.story_span(backend.tokenizer, p, t, skip) for p, t in zip(prompts, chunk, strict=True)]
        yield from zip(backend.residuals(prompts, blocks, positions="all", edit=edit), spans, strict=True)


def text_means(backend, texts: list[str], blocks: list[int], skip: int) -> tuple[torch.Tensor, int]:
    """[n_texts, n_blocks, d] span means (cpu) and the count of texts shorter than `skip`."""
    acts, n_short = [], 0
    for h, span in text_residuals(backend, texts, blocks, skip):
        acts.append(h1.span_mean(h, span).cpu())
        n_short += span.short
    return torch.stack(acts), n_short
