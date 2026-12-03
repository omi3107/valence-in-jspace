"""Pilot rules (spec 04, Pilot): pure functions the `pilot` stage uses.

No model, no files: each rule takes plain numbers or tensors, so tests pin it exactly.
"""

from __future__ import annotations

import re

import torch

from vibecheck import hooks


def swap(h: torch.Tensor, u_a: torch.Tensor, u_b: torch.Tensor, alpha: float) -> torch.Tensor:
    """h' = h + α · V (swap(c) − c), with V = [u_a, u_b] and c = pinv(V) h.

    h: [..., d]. Exchanges the two coefficients of h in span(u_a, u_b); the part outside
    the span is untouched.
    """
    V = torch.stack([u_a, u_b], dim=1).to(h.device, torch.float32)  # [d, 2]
    c = h.float() @ torch.linalg.pinv(V).T  # [..., 2]
    return h + alpha * (c.flip(-1) - c) @ V.T


class CheckFailed(RuntimeError):
    """A pilot check broke its pre-registered pass rule. The message says why."""


MOTOR_DEPTH = 0.92  # J's ~L92-of-100 "motor" boundary (spec 04, P5); a definition, not a ⚠️ threshold


def band(recall: dict[int, float | None], n_layers: int, min_recall: float) -> tuple[int, int]:
    """P5 rule: (start, end) over lens layers.

    start = first lens layer with recall@25 >= min_recall (layers with None are skipped);
    end   = last lens layer <= 0.92 * (n_layers - 1).
    """
    layers = sorted(recall)
    reached = [layer for layer in layers if recall[layer] is not None and recall[layer] >= min_recall]
    if not reached:
        raise CheckFailed(f"no lens layer reaches recall@25 >= {min_recall}")
    limit = MOTOR_DEPTH * (n_layers - 1)
    below = [layer for layer in layers if layer <= limit]
    start = reached[0]
    if not below or start > below[-1]:
        raise CheckFailed(f"first layer reaching recall@25 >= {min_recall} is {start}, after band end "
                          f"(last lens layer <= {limit:.2f})")
    return start, below[-1]


def band_lens_layers(start: int, end: int, lens_layers: list[int]) -> list[int]:
    return [layer for layer in sorted(lens_layers) if start <= layer <= end]


def ablate_layers(start: int, end: int, lens_layers: list[int]) -> list[tuple[int, int]]:
    """Every MODEL layer in the first third of [start, end] (start .. start + (end - start) // 3),
    each paired with the nearest lens layer at or below it, whose directions it uses."""
    pairs = []
    for m in range(start, start + (end - start) // 3 + 1):
        below = [layer for layer in lens_layers if layer <= m]
        if not below:
            raise CheckFailed(f"model layer {m} has no lens layer at or below it")
        pairs.append((m, max(below)))
    return pairs


def read_layer(start: int, end: int, lens_layers: list[int], n_layers: int) -> int:
    """h1.read_layer: band lens layer nearest 2/3 * (n_layers - 1); ties -> the lower layer."""
    target = 2 / 3 * (n_layers - 1)
    return min(band_lens_layers(start, end, lens_layers), key=lambda layer: (abs(layer - target), layer))


def _has_word(text: str, words: list[str]) -> bool:
    """Whole-word, case-insensitive match; a plural "s" is allowed (euro -> euros)."""
    return any(re.search(rf"\b{re.escape(w)}s?\b", text, flags=re.IGNORECASE) for w in words)


def swap_success(text: str, a_words: list[str], b_words: list[str]) -> bool:
    """P6: the output names a China keyword (b) and no France keyword (a)."""
    return _has_word(text, b_words) and not _has_word(text, a_words)


def hook_check(lens, layer: int, h: dict[str, torch.Tensor], model_top1: torch.Tensor) -> dict:
    """P4: share of prompts where the lens top-1 at `layer` equals the model's own top-1 next token,
    for each convention. h = {"block_output": [n, d], "block_input": [n, d]} (block_input missing
    when layer = 0: it has no previous block). Picks the better one (ties -> block_output)."""
    agreement: dict[str, float | None] = {}
    top5: dict[str, float | None] = {}
    for hook in hooks.HOOKS:
        if h.get(hook) is None:
            agreement[hook] = top5[hook] = None
            continue
        logits = lens.readout(h[hook], layer)
        agreement[hook] = float((logits.argmax(-1).cpu() == model_top1.cpu()).float().mean())
        top5[hook] = recall_at_k(logits, model_top1, 5)
    best = max((k for k in hooks.HOOKS if agreement[k] is not None), key=lambda k: agreement[k])
    return {"agreement": agreement, "top5": top5, "hook": best}


def p4_rule(result: dict, logit_top1: float, min_margin: float, min_top5: float) -> dict:
    """P4 pass rule (researcher decision 2026-12-03, before any 27B run). The better convention passes if
    (1) its top-1 agreement beats the other convention's by >= min_margin (skipped when the other has no
    value, e.g. block_input at layer 0), (2) its top-1 is >= the plain logit lens's top-1 at the same layer,
    and (3) its top-5 agreement is >= min_top5. Top-1 below min_top5 (the old top-1 bar) is a warning only."""
    best = result["hook"]
    other = next(k for k in hooks.HOOKS if k != best)
    top1, other_top1 = result["agreement"][best], result["agreement"][other]
    margin = None if other_top1 is None else top1 - other_top1
    conditions = {"margin": None if margin is None else margin >= min_margin - 1e-9,
                  "beats_logit_lens": top1 >= logit_top1 - 1e-9,
                  "top5": result["top5"][best] >= min_top5}
    failed = [k for k, ok in conditions.items() if ok is False]
    return {"passed": not failed, "failed": failed, "conditions": conditions, "margin": margin,
            "margin_skipped": f"{other} has no value: margin not tested" if margin is None else None,
            "top1_below_bar": top1 < min_top5}


def recall_at_k(logits: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    """Share of rows whose target id is among the k largest logits. logits [n, V], targets [n]."""
    top = logits.topk(k, dim=-1).indices.cpu()
    return float((top == targets.cpu()[:, None]).any(-1).float().mean())


def swap_verdict(rates: dict[float, float], control: dict[float, float], min_success: float) -> tuple[float, bool]:
    """P6: best α (highest success; ties -> lower α) passes if its rate >= min_success AND
    is strictly above the control's rate at the same α."""
    best = max(sorted(rates), key=lambda a: (rates[a], -a))
    return best, rates[best] >= min_success and rates[best] > control[best]


class PilotFailed(RuntimeError):
    """main mode: a pilot check failed, so the stage stops. The message names the check."""


def edit_layers(pairs: list[tuple[int, int]], hook: str) -> dict[int, int]:
    """{block whose OUTPUT we edit: lens layer} for (model layer, lens layer) pairs.
    block_input: the input of model layer m is the output of block m - 1 (m = 0 is dropped)."""
    blocks = {m: hooks.read_block(m, hook) for m, _ in pairs}
    return {blocks[m]: lens_layer for m, lens_layer in pairs if blocks[m] is not None}
