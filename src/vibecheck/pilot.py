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


MIN_LAYERS = 4        # default of band.min_layers: shortest band, and fewest layers to erase
MIN_RECALL_EACH = 0.25  # default of band.min_recall_each: each prompt group's own minimum
MIDDLE = (20, 50)     # search window of the middle-layer check (spec 07)


def band(recall: dict[int, float | None], n_layers: int, min_recall: float, min_layers: int) -> tuple[int, int]:
    """P5 rule (researcher, 2026-12-26): (start, end) of the longest unbroken run of lens layers with
    recall >= min_recall, among lens layers <= 0.92 * (n_layers - 1); a tie goes to the earlier run.
    A layer with recall None breaks a run. No run of `min_layers` layers -> CheckFailed.
    """
    limit = MOTOR_DEPTH * (n_layers - 1)
    layers = [layer for layer in sorted(recall) if layer <= limit]
    best: list[int] = []
    run: list[int] = []
    for layer in layers:
        value = recall[layer]
        run = [*run, layer] if value is not None and value >= min_recall else []
        if len(run) > len(best):
            best = run
    if len(best) < max(min_layers, 1):
        raise CheckFailed(f"no unbroken run of at least {min_layers} lens layers with recall@25 >= {min_recall} "
                          f"up to layer {int(limit)} (longest: {len(best)})")
    return best[0], best[-1]


def layer_scores(recall: dict[str, dict[int, float | None]], min_each: float):
    """(score, gated) per layer from {group: {layer: recall}}: score = mean over the groups; gated = the same,
    but None where any group is below min_each (2026-12-28: a layer can't pass on one group alone)."""
    score, gated = {}, {}
    for layer in next(iter(recall.values())):
        values = [by_layer[layer] for by_layer in recall.values()]
        score[layer] = None if None in values else sum(values) / len(values)
        gated[layer] = None if score[layer] is None or min(values) < min_each else score[layer]
    return score, gated


def band_lens_layers(start: int, end: int, lens_layers: list[int]) -> list[int]:
    return [layer for layer in sorted(lens_layers) if start <= layer <= end]


def erase_score(score: dict, lens_layers: list[int]) -> float | None:
    """Mean P5 score over the erased layers (trust gate for runs B and D, spec 05)."""
    xs = [score[layer] for layer in sorted(set(lens_layers))]
    return None if any(x is None for x in xs) else round(sum(xs) / len(xs), 4)


def ablate_layers(start: int, end: int, lens_layers: list[int], min_layers: int) -> list[tuple[int, int]]:
    """Every MODEL layer in the first third of [start, end] (start .. start + (end - start) // 3), but at
    least `min_layers` layers where the band has them,
    each paired with the nearest lens layer at or below it, whose directions it uses."""
    pairs = []
    n = max((end - start) // 3 + 1, min_layers)
    for m in range(start, min(start + n - 1, end) + 1):
        below = [layer for layer in lens_layers if layer <= m]
        if not below:
            raise CheckFailed(f"model layer {m} has no lens layer at or below it")
        pairs.append((m, max(below)))
    return pairs


def read_layer(start: int, end: int, lens_layers: list[int], n_layers: int) -> int:
    """h1.read_layer: band lens layer nearest 2/3 * (n_layers - 1); ties -> the lower layer."""
    target = 2 / 3 * (n_layers - 1)
    return min(band_lens_layers(start, end, lens_layers), key=lambda layer: (abs(layer - target), layer))


def has_word(text: str, words: list[str]) -> bool:
    """Whole-word, case-insensitive match; a plural "s" is allowed (euro -> euros)."""
    return any(re.search(rf"\b{re.escape(w)}s?\b", text, flags=re.IGNORECASE) for w in words)


def first_sentence(text: str) -> str:
    """The text up to its first sentence end or line break (later sentences may name other words by chance)."""
    return re.split(r"""(?<=[\w"'”’*)])[.!?](?=["'”’*)\s]|$)|\n""", text.lstrip("\n"), maxsplit=1)[0]


def swap_success(text: str, a_words: list[str], b_words: list[str]) -> bool:
    """P6: the output names a China keyword (b) and no France keyword (a)."""
    return has_word(text, b_words) and not has_word(text, a_words)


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


MAX_RIVALS_ABOVE = 1  # P5: rivals that may outrank the hidden word: one close relative (wolf/dog, wrist/hand)


def hits(logits: torch.Tensor, targets: torch.Tensor, k: int, rivals: list[list[int]] | None = None,
         max_above: int = MAX_RIVALS_ABOVE) -> torch.Tensor:
    """[n] bool: the target is among the k largest logits AND at most `max_above` of its rivals, the words of
    the same kind, rank as high or higher (researcher, 2026-12-28): "some country word is likely" lifts all
    of them alike, so the right one near their top shows that the hidden step was worked out.
    logits [n, V], targets [n]."""
    hit = (logits.topk(k, dim=-1).indices == targets.to(logits.device)[:, None]).any(-1).cpu()
    if rivals is not None:
        for i, others in enumerate(rivals):
            if others:
                hit[i] &= int((logits[i, others] >= logits[i, targets[i]]).sum()) <= max_above
    return hit


def wrong_word_rate(logits: torch.Tensor, k: int, wrong: list[list[int]]) -> float:
    """How easy the test is: mean over rows of the share of that row's wrong words among the k largest logits."""
    top = logits.topk(k, dim=-1).indices.tolist()
    return sum(len(set(w) & set(best)) / len(w) for w, best in zip(wrong, top, strict=True)) / len(wrong)


MIN_ANSWERED = 0.80     # below: the test may be too hard (the model itself doesn't know the answers)
MAX_WRONG_SHARE = 0.50  # above: too easy (wrong words show up more than half as often as the right ones)


def difficulty(groups: dict[str, dict], layers: list[int]) -> tuple[dict, list[str]]:
    """Warnings only (2026-12-28, judgement limits set before any result): they never change the pick or a bar.
    groups = {name: {"n_used", "n_answered", "right": {layer: share}, "wrong": {layer: share}}}; right / wrong =
    how often the looked-for word / a wrong word is in the lens top k, averaged over `layers` (the used band)."""
    report, warnings = {}, []
    for name, g in groups.items():
        at = [layer for layer in layers if g["right"].get(layer) is not None]
        right, wrong = (sum(g[k][layer] for layer in at) / len(at) if at else None for k in ("right", "wrong"))
        answered = g["n_answered"] / g["n_used"]
        hard = answered < MIN_ANSWERED - 1e-9
        easy = bool(at) and wrong > MAX_WRONG_SHARE * right + 1e-9
        report[name] = {"answered": answered, "right_word": right, "wrong_word": wrong,
                        "too_hard": hard, "too_easy": easy}
        if hard:
            warnings.append(f"P5 {name}: may be too hard, the model itself answers only {answered:.0%} right "
                            f"(limit {MIN_ANSWERED:.0%}); see recall_answered")
        if easy:
            warnings.append(f"P5 {name}: may be too easy, wrong words are in the lens top k {wrong:.0%} of the time, "
                            f"right words {right:.0%} (limit: half as often)")
    return report, warnings


MIN_FRESH_MEAN = 0.40  # P5b bars, set before any result. With 60 prompts, layers that truly score 0.50 would
MIN_FRESH_EACH = 0.20  # miss a 0.50 bar about 45% of the time, a 0.40 bar about 5%


def fresh_rule(groups: dict[str, float]) -> tuple[float, bool]:
    """P5b (researcher, 2026-12-28): (mean over the groups, passed). groups = {name: score on the picked layers}."""
    mean = sum(groups.values()) / len(groups)
    return mean, mean >= MIN_FRESH_MEAN - 1e-9 and min(groups.values()) >= MIN_FRESH_EACH - 1e-9


def ranks(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """[n]: the target's place in each row's list (1 = top word). logits [n, V], targets [n]."""
    return ((logits > logits.gather(-1, targets.to(logits.device)[:, None])).sum(-1) + 1).cpu()


def median_rank(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return float(ranks(logits, targets).float().quantile(0.5))


# Words an answer may start with before the feeling itself ("very sad", "a little sad"). Reported only.
LEAD_INS = ("very", "so", "really", "extremely", "incredibly", "deeply", "quite", "pretty", "too", "truly",
            "absolutely", "completely", "utterly", "terribly", "both", "a")


def lead_in(text: str) -> str | None:
    """The filler word `text` starts with, or None."""
    first = re.match(r"\s*([A-Za-z]+)", text)
    word = first.group(1).lower() if first else None
    return word if word in LEAD_INS else None


def region(erased: list[int]) -> str:
    """Which side the main run tests: where most erased layers are; a tie counts as the middle."""
    inside = sum(MIDDLE[0] <= m <= MIDDLE[1] for m in erased)
    return "middle" if 2 * inside >= len(erased) else "late"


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
