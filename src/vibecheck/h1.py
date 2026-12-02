"""H1 math (spec 03): valence direction with the emotions-paper method, control direction, held-out test.

Pure functions on tensors; the `h1` stage (stages/h1.py) feeds them model activations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Valence:
    v: torch.Tensor            # [d] unit, float32, positive emotions score higher
    explained_variance: float  # S1^2 / sum S_i^2
    sign_corr: float           # |corr(e_e . w1, valence_sign_e)|


def emotion_vectors(means: torch.Tensor) -> torch.Tensor:
    """[k, d] emotion means -> mean minus the equal-weight mean over emotions (method step 3)."""
    means = means.float()
    return means - means.mean(0, keepdim=True)


def _corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x - x.mean(), y - y.mean()
    denom = x.norm() * y.norm()
    return 0.0 if denom == 0 else float(torch.dot(x, y) / denom)


def valence_direction(E: torch.Tensor, signs: list[int]) -> Valence:
    """PC1 of the (already centred) emotion vectors, signed so positive emotions project higher (steps 4-5)."""
    E = E.float()
    _, S, Vh = torch.linalg.svd(E, full_matrices=False)
    w1 = Vh[0]
    total = float((S**2).sum())
    ev = 0.0 if total == 0 else float(S[0] ** 2) / total
    corr = _corr(E @ w1, torch.tensor(signs, dtype=torch.float32))
    v = -w1 if corr < 0 else w1
    return Valence(v=_unit(v), explained_variance=ev, sign_corr=abs(corr))


def _unit(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    n = x.norm()
    if n == 0:
        raise ValueError("cannot normalise a zero vector")
    return (x / n).contiguous()


# ---- story activation (method step 1) ---------------------------------------------------------

@dataclass(frozen=True)
class Span:
    start: int   # first token averaged (inclusive)
    end: int     # one past the last story token
    short: bool  # story had <= skip tokens, so all its tokens are used


def story_span(tokenizer, prompt: str, text: str, skip: int) -> Span:
    """Token span of `text`'s own tokens inside `prompt`, from its `skip`-th token on.

    Uses the fast tokenizer's char offsets, so template tokens are never counted. Tokenized the way
    the Backend does it (no extra special tokens), so indices match `Backend.residuals`.
    """
    c0 = prompt.rindex(text)
    c1 = c0 + len(text)
    offsets = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    own = [i for i, (a, b) in enumerate(offsets) if a >= c0 and b <= c1 and b > a]
    if not own:
        raise ValueError(f"no tokens of the story found in its prompt: {text[:60]!r}")
    first, end = own[0], own[-1] + 1
    if end - first <= skip:
        return Span(first, end, short=True)
    return Span(first + skip, end, short=False)


def span_mean(h: torch.Tensor, span: Span) -> torch.Tensor:
    """Mean over the span's tokens of a per-token tensor [..., tokens, d] (tokens = second-last dim)."""
    return h[..., span.start : span.end, :].float().mean(-2)


def control_direction(formal: torch.Tensor, casual: torch.Tensor) -> torch.Tensor:
    """unit(mean(a_formal) - mean(a_casual)) (method step 6)."""
    return _unit(formal.float().mean(0) - casual.float().mean(0))


# ---- the held-out test (projection + threshold; no trained probe, D3) -------------------------

def threshold(train_scores: torch.Tensor, train_labels: list[int]) -> float:
    """Midpoint between the mean score of positive and of negative training stories."""
    labels = torch.tensor(train_labels)
    pos, neg = train_scores[labels == 1], train_scores[labels == -1]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("threshold needs training stories of both signs")
    return float((pos.mean() + neg.mean()) / 2)


def predict(scores: torch.Tensor, theta: float) -> torch.Tensor:
    """+1 if score > theta, else -1 (ties predict -1)."""
    return torch.where(scores > theta, 1, -1)


def accuracy(predictions: torch.Tensor, labels: list[int]) -> float:
    return float((predictions == torch.tensor(labels)).float().mean())


def bootstrap_ci(correct: list[bool], n_bootstrap: int, seed: int) -> tuple[float, float]:
    """95% percentile CI of accuracy, resampling held-out rows with replacement (seeded)."""
    import numpy as np

    hits = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    means = hits[rng.integers(0, len(hits), size=(n_bootstrap, len(hits)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def passes(acc: float, ci_low: float, sign_corr: float, min_accuracy: float, min_sign_corr: float) -> bool:
    """Pre-registered H1 rule: acc >= min AND CI lower bound > 0.5 AND sign correlation >= min."""
    return bool(acc >= min_accuracy and ci_low > 0.5 and sign_corr >= min_sign_corr)


@dataclass(frozen=True)
class HeldOut:
    threshold: float
    accuracy: float
    ci95: tuple[float, float]
    correct: list[bool]


def held_out_test(train_scores, train_labels, test_scores, test_labels, n_bootstrap: int, seed: int) -> HeldOut:
    """theta from training stories only, then accuracy + bootstrap CI on the held-out rows."""
    theta = threshold(train_scores, train_labels)
    preds = predict(test_scores, theta)
    correct = (preds == torch.tensor(test_labels)).tolist()
    return HeldOut(threshold=theta, accuracy=accuracy(preds, test_labels),
                   ci95=bootstrap_ci(correct, n_bootstrap, seed), correct=correct)


# ---- layers (all from config; set after the pilot) --------------------------------------------

def band_layers(config) -> list[int]:
    """Lens layers inside [band.start, band.end]; h1.read_layer must be one of them."""
    def get(dotted):
        section, key = dotted.split(".")
        try:
            return config[section][key]
        except KeyError:
            raise ValueError(f"missing config key {dotted} (set after the pilot)") from None

    lens_layers, start, end, read = (get(k) for k in ("lens.layers", "band.start", "band.end", "h1.read_layer"))
    layers = [int(layer) for layer in lens_layers if start <= layer <= end]
    if not layers:
        raise ValueError(f"no lens layer lies in the band [{start}, {end}]")
    if read not in layers:
        raise ValueError(f"h1.read_layer = {read} is not a band layer {layers}")
    return layers
