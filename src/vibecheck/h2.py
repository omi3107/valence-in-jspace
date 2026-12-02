"""H2 math (spec 04, H2a/H2b/grading): is valence on the whiteboard (J-space)?

Pure functions on tensors; the `h2` stage (stages/h2.py) feeds them lens vectors and readouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

UNDEFINED_REL = 1e-6  # ||p|| or ||q|| <= this * ||x|| -> that unit vector is undefined (flagged)


@dataclass(frozen=True)
class Split:
    ids: list[int]          # chosen atom (token) ids, in pick order
    coefs: list[float]      # their coefficients, all > 0
    p: torch.Tensor         # J-part  = atoms[ids].T @ coefs   [d]
    q: torch.Tensor         # non-J part = x - p               [d]
    r2: float               # R²_J = 1 - ||q||² / ||x||², in [0, 1]
    u_J: torch.Tensor | None     # p / ||p||, None when undefined
    u_nonJ: torch.Tensor | None  # q / ||q||, None when undefined
    flags: list[str]        # "u_J_undefined", "u_nonJ_undefined"


def _pursuit(x: torch.Tensor, atoms: torch.Tensor, k_max: int, tol: float) -> dict[int, float]:
    """Non-negative gradient pursuit, the spec pseudocode. atoms: [V, d] unit rows.

    Ties in argmax -> lowest id (torch.argmax returns the first maximum). One guard beyond the
    pseudocode: a step that would raise the error is undone and the loop stops, so the error
    never goes up (R²_J stays in [0, 1]); and it stops once the residual is float noise.
    """
    xx = float(x @ x)
    r, S = x.clone(), []
    c = torch.zeros(0, dtype=x.dtype, device=x.device)  # coefficients on S, same order
    err_prev = xx
    for _ in range(k_max):
        g = atoms @ r
        i = int(torch.argmax(g))
        if float(g[i]) <= 0:
            break
        if i not in S:
            S.append(i)
            c = torch.cat([c, c.new_zeros(1)])
        idx = torch.tensor(S, device=atoms.device)
        g_S = g[idx]
        D_S = atoms[idx]                     # [|S|, d]
        Dg = g_S @ D_S
        denom = float(Dg @ Dg)
        if denom == 0:
            break
        c_new = torch.clamp(c + (float(g_S @ g_S) / denom) * g_S, min=0)
        r_new = x - c_new @ D_S
        err = float(r_new @ r_new)
        if err > err_prev:
            break
        c, r = c_new, r_new
        if err <= UNDEFINED_REL**2 * xx:  # nothing left but float noise
            break
        if (err_prev - err) / xx < tol:
            break
        err_prev = err
    return {i: float(v) for i, v in zip(S, c.tolist(), strict=True) if v != 0}  # clamped: zeros only


def split(x: torch.Tensor, atoms: torch.Tensor, k_max: int, tol: float) -> Split:
    """Split x into a J-part p (non-negative mix of <= k_max atoms) and the rest q = x - p."""
    x = x.float()
    atoms = atoms.to(x.device, torch.float32)
    chosen = _pursuit(x, atoms, k_max, tol)
    ids, coefs = list(chosen), list(chosen.values())
    p = (torch.tensor(coefs, device=x.device) @ atoms[ids]) if ids else torch.zeros_like(x)
    q = x - p
    xn = float(x.norm())
    r2 = min(1.0, max(0.0, 1 - float(q @ q) / (xn * xn)))
    flags = []
    u_J = u_nonJ = None
    if not ids or float(p.norm()) <= UNDEFINED_REL * xn:
        flags.append("u_J_undefined")
    else:
        u_J = (p / p.norm()).contiguous()
    if float(q.norm()) <= UNDEFINED_REL * xn:
        flags.append("u_nonJ_undefined")
    else:
        u_nonJ = (q / q.norm()).contiguous()
    return Split(ids=ids, coefs=coefs, p=p, q=q, r2=r2, u_J=u_J, u_nonJ=u_nonJ, flags=flags)


# ---- H2b: per-prompt top-k ranks ------------------------------------------------------------------

def single_token_ids(tokenizer, words: list[str]) -> tuple[list[int], list[str]]:
    """Token ids of each word's single-token forms, bare ("good") and space-prefixed (" good").

    Returns (sorted unique ids, words with no single-token form). Skipped words are left out of
    H2b and of the valence-token mass, and listed in the report.
    """
    ids, skipped = set(), []
    for w in words:
        forms = [tokenizer(f, add_special_tokens=False)["input_ids"] for f in (w, " " + w)]
        found = [f[0] for f in forms if len(f) == 1]
        if found:
            ids.update(found)
        else:
            skipped.append(w)
    return sorted(ids), skipped


def best_rank(logits: torch.Tensor, span: tuple[int, int], token_ids: list[int]) -> int | None:
    """Best (lowest) 1-based rank of any token in `token_ids` over positions span[0]..span[1]-1.

    logits: [n_positions, V]. Rank = 1 + number of tokens with a strictly higher logit.
    None when there are no token ids.
    """
    if not token_ids:
        return None
    x = logits[span[0] : span[1]].float()
    best = x[:, token_ids].max(-1).values          # the set's top logit at each position
    ranks = 1 + (x > best[:, None]).sum(-1)        # its rank there
    return int(ranks.min())


def is_hit(rank: int | None, topk: int) -> bool:
    return rank is not None and rank <= topk


# ---- null, lift, mass, grading ------------------------------------------------------------------

def null_directions(acts: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """[n, d] null directions unit(a_i - a_j), i != j drawn at random (numpy, seeded).

    acts: [n_texts, d] neutral-text activations. Pairs with a zero difference (identical texts)
    are redrawn; fewer than two distinct activations -> ValueError.
    """
    import numpy as np

    acts = acts.float()
    if len(torch.unique(acts, dim=0)) < 2:
        raise ValueError("the null needs at least two distinct neutral-text activations")
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        i, j = rng.choice(len(acts), size=2, replace=False)
        diff = acts[i] - acts[j]
        norm = float(diff.norm())
        if norm > 0:
            out.append(diff / norm)
    return torch.stack(out).contiguous()


def lift_ci(hits_a: list[bool], hits_b: list[bool], n_bootstrap: int, seed: int) -> tuple[float, float, float]:
    """(lift, ci_low, ci_high): lift = hit rate(a) - hit rate(b); 95% percentile bootstrap CI,
    each group resampled with replacement on its own (they are different texts)."""
    import numpy as np

    a, b = np.asarray(hits_a, dtype=float), np.asarray(hits_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("lift needs texts in both groups")
    rng = np.random.default_rng(seed)
    boot = (a[rng.integers(0, len(a), size=(n_bootstrap, len(a)))].mean(1)
            - b[rng.integers(0, len(b), size=(n_bootstrap, len(b)))].mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def token_mass(ids: list[int], coefs: list[float], token_ids: list[int]) -> float | None:
    """Share of the pursuit's coefficient mass on `token_ids`; None if nothing was picked."""
    total = sum(coefs)
    if total == 0:
        return None
    wanted = set(token_ids)
    return sum(c for i, c in zip(ids, coefs, strict=True) if i in wanted) / total


def grade(r2_valence: float, null_r2: list[float], r2_control: float, lift: float,
          ci: tuple[float, float]) -> dict:
    """Pre-registered H2 rule (spec 04). (a) R²_J(v) > null 95th pct AND > R²_J(control);
    (b) lift > 0 and its CI excludes 0. strong = both, partial = one, against = neither."""
    import numpy as np

    p95 = float(np.percentile(null_r2, 95))
    a = bool(r2_valence > p95 and r2_valence > r2_control)
    b = bool(lift > 0 and ci[0] > 0)
    return {"a": a, "b": b, "null_p95": p95,
            "grade": "strong" if a and b else "partial" if a or b else "against"}


# ---- residual reading + atoms ------------------------------------------------------------------

HOOKS = ("block_output", "block_input")


def hook_of(config) -> str:
    try:
        return config["lens"]["hook"]
    except KeyError:
        raise ValueError("missing config key lens.hook (set after the pilot)") from None


def residual_blocks(layers: list[int], hook: str) -> dict[int, int]:
    """{lens layer: block whose OUTPUT we read}. block_input: lens layer l reads block l - 1."""
    if hook not in HOOKS:
        raise ValueError(f"unknown lens.hook {hook!r}; expected one of {HOOKS}")
    if hook == "block_output":
        return {layer: layer for layer in layers}
    if 0 in layers:
        raise ValueError("lens.hook = block_input has no residual at lens layer 0 (no previous block)")
    return {layer: layer - 1 for layer in layers}


def unit_rows(m: torch.Tensor) -> torch.Tensor:
    """Each row / its norm (float32); all-zero rows stay zero."""
    m = m.float()
    n = m.norm(dim=1, keepdim=True)
    return m / torch.where(n > 0, n, torch.ones_like(n))
