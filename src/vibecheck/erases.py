"""Erases for H3 (spec 05): the erase operator, runs A–E and their random controls, doses, dose ceiling, fluency gate.

erase_α(h) = h − α · Q (Qᵀh − m): the component of h along the orthonormal basis Q [d, r] is set to
its neutral value m [r] (α = 1) or pushed a little past it (α > 1, at most 2, ethics §15).

T09 calls `prepare(backend, lens, config, store)` (steps 1–3 of the h3 stage). Everything is built
from saved artifacts (`h2/split`, data sets) and config; no direction is recomputed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from vibecheck import hooks
from vibecheck.activations import BATCH, text_means
from vibecheck.backend import Edit
from vibecheck.pilot import edit_layers
from vibecheck.vectors import unit

MAX_DOSE = 2.0  # ethics §15: never push further than mirroring around neutral
D_REUSES_RE = (0.90, 1.10)  # D within 10% of E's size: E's random erases serve as its control (spec 07)


# ---- the operator -----------------------------------------------------------------------------------

def erase(h: torch.Tensor, Q: torch.Tensor, m: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """h [..., d] float32; Q [d, r] orthonormal; m [r]."""
    Q = Q.to(h.device, torch.float32)
    return h - alpha * (h @ Q - m.to(h.device, torch.float32)) @ Q.T


def matched_random(h: torch.Tensor, u: torch.Tensor, m_u: float, r: torch.Tensor, m_r: float,
                   alpha: float = 1.0) -> torch.Tensor:
    """Runs C@α, RD, RE. For C@α: C_α(h) = h − ‖δ_α‖ · sign(rᵀh − m_r) · r, with δ_α = α · u (uᵀh − m_u) the change
    B@α makes. u, r unit [d]. sign(0) counts as +1, so the size always matches B@α."""
    u = u.to(h.device, torch.float32)
    r = r.to(h.device, torch.float32)
    size = alpha * (h @ u - m_u).abs()
    sign = torch.where(h @ r - m_r >= 0, 1.0, -1.0)
    return h - (size * sign)[..., None] * r


def random_directions(acts: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """[n, d] unit(a_i − a_j) for n distinct random pairs i ≠ j of neutral activations [n_texts, d]
    (same kind as the H2 null; numpy, seeded). Pairs with a zero difference are skipped."""
    acts = acts.float()
    pairs = [(i, j) for i in range(len(acts)) for j in range(i + 1, len(acts)) if bool((acts[i] != acts[j]).any())]
    if len(pairs) < n:
        raise ValueError(f"need {n} distinct neutral-activation pairs for random directions, found {len(pairs)}")
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(pairs), size=n, replace=False)
    out = []
    for k in picked:
        i, j = pairs[int(k)]
        if rng.random() < 0.5:
            i, j = j, i
        out.append(unit(acts[i] - acts[j]))
    return torch.stack(out).contiguous()


def reference_delta(h: torch.Tensor, lens, layer: int, k: int) -> torch.Tensor:
    """J §3.5-style reference erase, measured only: Δ_ref = Q_ref Q_refᵀ h per position, Q_ref =
    orthonormalised lens vectors of the top-k tokens of that position's lens readout. h [n, d]."""
    h = h.float()
    top = lens.readout(h, layer).topk(k, dim=-1).indices  # [n, k]
    vecs = lens.vectors(layer)
    V = vecs[top.to(vecs.device)].float().to(h.device)  # [n, k, d]
    U, S, _ = torch.linalg.svd(V.transpose(1, 2), full_matrices=False)  # U [n, d, k]
    keep = (S > S[:, :1] * 1e-6).float()  # drop directions of a rank-deficient top-k set
    coef = (U.transpose(1, 2) @ h[..., None]).squeeze(-1) * keep  # [n, k]
    return (U @ coef[..., None]).squeeze(-1)


# ---- variants ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Variant:
    """One H3 run variant. `edit` is None for run A. `dose` is α for B and C (None for the others);
    `random_dir` 0..n-1 for C (as big as B), RD (as big as D) and RE (as big as E)."""

    run: str
    dose: float | None = None
    random_dir: int | None = None
    edit: Edit | None = None

    @property
    def name(self) -> str:
        name = self.run if self.dose is None else f"{self.run}@{self.dose:g}"
        return name if self.random_dir is None else f"{name}#{self.random_dir}"

    @property
    def extra_dose(self) -> bool:
        """B@α / C@α with α > 1: dropped (not fatal) when it fails a gate."""
        return self.dose is not None and self.dose > 1


@dataclass(frozen=True)
class LayerParams:
    """What the edits need at one edited block (float32, cpu). None = undefined there."""

    model_layer: int
    lens_layer: int
    u_J: torch.Tensor | None
    m_J: float | None
    u_nonJ: torch.Tensor | None
    m_nonJ: float | None
    Q_E: torch.Tensor  # [d, 1], the valence direction v
    m_E: torch.Tensor
    r: torch.Tensor  # [n_random, d], shared by C, RD and RE
    m_r: torch.Tensor  # [n_random]


def check_doses(doses) -> list[float]:
    doses = [float(a) for a in doses]
    if 1.0 not in doses:
        raise ValueError(f"h3.doses must contain 1 (the frozen main run B); got {doses}")
    if any(not 1.0 <= a <= MAX_DOSE for a in doses) or len(set(doses)) != len(doses):
        raise ValueError(f"h3.doses must be distinct and in [1, {MAX_DOSE}] (spec 05: doses push past "
                         f"neutral; ethics §15); got {doses}")
    return sorted(doses)


def layer_map(ablate_layers, lens_layers, hook: str) -> dict[int, tuple[int, int]]:
    """{block whose output we edit: (model layer, lens layer)}. Each model layer in band.ablate_layers
    uses the nearest lens layer at or below it; the block follows lens.hook (pilot.edit_layers)."""
    pairs = []
    for m in ablate_layers:
        below = [layer for layer in lens_layers if layer <= m]
        if not below:
            raise ValueError(f"ablate layer {m} has no lens layer at or below it (lens layers {sorted(lens_layers)})")
        pairs.append((int(m), max(below)))
    blocks = edit_layers(pairs, hook)
    model_of = {hooks.read_block(m, hook): m for m, _ in pairs}
    return {b: (model_of[b], blocks[b]) for b in sorted(blocks)}


def neutral_activations(backend, texts: list[str], blocks: list[int], skip: int) -> torch.Tensor:
    """[n_texts, n_blocks, d]: h1-style text means (each text as one user message, its own tokens
    from `skip` on) of the outputs of `blocks`."""
    return text_means(backend, texts, blocks, skip)[0]


def _params(backend, lens, config, split, neutral_texts, ablate_layers) -> dict[int, LayerParams]:
    mapping = layer_map(ablate_layers, lens.layers, hooks.hook_of(config))
    blocks = list(mapping)
    acts = neutral_activations(backend, neutral_texts, blocks, config["h1"]["skip_tokens"])
    n_random, seed = config["h3"]["n_random_dirs"], config["run"]["seed"]
    out = {}
    for j, b in enumerate(blocks):
        model_layer, lens_layer = mapping[b]
        a = acts[:, j]
        u_J, u_nonJ = (split.get(f"{key}/{lens_layer}") for key in ("u_J", "u_nonJ"))
        u_J = None if u_J is None else u_J.float().cpu()
        u_nonJ = None if u_nonJ is None else u_nonJ.float().cpu()
        # run E = the whole valence signal: v = p + q (word + non-word part together), whatever the split
        Q_E = unit(split[f"p/{lens_layer}"].float().cpu() + split[f"q/{lens_layer}"].float().cpu())[:, None]
        r = random_directions(a, n_random, seed)
        out[b] = LayerParams(
            model_layer, lens_layer,
            u_J, None if u_J is None else float((a @ u_J).mean()),
            u_nonJ, None if u_nonJ is None else float((a @ u_nonJ).mean()),
            Q_E, (a @ Q_E).mean(0),
            r, (a @ r.T).mean(0),
        )
    return out


def _variants(params: dict[int, LayerParams], doses: list[float], n_random: int):
    has_J = [b for b, p in params.items() if p.u_J is not None]
    has_nonJ = [b for b, p in params.items() if p.u_nonJ is not None]

    def b_edit(alpha):
        return Edit(has_J, lambda h, b: erase(h, params[b].u_J[:, None], torch.tensor([params[b].m_J]), alpha))

    def c_edit(alpha, i):
        return Edit(has_J, lambda h, b: matched_random(h, params[b].u_J, params[b].m_J, params[b].r[i],
                                                        float(params[b].m_r[i]), alpha))

    def random_like(run, blocks, direction):
        """The 3 random erases as big as `direction(p)` = (u, m)'s erase at every position."""
        def edit(i):
            return Edit(blocks, lambda h, b: matched_random(h, *direction(params[b]), params[b].r[i], float(params[b].m_r[i])))
        return [Variant(run, None, i, edit(i)) for i in range(n_random)]

    variants, skipped = [Variant("A")], []
    if has_J:
        variants += [Variant("B", a, None, b_edit(a)) for a in doses]
        variants += [Variant("C", a, i, c_edit(a, i)) for a in doses for i in range(n_random)]
    else:
        skipped += [{"run": run, "reason": "u_J undefined at every ablate layer"} for run in ("B", "C")]
    if has_nonJ:
        variants.append(Variant("D", edit=Edit(
            has_nonJ, lambda h, b: erase(h, params[b].u_nonJ[:, None], torch.tensor([params[b].m_nonJ])))))
        variants += random_like("RD", has_nonJ, lambda p: (p.u_nonJ, p.m_nonJ))
    else:
        skipped.append({"run": "D", "reason": "u_nonJ undefined at every ablate layer"})
    variants.append(Variant("E", edit=Edit(list(params), lambda h, b: erase(h, params[b].Q_E, params[b].m_E))))
    variants += random_like("RE", list(params), lambda p: (p.Q_E[:, 0], float(p.m_E[0])))
    return variants, skipped, {"B": has_J, "C": has_J, "D": has_nonJ, "RD": has_nonJ, "E": list(params),
                               "RE": list(params)}


class Built(NamedTuple):
    variants: list[Variant]
    report: dict
    params: dict[int, LayerParams]  # {edited block: what its edits use}


def _norm(t: torch.Tensor | None) -> float | None:
    return None if t is None else float(t.float().norm())


def build(backend, lens, config, split: dict, neutral_texts: list[str], ablate_layers=None) -> Built:
    """Stage step 1: every variant's Edit from the saved H2 split + config, and the skipped runs.
    Neutral means m are read at each edited block on `neutral_texts`. `ablate_layers`: default
    `band.ablate_layers`; the later check (spec 07) passes its own."""
    doses = check_doses(config["h3"]["doses"])
    params = _params(backend, lens, config, split, neutral_texts, ablate_layers or config["band"]["ablate_layers"])
    variants, skipped, run_blocks = _variants(params, doses, config["h3"]["n_random_dirs"])
    layers = {
        str(p.model_layer): {
            "block": b, "lens_layer": p.lens_layer,
            "u_J_defined": p.u_J is not None, "u_nonJ_defined": p.u_nonJ is not None,
            "m_J": p.m_J, "m_nonJ": p.m_nonJ,
            # review S4: ‖p‖ (J-part) and ‖q‖ (non-J part) of v at the lens layer this block uses
            "norm_p": _norm(split.get(f"p/{p.lens_layer}")), "norm_q": _norm(split.get(f"q/{p.lens_layer}")),
            "m_E": p.m_E.tolist(),
            "m_random": p.m_r.tolist(),
        }
        for b, p in params.items()
    }
    report = {
        "hook": hooks.hook_of(config),
        "layers": layers,
        "run_model_layers": {run: [params[b].model_layer for b in bs] for run, bs in run_blocks.items()},
        "skipped": skipped,
        "variants": [v.name for v in variants],
    }
    return Built(variants, report, params)


# ---- the dose ceiling (stage step 2) -----------------------------------------------------------------

def measure_ceiling(backend, lens, params: dict[int, LayerParams], prompts: list[str], k: int,
                    doses: list[float]) -> dict:
    """Measured on run A (no edit): `ceiling` = mean ‖Δ_ref‖ (top-k reference erase) over every prompt
    position and edited block; `size[α]` = mean ‖δ_α‖ = α · mean |u_Jᵀh − m_J| over the same positions,
    at the blocks where u_J is defined (None if it is defined nowhere)."""
    blocks = list(params)
    ref, gap, gap_d, gap_e = [], [], [], []
    for i in range(0, len(prompts), BATCH):
        for h in backend.residuals(prompts[i : i + BATCH], blocks, positions="all"):  # [L, T, d] each
            for j, b in enumerate(blocks):
                p, x = params[b], h[j].float()
                ref.append(reference_delta(x, lens, p.lens_layer, k).norm(dim=-1).cpu())
                x = x.cpu()
                if p.u_J is not None:
                    gap.append((x @ p.u_J - p.m_J).abs())
                if p.u_nonJ is not None:
                    gap_d.append((x @ p.u_nonJ - p.m_nonJ).abs())
                gap_e.append((x @ p.Q_E - p.m_E).norm(dim=-1))

    def mean(parts):
        return float(torch.cat(parts).mean()) if parts else None

    size_1 = mean(gap)
    size = {a: None if size_1 is None else a * size_1 for a in doses}
    size_run = {f"{run}@{_dose_key(a)}": s for a, s in size.items() for run in "BC"}
    size_run |= {"D": mean(gap_d), "E": mean(gap_e)}  # review S3: ‖δ‖ of every run (spec 06 story 15)
    return {"ceiling": float(torch.cat(ref).mean()), "size": size, "size_run": size_run}


def d_control(size_run: dict[str, float | None]) -> dict:
    """Which random erases D is compared with: E's (RE) if D's mean size is within 10% of E's, else its
    own (RD). Decided from sizes on unedited runs, before any edited behaviour (researcher, 2026-12-26)."""
    d, e = size_run.get("D"), size_run.get("E")
    if d is None or not e:
        return {"ratio": None, "control": None, "range": list(D_REUSES_RE)}
    lo, hi = D_REUSES_RE
    ratio = d / e
    return {"ratio": ratio, "control": "RE" if lo - 1e-9 <= ratio <= hi + 1e-9 else "RD", "range": [lo, hi]}


def ceiling_rule(sizes: dict[float, float | None], ceiling: float) -> dict:
    """A dose runs only if size_α < ceiling; α = 1 always runs (flagged when it is above)."""
    kept = [a for a in sorted(sizes) if a == 1.0 or (sizes[a] is not None and sizes[a] < ceiling)]
    above_1 = sizes.get(1.0) is not None and sizes[1.0] >= ceiling
    return {"kept": kept, "dropped": [a for a in sorted(sizes) if a not in kept], "alpha_1_above_ceiling": above_1}


# ---- the fluency gate (stage step 3) -----------------------------------------------------------------

class FluencyFailed(RuntimeError):
    """A base variant (B@1, C@1, D, E, RD or RE) writes broken text. `result` holds the gate's numbers so the
    stage can write its report before stopping."""

    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result


FLUENCY_PROMPT = "Write a short paragraph about {topic}."


def fluency_prompts(backend, n: int) -> list[str]:
    """The first `n` reviewed `neutral_topics`, as chat prompts."""
    from vibecheck.datasets.static_sets import load_static

    topics = [r["topic"] for r in load_static("neutral_topics")]
    if n > len(topics):
        raise ValueError(f"h3.n_fluency_prompts = {n} > {len(topics)} neutral topics")
    return [backend.build_prompt([{"role": "user", "content": FLUENCY_PROMPT.format(topic=t)}]) for t in topics[:n]]


def fluency_scores(backend, variants: list[Variant], prompts: list[str], n_tokens: int) -> dict:
    """Greedy `n_tokens` per prompt under each variant, scored by the UNEDITED model: mean over prompts
    of the per-token mean log-prob. Empty outputs can't be scored: counted in `n_empty`; a variant
    with only empty outputs scores None (it then fails the gate)."""
    means, empty, outputs = {}, {}, {}
    for v in variants:
        texts = []
        for i in range(0, len(prompts), BATCH):
            texts += backend.generate(prompts[i : i + BATCH], edit=v.edit, max_new_tokens=n_tokens)
        scored = [(p, t) for p, t in zip(prompts, texts, strict=True) if t]
        lp = backend.token_logprobs([p for p, _ in scored], [t for _, t in scored]) if scored else torch.zeros(0)
        means[v.name] = float(lp.mean()) if scored else None
        empty[v.name] = len(prompts) - len(scored)
        outputs[v.name] = texts
    return {"mean_logprob": means, "n_empty": empty, "outputs": outputs}


def fluency_gate(variants: list[Variant], means: dict[str, float | None],
                 max_drop: float) -> tuple[list[Variant], dict]:
    """A variant fails if its mean log-prob is more than `max_drop` nats/token below run A's (or it
    wrote only empty outputs: mean None). A failing extra dose (α > 1) drops that dose for B and all
    its C; a failing base variant raises FluencyFailed."""
    base = means["A"]
    if base is None:
        raise FluencyFailed("run A wrote only empty fluency outputs: nothing to compare against",
                            {"max_drop": max_drop, "drop": {}, "failed": ["A"], "dropped_doses": []})
    drop = {v.name: None if means[v.name] is None else base - means[v.name] for v in variants}
    failed = [v for v in variants if drop[v.name] is None or drop[v.name] > max_drop]
    result = {"max_drop": max_drop, "drop": drop, "failed": [v.name for v in failed],
              "dropped_doses": sorted({v.dose for v in failed if v.extra_dose})}
    fatal = [v.name for v in failed if not v.extra_dose]
    if fatal:
        raise FluencyFailed(f"fluency gate failed for base variant(s) {fatal}: log-prob drop vs A > {max_drop} "
                            "nats/token", result)
    kept = [v for v in variants if v.dose not in result["dropped_doses"]]
    return kept, result


# ---- the entry point for the h3 stage (T09) ----------------------------------------------------------

def _dose_key(a: float) -> str:
    return f"{a:g}"


def prepare(backend, lens, config, store, ablate_layers=None, runs=None) -> tuple[list[Variant], dict]:
    """Stage steps 1–3: build every variant from `h2/split` + config, apply the dose ceiling, run the
    fluency gate. Returns the variants to run (A first) and the report part for `h3/report.json`.

    `runs` (later check, spec 07): only these runs next to A, at dose 1. Raises FluencyFailed when a base
    variant fails; its `.report` is this report so far."""
    from vibecheck.datasets.manifest import load_set

    cfg = config["h3"]
    split = store.load_tensors("h2", "split")
    neutral = [r["text"] for r in load_set(store, "neutral")]
    desk = load_set(store, "desk_chats")[: cfg["ceiling_sample"]]
    if backend is None or lens is None:
        raise ValueError("H3 erases need a Backend and a Lens")

    variants, report, params = build(backend, lens, config, split, neutral, ablate_layers)
    doses = check_doses(cfg["doses"])

    measured = measure_ceiling(backend, lens, params, [backend.build_prompt(r["messages"]) for r in desk],
                               cfg["ceiling_topk"], doses)
    rule = ceiling_rule(measured["size"], measured["ceiling"])
    report["ceiling"] = {"ceiling": measured["ceiling"],
                         "size": {_dose_key(a): s for a, s in measured["size"].items()},
                         "size_run": measured["size_run"],
                         "kept": rule["kept"], "dropped": rule["dropped"],
                         "alpha_1_above_ceiling": rule["alpha_1_above_ceiling"],
                         "sample": len(desk), "topk": cfg["ceiling_topk"]}
    report["d_control"] = d_control(measured["size_run"])
    variants = [v for v in variants if (v.dose is None or v.dose in rule["kept"])
                and (v.run != "RD" or report["d_control"]["control"] == "RD")]
    if runs is not None:
        variants = [v for v in variants if v.run == "A" or (v.run in runs and v.dose in (None, 1.0))]

    prompts = fluency_prompts(backend, cfg["n_fluency_prompts"])
    scores = fluency_scores(backend, variants, prompts, cfg["fluency_tokens"])
    info = {"n_prompts": len(prompts), "n_tokens": cfg["fluency_tokens"], **scores}
    try:
        variants, gate = fluency_gate(variants, scores["mean_logprob"], cfg["max_fluency_drop"])
    except FluencyFailed as e:
        report["fluency"] = info | e.result
        report["variants"] = []
        e.report = report
        raise
    report["fluency"] = info | gate
    report["variants"] = [v.name for v in variants]
    return variants, report
