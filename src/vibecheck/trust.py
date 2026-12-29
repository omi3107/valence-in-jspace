"""Can runs B (word part) and D (non-word part) be trusted? (spec 05, researcher 2026-12-29)

Three checks that only set a label ("normal" / "low"): no run, grade or erase layer depends on them.
1. Later layers: after erasing at the ablate layers, how many valence words does the lens still read in
   the band layers after them? B should lower them, D should not, each against random erases of its size.
2. Stability: is the split the same when v is built from two halves of the stories?
3. Lens gate: did the lens read well enough at the erased layers in the pilot (`band.erase_score`)?
Run E erases v itself and uses no lens direction, so it gets no label.
"""

from __future__ import annotations

import numpy as np
import torch

from vibecheck import h1, hooks, stats, word_filter
from vibecheck.activations import text_residuals

# Fixed before any split or erase on the 27B (judgement, not from a paper); echoed in the report.
MIN_DROP_B = 0.50     # B must remove at least this share of the valence-word signal
MAX_DROP_D = 0.25     # D may remove at most this share
MIN_GAP_D = 0.10      # D fails only if it removes clearly more than random erases, by at least this much
MIN_DROP_E = 0.50     # below this even the whole erase leaves the words: the check can't tell
MIN_COS = 0.80        # split stability, mean over the erased layers
MIN_LENS_SCORE = 0.50 # pilot P5 score, mean over the erased layers
N_PER_SIDE = 30       # emotional texts of each sign
N_NEUTRAL = 60
CONSTANTS = {"min_drop_B": MIN_DROP_B, "max_drop_D": MAX_DROP_D, "min_gap_D": MIN_GAP_D,
             "min_drop_E": MIN_DROP_E, "min_cos": MIN_COS,
             "min_lens_score": MIN_LENS_SCORE, "n_per_side": N_PER_SIDE, "n_neutral": N_NEUTRAL}

NO_LATER_LAYER = "can't tell: no band layer comes after the erased ones, so there is nowhere to look"
NO_SIGNAL = ("can't tell: without any erase, emotional texts don't clearly show more good/bad words than neutral "
             "ones in the later layers, so there is nothing an erase could remove")
REBUILT = ("can't tell: even erasing the whole valence signal (E) lowers the good/bad words by less than "
           f"{MIN_DROP_E:.0%}; later layers can rebuild them from the text itself, so words that stay after B "
           "say nothing about the split")


# ---- check 1: later layers ----------------------------------------------------------------------------

def hit_share(logits: torch.Tensor, token_ids: list[int], topk: int) -> float:
    """Share of positions [T, V] where any of `token_ids` is in the top k (ties count for the word)."""
    if not token_ids:
        return 0.0
    x = logits.float()
    best = x[:, token_ids].max(-1).values
    return float(((x > best[:, None]).sum(-1) < topk).float().mean())


def later_layers(shares: dict, d_control: str | None, n_bootstrap: int, seed: int) -> dict:
    """`shares` {run: (share per emotional text, share per neutral text)}, texts in the same order in every
    run (C, RD, RE already averaged over their random directions). Signal = emotional mean - neutral mean.
    CIs: 95%, texts resampled, the same draw for every run (paired)."""
    s = {k: (np.asarray(a, float), np.asarray(b, float)) for k, (a, b) in shares.items()}
    signal = {k: float(a.mean() - b.mean()) for k, (a, b) in s.items()}
    rng = np.random.default_rng(seed)
    n_e, n_n = (len(x) for x in s["A"])
    ie, ib = rng.integers(0, n_e, (n_bootstrap, n_e)), rng.integers(0, n_n, (n_bootstrap, n_n))
    draws = {k: a[ie].mean(1) - b[ib].mean(1) for k, (a, b) in s.items()}
    ci_a = stats.percentile_ci(draws["A"], 0.95)
    base = signal["A"]
    drop = {k: None if base <= 0 else 1 - v / base for k, v in signal.items() if k != "A"}
    out = {"signal": signal, "signal_A_ci95": list(ci_a), "drop": drop}

    cant = NO_SIGNAL if ci_a[0] <= 0 else REBUILT if drop["E"] < MIN_DROP_E else None
    out["cant_tell"] = cant
    if cant:
        return out | {"B": {"passed": None, "reason": cant}, "D": {"passed": None, "reason": cant}}

    def extra(run, control):
        """CI of how much more signal `run` removes than its random erases."""
        return stats.percentile_ci(draws[control] - draws[run], 0.95)

    def missing(run, control):
        gone = [x for x in (run, control) if x is None or x not in s]
        return {"passed": None, "reason": f"can't tell: run {run} or its random erases were not run"} if gone else None

    b = missing("B", "C")
    if b is None:
        lo, hi = extra("B", "C")
        why = (f"B removes {drop['B']:.0%} of the good/bad words, less than {MIN_DROP_B:.0%}" if drop["B"] < MIN_DROP_B
               else "B doesn't remove clearly more than random erases of the same size" if lo <= 0 else None)
        b = {"passed": why is None, "reason": why, "control": "C", "more_than_random_ci95": [lo, hi]}
    d = missing("D", d_control)
    if d is None:
        lo, hi = extra("D", d_control)
        gap = drop["D"] - drop[d_control]
        numbers = f"D removes {drop['D']:.0%} of the good/bad words, random erases of the same size {drop[d_control]:.0%}"
        if lo > 0 and gap >= MIN_GAP_D - 1e-9:
            passed, why = False, f"{numbers}: clearly more, by at least {100 * MIN_GAP_D:.0f} points"
        elif drop["D"] > MAX_DROP_D:
            passed, why = None, (f"can't tell: {numbers}. The words drop after any erase of that size, so this doesn't "
                                 "show that the split leaked")
        else:
            passed, why = True, None
        d = {"passed": passed, "reason": why, "control": d_control, "gap": gap, "more_than_random_ci95": [lo, hi]}
    return out | {"B": b, "D": d}


def pick_texts(heldout: list[dict], neutral: list[dict], seed: int) -> tuple[list[str], list[str]]:
    """Up to N_PER_SIDE emotional texts of each sign and N_NEUTRAL neutral ones, drawn by seed."""
    rng = np.random.default_rng(seed)

    def draw(rows, n):
        return [rows[i]["text"] for i in sorted(rng.permutation(len(rows))[:n])]

    signs = sorted({int(r["label"]) for r in heldout})
    emotional = [t for sign in signs for t in draw([r for r in heldout if int(r["label"]) == sign], N_PER_SIDE)]
    return emotional, draw(neutral, N_NEUTRAL)


def measure(backend, lens, variants, layers: list[int], blocks: dict[int, int], texts: list[str], skip: int,
            word_ids: list[int], mask: torch.Tensor, topk: int) -> dict[str, np.ndarray]:
    """{run: hit share per text}, mean over `layers`; a run's random directions are averaged."""
    read = sorted(set(blocks.values()))
    rows = [read.index(blocks[layer]) for layer in layers]
    per_run: dict[str, list] = {}
    for v in variants:
        got = []
        for h, span in text_residuals(backend, texts, read, skip, edit=v.edit):
            got.append(np.mean([hit_share(word_filter.words_only(
                lens.readout(h[row, span.start : span.end], layer), mask), word_ids, topk)
                for row, layer in zip(rows, layers, strict=True)]))
        per_run.setdefault(v.run, []).append(got)
    return {run: np.mean(np.asarray(x, float), axis=0) for run, x in per_run.items()}


# ---- check 2: stability ---------------------------------------------------------------------------------

def story_halves(emotions: list[str], seed: int) -> tuple[list[int], list[int]] | None:
    """Two disjoint halves of the stories, split within each emotion. None if an emotion has one story."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for name in sorted(set(emotions)):
        idx = [i for i, e in enumerate(emotions) if e == name]
        if len(idx) < 2:
            return None
        order = [idx[k] for k in rng.permutation(len(idx))]
        a += order[: len(idx) // 2]
        b += order[len(idx) // 2 :]
    return sorted(a), sorted(b)


def cosine(x: torch.Tensor | None, y: torch.Tensor | None) -> float | None:
    """Cosine of two unit vectors; None when either is undefined."""
    return None if x is None or y is None else float(torch.dot(x.float(), y.float()))


def stability(per_layer: dict | None, erased: list[int]) -> dict:
    """`per_layer` {lens layer: {"v", "u_J", "u_nonJ": cosine between halves or None}} (h2 report)."""
    out = {}
    for key in ("v", "u_J", "u_nonJ"):
        if not per_layer:
            out[key] = {"mean": None, "passed": None}
            continue
        xs = [per_layer[str(layer)][key] for layer in erased]
        mean = None if any(x is None for x in xs) else float(np.mean(xs))
        out[key] = {"mean": mean, "passed": mean is not None and mean >= MIN_COS - 1e-9}
    return out


# ---- check 3 and the label ------------------------------------------------------------------------------

def lens_gate(score: float | None) -> dict:
    return {"score": score, "passed": None if score is None else bool(score >= MIN_LENS_SCORE)}


def labels(later: dict, stable: dict, gate: dict) -> dict:
    """"normal" only if all three checks pass; a miss or "can't tell" gives "low", with every reason."""
    out = {}
    for run, key, part in (("B", "u_J", "word part"), ("D", "u_nonJ", "non-word part")):
        why = [] if later[run]["passed"] else [later[run]["reason"]]
        if not stable[key]["passed"]:
            m = stable[key]["mean"]
            why.append(f"the {part} could not be compared between two halves of the stories" if m is None else
                       f"the {part} differs between two halves of the stories (cosine {m:.2f} < {MIN_COS:.2f})")
        if not gate["passed"]:
            why.append("the pilot's lens score at the erased layers is not in the config (band.erase_score)"
                       if gate["score"] is None else
                       f"the lens reads too little at the erased layers ({gate['score']:.0%} < {MIN_LENS_SCORE:.0%})")
        out[run] = {"trust": "low" if why else "normal", "reasons": why}
    return out


# ---- the h3 stage calls this ------------------------------------------------------------------------------

def run(backend, lens, config, store, variants, prepared: dict, stage: str = "h3", erase_score: float | None = None,
        past_band: bool = False) -> dict:
    """All three checks, for `h3/report.json` -> `trust`. `prepared` = the report part of erases.prepare.
    Saved as `<stage>/trust.json` and reused when the stage resumes with the same variants. `erase_score`:
    default `band.erase_score`. `past_band` (later check): with no band layer left after the erased ones,
    also read the lens layers past the band; report only, never part of a label."""
    from vibecheck import h2
    from vibecheck.datasets.manifest import load_set

    used = [v.name for v in variants]
    if store.path(stage, "trust.json").exists():
        saved = store.load_json(stage, "trust")
        if saved["variants"] == used:
            return saved
    seed = config["run"]["seed"]
    edited = prepared["layers"].values()
    erased = sorted({x["lens_layer"] for x in edited})
    all_blocks = hooks.residual_blocks(h1.band_layers(config), hooks.hook_of(config))
    layers = [layer for layer, b in all_blocks.items() if b > max(x["block"] for x in edited)]
    control = prepared["d_control"]["control"]

    emotional, neutral = pick_texts(load_set(store, "heldout_generated") + load_set(store, "heldout_ai_only"),
                                    load_set(store, "neutral"), seed)

    def read_at(read_layers, read_blocks):
        ids, _ = h2.single_token_ids(backend.tokenizer, [r["word"] for r in load_set(store, "valence_tokens")])
        mask = word_filter.non_word_mask(backend.tokenizer, backend.unembedding().shape[0])
        word_filter.require_visible(ids, mask)
        wanted = {"A", "D", "E", control}
        chosen = [v for v in variants if v.run in wanted or (v.run in ("B", "C") and v.dose == 1.0)]
        got = measure(backend, lens, chosen, read_layers, read_blocks,
                      emotional + neutral, config["h1"]["skip_tokens"], ids, mask, config["h2"]["topk"])
        return later_layers({k: (x[: len(emotional)], x[len(emotional) :]) for k, x in got.items()}, control,
                             config["analysis"]["n_bootstrap"], seed)

    past = None
    if layers:
        later = read_at(layers, {layer: all_blocks[layer] for layer in layers})
    else:
        if past_band:
            extra = [layer for layer in lens.layers if layer > max(all_blocks)]
            past = {"layers": extra, "note": "outside the picked band: report only, no label",
                    "later_layers": read_at(extra, hooks.residual_blocks(extra, hooks.hook_of(config))) if extra else None}
        later = {"cant_tell": NO_LATER_LAYER} | {k: {"passed": None, "reason": NO_LATER_LAYER} for k in "BD"}
    stable = stability(store.load_json("h2", "report").get("stability"), erased)
    gate = lens_gate(config["band"].get("erase_score") if erase_score is None else erase_score)
    result = {"variants": used, "erased_lens_layers": erased, "read_layers": layers, "constants": CONSTANTS,
              "n_texts": {"emotional": len(emotional), "neutral": len(neutral)},
              "later_layers": later, "stability": stable, "lens_gate": gate, "labels": labels(later, stable, gate)}
    if past is not None:
        result["past_band"] = past
    store.save_json(stage, "trust", result)
    return result
