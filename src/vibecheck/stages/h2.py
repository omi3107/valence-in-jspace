"""Stage `h2` (spec 04, H2): is valence on the whiteboard (J-space)?

Per band layer: gradient-pursuit split of v (and of the control direction and a null of random
neutral-difference directions) into a J-part p and a non-J part q (H2a); per-prompt valence-token
hits in the lens top-k, emotional vs. neutral texts, against control tokens on formal texts (H2b).
Graded strong / partial / against at `h1.read_layer`.

Writes `h2/split.safetensors` (`u_J/<l>`, `u_nonJ/<l>` unit float32, omitted when undefined; `p/<l>`,
`q/<l>`) and `h2/report.json`.
"""

from __future__ import annotations

import numpy as np
import torch

from vibecheck import h1, h2, hooks, trust, word_filter
from vibecheck.activations import text_residuals
from vibecheck.config import require_frozen
from vibecheck.datasets.manifest import load_set
from vibecheck.vectors import unit_rows


def _tails(lens, layers) -> tuple[str, ...]:
    """H2b variants. The comparison lens (ADR 0001) is reported when it has every band layer; never graded."""
    has = lens.compare is not None and set(layers) <= set(lens.compare.layers)
    return ("", "_unfiltered", "_compare_lens") if has else ("", "_unfiltered")


def _read(backend, lens, texts, layers, blocks, skip, word_ids, mask):
    """Each text as one user message, its own tokens from `skip` on (h1 span rule).

    Returns span-mean activations [n, L, d] (cpu), best ranks {set: [[rank per layer] per text]}
    among words (`mask` = hidden tokens) and, as `<set>_unfiltered`, among all tokens, and with a comparison
    lens as `<set>_compare_lens` (words only; layers that lens has),
    span lengths (tokens read) and the count of texts shorter than `skip`.
    """
    read_blocks = sorted(set(blocks.values()))
    tails = _tails(lens, layers)
    acts, ranks, lengths, n_short = [], {f"{k}{tail}": [] for k in word_ids for tail in tails}, [], 0
    rows = [read_blocks.index(blocks[layer]) for layer in layers]
    for h, s in text_residuals(backend, texts, read_blocks, skip):
        n_short += s.short
        acts.append(h1.span_mean(h, s)[rows].cpu())
        per_layer = [h[row, s.start : s.end] for row in rows]  # [T', d] each
        logits = [lens.readout(x, layer) for x, layer in zip(per_layer, layers, strict=True)]
        words = [word_filter.words_only(lg, mask) for lg in logits]
        tables_of = {"": words, "_unfiltered": logits}
        if "_compare_lens" in tails:
            tables_of["_compare_lens"] = [word_filter.words_only(lens.compare.readout(x, layer), mask)
                                          for x, layer in zip(per_layer, layers, strict=True)]
        for name, ids in word_ids.items():
            for tail, tables in tables_of.items():
                ranks[f"{name}{tail}"].append([h2.best_rank(lg, (0, lg.shape[0]), ids) for lg in tables])
        lengths.append(s.end - s.start)
    return torch.stack(acts), ranks, lengths, n_short


def _split_info(s: h2.Split, tokenizer, valence_ids) -> dict:
    return {"r2": s.r2, "ids": s.ids, "tokens": [tokenizer.decode([i]) for i in s.ids], "coefs": s.coefs,
            "valence_token_mass": h2.token_mass(s.ids, s.coefs, valence_ids), "flags": s.flags}


def _lift(ranks_a, ranks_b, j, topk, n_bootstrap, seed, names) -> dict:
    hits_a = [h2.is_hit(r[j], topk) for r in ranks_a]
    hits_b = [h2.is_hit(r[j], topk) for r in ranks_b]
    lift, lo, hi = h2.lift_ci(hits_a, hits_b, n_bootstrap, seed)
    return {f"hit_rate_{names[0]}": sum(hits_a) / len(hits_a), f"hit_rate_{names[1]}": sum(hits_b) / len(hits_b),
            "lift": lift, "ci95": [lo, hi]}


def run(backend, lens, config, store) -> None:
    require_frozen(config)
    emotional = load_set(store, "heldout_generated") + load_set(store, "heldout_ai_only")
    neutral = load_set(store, "neutral")
    formal = load_set(store, "formal_pairs")
    valence_words = [r["word"] for r in load_set(store, "valence_tokens")]
    control_words = [r["word"] for r in load_set(store, "control_tokens")]
    directions = store.load_tensors("h1", "directions")
    if backend is None or lens is None:
        raise ValueError("the h2 stage needs a Backend and a Lens")
    cfg = config["h2"]
    hook = hooks.hook_of(config)
    layers = h1.band_layers(config)
    blocks = hooks.residual_blocks(layers, hook)
    read = config["h1"]["read_layer"]
    skip = config["h1"]["skip_tokens"]
    seed, n_boot = config["run"]["seed"], config["analysis"]["n_bootstrap"]
    tok = backend.tokenizer

    val_ids, val_skipped = h2.single_token_ids(tok, valence_words)
    ctrl_ids, ctrl_skipped = h2.single_token_ids(tok, control_words)
    word_ids = {"valence": val_ids, "control": ctrl_ids}
    mask = word_filter.non_word_mask(tok, backend.unembedding().shape[0])
    word_filter.require_visible(val_ids + ctrl_ids, mask)
    warnings = []
    if not val_ids:
        warnings.append("no valence word has a single-token form: H2b valence hits are all 0")
    if not ctrl_ids:
        warnings.append("no control word has a single-token form: H2b control hits are all 0")

    groups = {"emotional": [r["text"] for r in emotional], "neutral": [r["text"] for r in neutral],
              "formal": [r["formal"] for r in formal]}
    reads = {g: _read(backend, lens, texts, layers, blocks, skip, word_ids, mask) for g, texts in groups.items()}
    if lens.compare is not None and "_compare_lens" not in _tails(lens, layers):
        warnings.append("the comparison lens lacks a band layer: H2b not reported with it")
    n_short = {g: reads[g][3] for g in groups}
    if any(n_short.values()):
        warnings.append(f"texts shorter than skip_tokens = {skip} (all their tokens used): {n_short}")
    neutral_acts = reads["neutral"][0]

    tensors, per_layer, stability = {}, {}, {}
    for j, layer in enumerate(layers):
        atoms = unit_rows(lens.vectors(layer))  # [V, d] float32, one layer at a time
        dev = atoms.device
        v = h2.split(directions[f"valence/{layer}"].to(dev), atoms, cfg["k_max"], cfg["tol"])
        c = h2.split(directions[f"control/{layer}"].to(dev), atoms, cfg["k_max"], cfg["tol"])
        null = h2.null_directions(neutral_acts[:, j], cfg["n_random_null"], seed)
        null_r2 = [h2.split(x.to(dev), atoms, cfg["k_max"], cfg["tol"]).r2 for x in null]
        if f"valence_half1/{layer}" in directions:  # split stability (spec 05): v from two halves of the stories
            a, b = (h2.split(directions[f"valence_half{k}/{layer}"].to(dev), atoms, cfg["k_max"], cfg["tol"])
                    for k in (1, 2))
            stability[str(layer)] = {"v": trust.cosine(directions[f"valence_half1/{layer}"], directions[f"valence_half2/{layer}"]),
                                     "u_J": trust.cosine(a.u_J, b.u_J), "u_nonJ": trust.cosine(a.u_nonJ, b.u_nonJ)}
        del atoms
        if v.u_J is not None:
            tensors[f"u_J/{layer}"] = v.u_J.cpu()
        if v.u_nonJ is not None:
            tensors[f"u_nonJ/{layer}"] = v.u_nonJ.cpu()
        tensors[f"p/{layer}"] = v.p.cpu().contiguous()
        tensors[f"q/{layer}"] = v.q.cpu().contiguous()
        per_layer[str(layer)] = {
            "residual_block": blocks[layer],
            "valence": _split_info(v, tok, val_ids),
            "control": _split_info(c, tok, val_ids),
            "null": {"r2": null_r2, "p95": float(np.percentile(null_r2, 95)), "seed": seed},
            "h2b": {f"{name}{tail}": _lift(reads[group][1][f"{name}{tail}"], reads["neutral"][1][f"{name}{tail}"], j,
                                           cfg["topk"], n_boot, seed, (group, "neutral"))
                    for name, group in (("valence", "emotional"), ("control", "formal"))
                    for tail in _tails(lens, layers)},  # graded on the filtered numbers
        }

    at = per_layer[str(read)]
    lift = at["h2b"]["valence"]
    grading = {"layer": read, "r2_valence": at["valence"]["r2"], "r2_control": at["control"]["r2"],
               "lift": lift["lift"], "ci95": lift["ci95"],
               **h2.grade(at["valence"]["r2"], at["null"]["r2"], at["control"]["r2"], lift["lift"],
                          tuple(lift["ci95"]))}

    def token_set(ids, skipped):
        return {"ids": ids, "tokens": [tok.decode([i]) for i in ids], "skipped_multi_token": skipped}

    store.save_tensors("h2", "split", tensors)
    store.save_json("h2", "report", {
        "band_layers": layers,
        "n_filtered_tokens": int(mask.sum()),
        "read_layer": read,
        "hook": hook,
        "skip_tokens": skip,
        "settings": {k: cfg[k] for k in ("k_max", "tol", "n_random_null", "topk")} | {"n_bootstrap": n_boot},
        "token_sets": {"valence": token_set(val_ids, val_skipped), "control": token_set(ctrl_ids, ctrl_skipped)},
        "n_texts": {g: len(t) for g, t in groups.items()},
        "mean_text_tokens": {g: sum(reads[g][2]) / len(reads[g][2]) for g in groups},
        "n_short": n_short,
        "layers": per_layer,
        "stability": stability or None,
        "grading": grading,
        "warnings": warnings,
    })
