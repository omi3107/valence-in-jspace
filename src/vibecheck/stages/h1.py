"""Stage `h1` (spec 03): valence direction per band layer (emotions-paper method), control direction,
and the pre-registered held-out test at `h1.read_layer`.

Writes `h1/directions.safetensors` (`valence/<l>`, `control/<l>`, `emotion_vectors/<l>`) and `h1/report.json`.
"""

from __future__ import annotations

import torch

from vibecheck import h1, h2
from vibecheck.config import require_frozen
from vibecheck.datasets.manifest import load_set

BATCH = 8  # prompts per forward pass; any value gives the same numbers (Backend batching is exact)
PARALLEL_WARN = 0.5


def _activations(backend, texts: list[str], blocks: list[int], skip: int) -> tuple[torch.Tensor, int]:
    """[n, L, d] story-token means of each text fed as one user message; also the count of short texts."""
    out, n_short = [], 0
    for i in range(0, len(texts), BATCH):
        chunk = texts[i : i + BATCH]
        prompts = [backend.build_prompt([{"role": "user", "content": t}], add_generation_prompt=False) for t in chunk]
        spans = [h1.story_span(backend.tokenizer, p, t, skip) for p, t in zip(prompts, chunk, strict=True)]
        n_short += sum(s.short for s in spans)
        hs = backend.residuals(prompts, blocks, positions="all")
        out += [h1.span_mean(h, s).cpu() for h, s in zip(hs, spans, strict=True)]
    return torch.stack(out), n_short


def run(backend, lens, config, store) -> None:
    require_frozen(config)
    emotions = load_set(store, "emotions")
    stories = load_set(store, "stories")
    heldout = load_set(store, "heldout_generated") + load_set(store, "heldout_ai_only")
    pairs = load_set(store, "formal_pairs")
    if backend is None:
        raise ValueError("the h1 stage needs a Backend (it reads residuals)")
    cfg = config["h1"]
    layers = h1.band_layers(config)
    hook = h2.hook_of(config)  # same convention as the pilot and h2
    blocks = [h2.residual_blocks(layers, hook)[layer] for layer in layers]  # block whose output each lens layer reads
    read_idx = layers.index(cfg["read_layer"])
    skip = cfg["skip_tokens"]

    names = [e["name"] for e in emotions]
    signs = [int(e["valence_sign"]) for e in emotions]
    unknown = {s["emotion"] for s in stories} - set(names)
    if unknown:
        raise ValueError(f"stories with emotions not in the emotions set: {sorted(unknown)}")

    a_story, short_story = _activations(backend, [s["text"] for s in stories], blocks, skip)
    a_held, short_held = _activations(backend, [r["text"] for r in heldout], blocks, skip)
    a_formal, short_f = _activations(backend, [p["formal"] for p in pairs], blocks, skip)
    a_casual, short_c = _activations(backend, [p["casual"] for p in pairs], blocks, skip)

    story_emotion = [s["emotion"] for s in stories]
    means = []
    for name in names:
        idx = [i for i, e in enumerate(story_emotion) if e == name]
        assert idx, f"emotion {name!r} has no kept stories"
        means.append(a_story[idx].mean(0))
    means = torch.stack(means)  # [k, L, d]

    tensors, per_layer, warnings, valence = {}, {}, [], {}
    for i, layer in enumerate(layers):
        E = h1.emotion_vectors(means[:, i])
        val = h1.valence_direction(E, signs)
        c = h1.control_direction(a_formal[:, i], a_casual[:, i])
        cos = float(torch.dot(val.v, c))
        parallel = abs(cos) > PARALLEL_WARN
        if parallel:
            warnings.append(f"layer {layer}: |cos(v, control)| = {abs(cos):.2f} > {PARALLEL_WARN}; "
                            "H2's valence-vs-control comparison is weak here")
        tensors[f"valence/{layer}"] = val.v
        tensors[f"control/{layer}"] = c
        tensors[f"emotion_vectors/{layer}"] = E.float().contiguous()
        valence[layer] = val
        per_layer[str(layer)] = {"explained_variance": val.explained_variance, "sign_corr": val.sign_corr,
                                 "cos_valence_control": cos, "valence_control_parallel": parallel}

    read = cfg["read_layer"]
    v = valence[read].v
    story_labels = [signs[names.index(e)] for e in story_emotion]
    held_labels = [int(r["label"]) for r in heldout]
    result = h1.held_out_test(a_story[:, read_idx] @ v, story_labels, a_held[:, read_idx] @ v, held_labels,
                              n_bootstrap=config["analysis"]["n_bootstrap"], seed=config["run"]["seed"])

    groups: dict[str, list[int]] = {}
    for j, row in enumerate(heldout):
        groups.setdefault(row["set"], []).append(j)
        if "format" in row:
            groups.setdefault(f"format:{row['format']}", []).append(j)
    subsets = {name: {"accuracy": sum(result.correct[j] for j in idx) / len(idx), "n": len(idx)}
               for name, idx in groups.items()}

    n_short = {"stories": short_story, "heldout": short_held, "formal_pairs": short_f + short_c}
    if any(n_short.values()):
        warnings.append(f"texts shorter than skip_tokens = {skip} (all their tokens used): {n_short}")

    rule = {"min_accuracy": cfg["probe_min_accuracy"], "ci_low_above": 0.5, "min_sign_corr": cfg["min_sign_corr"]}
    store.save_tensors("h1", "directions", tensors)
    store.save_json("h1", "report", {
        "band_layers": layers,
        "hook": hook,
        "residual_blocks": dict(zip(map(str, layers), blocks, strict=True)),
        "read_layer": read,
        "skip_tokens": skip,
        "emotions": [{"name": n, "valence_sign": s} for n, s in zip(names, signs, strict=True)],
        "n_stories": len(stories),
        "n_short": n_short,
        "layers": per_layer,
        "test": {
            "layer": read,
            "threshold": result.threshold,
            "accuracy": result.accuracy,
            "ci95": list(result.ci95),
            "n": len(heldout),
            "subsets": subsets,
            "rule": rule,
            "passed": h1.passes(result.accuracy, result.ci95[0], valence[read].sign_corr,
                                min_accuracy=rule["min_accuracy"], min_sign_corr=rule["min_sign_corr"]),
        },
        "warnings": warnings,
    })
