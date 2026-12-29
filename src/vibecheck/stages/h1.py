"""Stage `h1` (spec 03): valence direction per band layer (emotions-paper method), control direction,
and the pre-registered held-out test at `h1.read_layer`.

Writes `h1/directions.safetensors` (`valence/<l>`, `control/<l>`, `emotion_vectors/<l>`) and `h1/report.json`.
"""

from __future__ import annotations

import torch

from vibecheck import h1, hooks, trust
from vibecheck.activations import text_means
from vibecheck.config import require_frozen
from vibecheck.datasets.manifest import load_set

PARALLEL_WARN = 0.5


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
    hook = hooks.hook_of(config)  # same convention as the pilot and h2
    blocks = [hooks.residual_blocks(layers, hook)[layer] for layer in layers]  # block whose output each lens layer reads
    skip = cfg["skip_tokens"]

    names = [e["name"] for e in emotions]
    signs = [int(e["valence_sign"]) for e in emotions]
    unknown = {s["emotion"] for s in stories} - set(names)
    if unknown:
        raise ValueError(f"stories with emotions not in the emotions set: {sorted(unknown)}")

    a_story, short_story = text_means(backend, [s["text"] for s in stories], blocks, skip)
    a_held, short_held = text_means(backend, [r["text"] for r in heldout], blocks, skip)
    a_formal, short_f = text_means(backend, [p["formal"] for p in pairs], blocks, skip)
    a_casual, short_c = text_means(backend, [p["casual"] for p in pairs], blocks, skip)

    story_emotion = [s["emotion"] for s in stories]

    def emotion_means(keep) -> torch.Tensor:  # [k, L, d]
        out = []
        for name in names:
            idx = [i for i in keep if story_emotion[i] == name]
            assert idx, f"emotion {name!r} has no kept stories"
            out.append(a_story[idx].mean(0))
        return torch.stack(out)

    means = emotion_means(range(len(story_emotion)))
    halves = trust.story_halves(story_emotion, config["run"]["seed"])  # split stability (spec 05), read by h2
    half_means = [emotion_means(half) for half in halves or ()]

    tensors, per_layer, warnings, valence = {}, {}, [], {}
    if halves is None:
        warnings.append("an emotion has a single story: split stability can't be checked")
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
        for k, m in enumerate(half_means, start=1):
            tensors[f"valence_half{k}/{layer}"] = h1.valence_direction(h1.emotion_vectors(m[:, i]), signs).v
        tensors[f"emotion_vectors/{layer}"] = E.float().contiguous()
        valence[layer] = val
        per_layer[str(layer)] = {"explained_variance": val.explained_variance, "sign_corr": val.sign_corr,
                                 "cos_valence_control": cos, "valence_control_parallel": parallel}

    read = cfg["read_layer"]
    story_labels = [signs[names.index(e)] for e in story_emotion]
    held_labels = [int(r["label"]) for r in heldout]
    rule = {"min_accuracy": cfg["probe_min_accuracy"], "ci_low_above": 0.5, "min_sign_corr": cfg["min_sign_corr"]}

    def test_at(layer: int):
        i, v = layers.index(layer), valence[layer].v
        r = h1.held_out_test(a_story[:, i] @ v, story_labels, a_held[:, i] @ v, held_labels,
                             n_bootstrap=config["analysis"]["n_bootstrap"], seed=config["run"]["seed"])
        return r, h1.passes(r.accuracy, r.ci95[0], valence[layer].sign_corr,
                            min_accuracy=rule["min_accuracy"], min_sign_corr=rule["min_sign_corr"])

    result, passed = test_at(read)
    later_test = None
    if "later" in config:  # same test at the later check's layer (spec 07); not graded
        at = config["later"]["read_layer"]
        r, ok = test_at(at)
        later_test = {"layer": at, "threshold": r.threshold, "accuracy": r.accuracy, "ci95": list(r.ci95),
                      "sign_corr": valence[at].sign_corr, "n": len(heldout), "rule": rule, "passed": ok}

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
            "passed": passed,
        },
        "later_test": later_test,
        "warnings": warnings,
    })
