"""Dev-only diagnostics for failed pilot checks (T11). Writes `pilot_diag/report.json`.

Report only: no pass rule, no threshold, never a finding. Reads the pilot report for the hook,
the P4 layer and the P6 edit layers, so it runs after `pilot`, on the same model and lens.

- P4: top-1 / top-5 agreement with the model's next token, J-lens vs plain logit lens (J = I),
  at the same layer and hook as P4. Similar numbers -> the 0.8 bar is about the model, not the lens.
- P6: per edit layer, cos(u_France, u_China); cos(u_France, its final-norm-weighted version
  J^T (γ ⊙ W_U[t])); and the swap coefficients c = pinv([u_a u_b]) h of the states the swap edits
  (last prompt token, and the largest |c_France| over any prompt token).
"""

from __future__ import annotations

import torch


from vibecheck.datasets.static_sets import load_static
from vibecheck.lens import Lens
from vibecheck.stages import pilot as stage

TOPK = 5


def swap_coefficients(h: torch.Tensor, u_a: torch.Tensor, u_b: torch.Tensor) -> dict[str, torch.Tensor]:
    """h [n, d] -> c_a, c_b [n] (same maths as pilot.swap) and span_share = |V c| / |h|."""
    V = torch.stack([u_a, u_b], dim=1).float()
    h = h.float()
    c = h @ torch.linalg.pinv(V).T
    return {"c_a": c[:, 0], "c_b": c[:, 1], "span_share": (c @ V.T).norm(dim=-1) / h.norm(dim=-1)}


def _agreement(lens, layer: int, h: torch.Tensor, top1: torch.Tensor) -> dict[str, float]:
    logits = lens.readout(h, layer).cpu()
    top1 = top1.cpu()
    return {"top1": float((logits.argmax(-1) == top1).float().mean()),
            f"top{TOPK}": float((logits.topk(TOPK, -1).indices == top1[:, None]).any(-1).float().mean())}


def _p4(backend, lens, report) -> dict:
    p4 = report["checks"]["P4"]
    layer, hook = p4["layer"], p4["hook"]
    h = stage._reads(backend, lens, load_static("pilot_band"))
    top1 = (backend.final_norm(h[backend.n_layers - 1]) @ backend.unembedding().T).argmax(-1)
    x = stage._at(h, layer, hook)
    logit_lens = Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    return {"layer": layer, "hook": hook, "n": int(x.shape[0]),
            "lens": _agreement(lens, layer, x, top1), "logit_lens": _agreement(logit_lens, layer, x, top1)}


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0))


def _p6(backend, lens, report) -> dict:
    p6 = report["checks"]["P6"]
    ids = p6["token_ids"]
    gamma = backend.model.get_decoder().norm.weight.detach().float().to(backend.unembedding().device)
    rows = load_static("pilot_swap")
    prompts = [backend.build_prompt([{"role": "user", "content": r["prompt"]}]) for r in rows]
    blocks = sorted(int(b) for b in p6["lens_layer_of"])
    per_prompt = backend.residuals(prompts, blocks, positions="all")  # [n_blocks, n_tokens, d] each
    out = {}
    for j, block in enumerate(blocks):
        lens_layer = p6["lens_layer_of"][str(block)]
        u_a, u_b = (lens.token_vector(lens_layer, i).float() for i in ids)
        J = lens._jacobian(lens_layer)
        w = backend.unembedding()[ids[0]] * gamma
        u_a_gamma = w if J is None else w @ J.float()
        last = swap_coefficients(torch.stack([h[j, -1] for h in per_prompt]), u_a, u_b)
        every = [swap_coefficients(h[j], u_a, u_b)["c_a"].abs().max() for h in per_prompt]
        out[str(block)] = {
            "lens_layer": lens_layer,
            "cos_a_b": _cos(u_a, u_b),
            "cos_a_with_norm_weight": _cos(u_a, u_a_gamma),
            "c_a_last": float(last["c_a"].mean()), "c_b_last": float(last["c_b"].mean()),
            "span_share_last": float(last["span_share"].mean()),
            "max_abs_c_a_any_token": float(torch.stack(every).max()),
        }
    return {"words": p6["words"], "n": len(rows), "layers": out}


def pilot_diagnostics(backend, lens, config, store) -> dict:
    if config.mode != "dev":
        raise ValueError("pilot diagnostics are dev-only (they are not part of the pre-registered pilot)")
    report = store.load_json("pilot", "report")
    result = {"mode": "dev", "note": "diagnostic only; not a pilot check, not a finding",
              "P4": _p4(backend, lens, report), "P6": _p6(backend, lens, report)}
    store.save_json("pilot_diag", "report", result)
    return result





def single_layer_swap(backend, lens, config, store) -> dict:
    """P6 re-run with the swap at ONE edit layer at a time (the pilot swaps at every edit layer in
    turn, and swap(swap(h)) = h). Same prompts, α values, success rule and seeded control as P6."""
    from vibecheck.backend import Edit
    from vibecheck.vectors import unit_rows

    if config.mode != "dev":
        raise ValueError("pilot diagnostics are dev-only (they are not part of the pre-registered pilot)")
    p6 = store.load_json("pilot", "report")["checks"]["P6"]
    rows = stage.load_static("pilot_swap")
    prompts = [backend.build_prompt([{"role": "user", "content": r["prompt"]}]) for r in rows]

    def rate(texts):
        return sum(stage.pilot.swap_success(t, r["answer_a"], r["answer_b"]) for t, r in zip(texts, rows, strict=True)) / len(rows)

    gen = torch.Generator().manual_seed(config["run"]["seed"])
    layers = {}
    for block in sorted(int(b) for b in p6["lens_layer_of"]):
        lens_layer = p6["lens_layer_of"][str(block)]
        u_a, u_b = (lens.token_vector(lens_layer, i).float() for i in p6["token_ids"])
        r = unit_rows(torch.randn(2, u_a.shape[0], generator=gen))
        c_a, c_b = r[0].to(u_a) * u_a.norm(), r[1].to(u_b) * u_b.norm()
        success, control, outputs = {}, {}, {}
        for alpha in stage.ALPHAS:
            def real(h, _layer, a=alpha):
                return stage.pilot.swap(h, u_a, u_b, a)

            def ctrl(h, _layer, a=alpha):
                return stage.pilot.swap(h, c_a, c_b, a)

            outputs[str(alpha)] = stage._generate(backend, prompts, Edit([block], real))
            success[str(alpha)] = rate(outputs[str(alpha)])
            control[str(alpha)] = rate(stage._generate(backend, prompts, Edit([block], ctrl)))
        layers[str(block)] = {"lens_layer": lens_layer, "success": success, "control": control, "outputs": outputs}
    result = {"mode": "dev", "note": "diagnostic only; not a pilot check, not a finding",
              "all_layers_success": p6["success"], "layers": layers}
    store.save_json("pilot_diag", "single_layer_swap", result)
    return result
