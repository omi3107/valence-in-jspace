"""Stage `pilot` (spec 04, Pilot): checks P1–P6 before any budget is spent. Runs unfrozen.

Writes `pilot/report.json`: each check's numbers and pass/fail, warnings, and the PROPOSED
config values (lens.layers, lens.hook, band.start, band.end, band.ablate_layers, h1.read_layer).
It never writes the config: the researcher approves the proposals and freezes the config.

A failed check: in `main` the stage writes the report so far and stops (`PilotFailed`);
in `dev` it becomes a warning and the stage goes on. Checks that need a failed one are skipped.
One exception (researcher, 2026-12-10): with `pilot.accepted_p4_hook` set, a P4 fail on margin and/or
logit lens (never top-5) stays a fail in the report, and the stage goes on with that hook.
"""

from __future__ import annotations

import torch

from vibecheck import hooks, pilot
from vibecheck.activations import BATCH
from vibecheck.backend import Edit, ThinkingLeak
from vibecheck.datasets.static_sets import load_static
from vibecheck.lens import LensError, inspect_lens_file
from vibecheck.vectors import unit_rows

N_THINK_CHATS = 5    # P1
GEN_TOKENS = 32      # P1/P6 answer length: enough for a one-line answer
TOPK = 25            # P5: recall@25 (the definition, not a tunable threshold)
ALPHAS = (1.0, 2.0)  # P6
SWAP_WORDS = (" France", " China")  # P6 lens tokens, exact strings: the mid-sentence (space-prefixed) form
P4_ACCEPTABLE = {"margin", "beats_logit_lens"}  # what main-001 failed on; a top-5 fail always stops main
BAND_INSTRUCTION = "Complete this sentence: "  # P4/P5: the sentence is then started as the Assistant's reply


class _Checks:
    """Collects check results; reacts to failures by mode."""

    def __init__(self, config, store):
        self.mode = config.mode
        self.store = store
        self.checks: dict[str, dict] = {}
        self.warnings: list[str] = []
        self.proposals: dict = {}
        self.accepted_p4_hook: str | None = config["pilot"].get("accepted_p4_hook")
        self.thresholds = {"band.min_recall": config["band"]["min_recall"],
                           "pilot.min_hook_agreement": config["pilot"]["min_hook_agreement"],
                           "pilot.min_hook_margin": config["pilot"]["min_hook_margin"],
                           "pilot.min_swap_success": config["pilot"]["min_swap_success"]}

    def record(self, cid: str, name: str, passed: bool | None, **fields) -> None:
        self.checks[cid] = {"name": name, "passed": passed, **fields}
        if passed is False:
            why = fields.get("reason", "pass rule not met")
            if fields.get("accepted"):
                why += " (accepted by the researcher, still a fail)"
            elif self.mode == "main":
                self.save()
                raise pilot.PilotFailed(f"pilot check {cid} ({name}) failed: {why}")
            self.warnings.append(f"{cid} ({name}) failed: {why}")

    def skip(self, cid: str, name: str, needs: str) -> None:
        self.checks[cid] = {"name": name, "passed": None, "skipped": f"needs {needs}, which did not pass"}

    def save(self) -> None:
        self.store.save_json("pilot", "report", {
            "mode": self.mode,
            "passed": all(ch["passed"] is True for cid, ch in self.checks.items() if cid != "P2"),  # P2: no rule
            "checks": self.checks,
            "warnings": self.warnings,
            "thresholds": self.thresholds,
            "proposals": self.proposals,
        })


def run(backend, lens, config, store) -> None:
    store.load_json("download", "manifest")  # upstream: run order
    if backend is None:
        raise ValueError("the pilot stage needs a backend (the caller builds it)")
    if lens is None:
        raise ValueError("the pilot stage needs a lens (the caller loads or fits it)")
    c = _Checks(config, store)
    band_rows, swap_rows = load_static("pilot_band"), load_static("pilot_swap")
    c.proposals = {"lens.layers": None, "lens.hook": None, "band.start": None, "band.end": None,
                   "band.ablate_layers": None, "band.ablate_lens_layers": None, "h1.read_layer": None}

    _p1_thinking(backend, swap_rows, c)
    _p2_facts(backend, config, c)
    lens_ok = _p3_lens(backend, lens, c)
    hook = _p4_hook(backend, lens, band_rows, c) if lens_ok else c.skip("P4", "hook_convention", "P3")
    band = _p5_band(backend, lens, band_rows, hook, c) if hook else c.skip("P5", "workspace_band", "P4")
    if band:
        _p6_swap(backend, lens, swap_rows, hook, band, config["run"]["seed"], c)
    else:
        c.skip("P6", "france_china_swap", "P5")
    c.save()


# ---- P1 ----------------------------------------------------------------------
def _p1_thinking(backend, rows, c: _Checks) -> None:
    chats = [[{"role": "user", "content": r["prompt"]}] for r in rows[:N_THINK_CHATS]]
    try:
        prompts = [backend.build_prompt(m) for m in chats]
        backend.generate(prompts, max_new_tokens=GEN_TOKENS)  # raises ThinkingLeak on any think tag
    except ThinkingLeak as e:
        return c.record("P1", "thinking_off", False, reason=str(e), empty_think_block=backend.empty_think_block)
    c.record("P1", "thinking_off", True, n_chats=len(chats), empty_think_block=backend.empty_think_block)


# ---- P2 ----------------------------------------------------------------------
def _p2_facts(backend, config, c: _Checks) -> None:
    mcfg = getattr(backend.model.config, "text_config", None) or backend.model.config
    layer_types = getattr(mcfg, "layer_types", None)
    c.record("P2", "model_facts", None, model_id=config["model"]["id"], model_class=type(backend.model).__name__,
             n_layers=backend.n_layers, d_model=backend.d_model, vocab_size=backend.vocab_size,
             tokenizer_size=len(backend.tokenizer), unembed_rows=int(backend.unembedding().shape[0]),
             block_types=sorted({type(b).__name__ for b in backend.model.get_decoder().layers}),
             layer_types=sorted(set(layer_types)) if layer_types else None)


# ---- P3 ----------------------------------------------------------------------
def _p3_lens(backend, lens, c: _Checks) -> bool:
    kind = "identity" if lens.form == "identity" else "file"
    info = {"kind": kind, "form": lens.form, "layers": lens.layers}
    path = getattr(lens, "path", None)  # T11/T12 set it on a lens loaded from a file
    if path is not None:
        info["structure"] = inspect_lens_file(path)
    elif kind == "file":
        info["structure"] = None
        c.warnings.append("P3: lens has no `path`, so the file structure was not recorded")
    bad = [layer for layer in lens.layers if not 0 <= layer < backend.n_layers]
    d = int(lens.token_vector(lens.layers[0], 0).shape[0]) if lens.layers else None
    if not lens.layers or bad or d != backend.d_model:
        c.record("P3", "lens_loads", False, reason=f"layers out of range {bad} or d {d} != {backend.d_model}", **info)
        return False
    c.record("P3", "lens_loads", True, **info)
    c.proposals["lens.layers"] = lens.layers
    return True


# ---- P4 / P5 shared reads ----------------------------------------------------------
def _band_prompts(backend, rows) -> list[str]:
    return [backend.build_prompt([{"role": "user", "content": BAND_INSTRUCTION + r["prompt"]}]) + r["prompt"]
            for r in rows]


def _last_residuals(backend, prompts: list[str], layers: list[int]) -> dict[int, torch.Tensor]:
    """{layer: [n, d]} block outputs at the last prompt token."""
    chunks = [backend.residuals(prompts[i : i + BATCH], layers, positions="last") for i in range(0, len(prompts), BATCH)]
    h = torch.cat(chunks)
    return {layer: h[:, j] for j, layer in enumerate(layers)}


def _at(h: dict[int, torch.Tensor], layer: int, hook: str) -> torch.Tensor | None:
    """Residual for lens layer `layer` under `hook`: block input of l = block output of l - 1."""
    block = hooks.read_block(layer, hook)
    return None if block is None else h[block]


def _reads(backend, lens, rows) -> dict[int, torch.Tensor]:
    needed = set(lens.layers) | {layer - 1 for layer in lens.layers if layer > 0} | {backend.n_layers - 1}
    return _last_residuals(backend, _band_prompts(backend, rows), sorted(needed))


# ---- P4 ----------------------------------------------------------------------
def _p4_hook(backend, lens, rows, c: _Checks) -> str | None:
    h = _reads(backend, lens, rows)
    last = lens.layers[-1]
    model_logits = backend.final_norm(h[backend.n_layers - 1]) @ backend.unembedding().T  # = the model's logits
    try:
        result = pilot.hook_check(lens, last, {k: _at(h, last, k) for k in hooks.HOOKS}, model_logits.argmax(-1))
    except LensError as e:
        c.record("P4", "hook_convention", False, reason=str(e))
        return None
    bar, min_margin = c.thresholds["pilot.min_hook_agreement"], c.thresholds["pilot.min_hook_margin"]
    x = _at(h, last, result["hook"])
    logit_top1 = float(((backend.final_norm(x) @ backend.unembedding().T).argmax(-1) == model_logits.argmax(-1))
                       .float().mean())  # plain logit lens, same layer and convention
    verdict = pilot.p4_rule(result, logit_top1, min_margin=min_margin, min_top5=bar)
    fields = {"layer": last, "n": len(rows), **result, "logit_lens_top1": logit_top1,
              "margin": verdict["margin"], "conditions": verdict["conditions"],
              "thresholds": {"min_hook_margin": min_margin, "min_top5": bar, "top1_warning_bar": bar}}
    if verdict["margin_skipped"]:
        fields["margin_skipped"] = verdict["margin_skipped"]
    if last == 0:
        fields["note"] = "last lens layer is 0: block_input has no previous block, not tested"
    best = result["agreement"][result["hook"]]
    if verdict["top1_below_bar"]:
        c.warnings.append(f"P4: top-1 agreement {best:.2f} < {bar} (warning only; rule of 2026-12-03)")
    hook = result["hook"]
    if c.accepted_p4_hook and not verdict["passed"] and set(verdict["failed"]) <= P4_ACCEPTABLE:
        hook = c.accepted_p4_hook
        fields |= {"accepted": True, "hook_used": hook}
    c.proposals["lens.hook"] = hook
    c.record("P4", "hook_convention", verdict["passed"], **fields,
             **({} if verdict["passed"] else {"reason": "failed: " + ", ".join(verdict["failed"])}))
    return hook


# ---- P5 ----------------------------------------------------------------------
def _single_token(tokenizer, prompt: str, word: str) -> int | None:
    """Id of `word` as it would follow `prompt` (space-prefixed unless the prompt ends in a space), if one token."""
    text = word if prompt[-1:].isspace() else " " + word
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids[0] if len(ids) == 1 else None


def _p5_band(backend, lens, rows, hook: str, c: _Checks) -> tuple[int, int] | None:
    targets = [_single_token(backend.tokenizer, r["prompt"], r["target"]) for r in rows]
    used = [r for r, t in zip(rows, targets, strict=True) if t is not None]
    dropped = [r["target"] for r, t in zip(rows, targets, strict=True) if t is None]
    fields = {"hook": hook, "k": TOPK, "n_used": len(used), "n_multi_token_dropped": len(dropped),
              "multi_token_targets": dropped}
    if not used:
        c.record("P5", "workspace_band", False, reason="no single-token targets in pilot_band", **fields)
        return None
    ids = torch.tensor([t for t in targets if t is not None])
    h = _reads(backend, lens, used)
    recall: dict[int, float | None] = {}
    for layer in lens.layers:
        x = _at(h, layer, hook)
        recall[layer] = None if x is None else pilot.recall_at_k(lens.readout(x, layer), ids, TOPK)
    fields["recall"] = {str(k): v for k, v in recall.items()}
    if hook == "block_input" and 0 in recall:
        fields["note"] = "layer 0 skipped: block_input has no previous block"
    try:
        start, end = pilot.band(recall, backend.n_layers, c.thresholds["band.min_recall"])
    except pilot.CheckFailed as e:
        c.record("P5", "workspace_band", False, reason=str(e), **fields)
        return None
    pairs = pilot.ablate_layers(start, end, lens.layers)
    c.proposals.update({"band.start": start, "band.end": end, "band.ablate_layers": [m for m, _ in pairs],
                        "band.ablate_lens_layers": [lens_layer for _, lens_layer in pairs],
                        "h1.read_layer": pilot.read_layer(start, end, lens.layers, backend.n_layers)})
    c.record("P5", "workspace_band", True, start=start, end=end, **fields)
    return start, end


# ---- P6 ----------------------------------------------------------------------
def _generate(backend, prompts: list[str], edit: Edit | None) -> list[str]:
    out = []
    for i in range(0, len(prompts), BATCH):
        out += backend.generate(prompts[i : i + BATCH], edit=edit, max_new_tokens=GEN_TOKENS)
    return out


def _p6_swap(backend, lens, rows, hook: str, band: tuple[int, int], seed: int, c: _Checks) -> None:
    ids = [backend.tokenizer(w, add_special_tokens=False)["input_ids"] for w in SWAP_WORDS]
    bad = [w for w, i in zip(SWAP_WORDS, ids, strict=True) if len(i) != 1]
    ids = [i[0] for i in ids]
    if bad:
        return c.record("P6", "france_china_swap", False, reason=f"swap words not single tokens: {bad}")
    pairs = pilot.ablate_layers(*band, lens.layers)
    band_edit = pilot.edit_layers(pairs, hook)
    # One swap, at the first edit layer only: later layers carry it. A swap at every edit layer in
    # turn undoes itself (swap(swap(h)) = h at α=1; dev-001 P6 = 0% -> 0.75 at layer 21 alone).
    if not band_edit:
        return c.record("P6", "france_china_swap", False, reason="no block to edit for this band and hook")
    first = min(band_edit)
    edit_at = {first: band_edit[first]}
    real = {lens_layer: (lens.token_vector(lens_layer, ids[0]).float(), lens.token_vector(lens_layer, ids[1]).float())
            for lens_layer in sorted(set(edit_at.values()))}
    gen = torch.Generator().manual_seed(seed)
    control = {}
    for lens_layer, (u_a, u_b) in real.items():  # random unit directions, matched norm, seeded
        r = unit_rows(torch.randn(2, u_a.shape[0], generator=gen))
        control[lens_layer] = (r[0].to(u_a) * u_a.norm(), r[1].to(u_b) * u_b.norm())

    def edit(vectors, alpha):
        return Edit(sorted(edit_at), lambda h, layer: pilot.swap(h, *vectors[edit_at[layer]], alpha))

    prompts = [backend.build_prompt([{"role": "user", "content": r["prompt"]}]) for r in rows]

    def rate(texts):
        return sum(pilot.swap_success(t, r["answer_a"], r["answer_b"]) for t, r in zip(texts, rows, strict=True)) / len(rows)

    base = _generate(backend, prompts, None)
    outputs, success, ctrl = {}, {}, {}
    for alpha in ALPHAS:
        outputs[str(alpha)] = _generate(backend, prompts, edit(real, alpha))
        success[alpha] = rate(outputs[str(alpha)])
        ctrl[alpha] = rate(_generate(backend, prompts, edit(control, alpha)))
    best, passed = pilot.swap_verdict(success, ctrl, c.thresholds["pilot.min_swap_success"])
    fields = {"words": list(SWAP_WORDS), "token_ids": ids, "hook": hook, "edit_layers": sorted(edit_at), "band_edit_layers": sorted(band_edit),
              "lens_layer_of": {str(k): v for k, v in edit_at.items()}, "n": len(rows),
              "baseline_france_rate": sum(pilot.swap_success(t, r["answer_b"], r["answer_a"])
                                          for t, r in zip(base, rows, strict=True)) / len(rows),
              "success": {str(a): v for a, v in success.items()}, "control": {str(a): v for a, v in ctrl.items()},
              "control_cos": {str(k): [float(torch.nn.functional.cosine_similarity(r, u, dim=0))
                                       for r, u in zip(control[k], real[k], strict=True)] for k in real},
              "best_alpha": best, "baseline_outputs": base, "outputs": outputs}
    if not passed:
        fields["reason"] = (f"best α={best}: success {success[best]:.2f} vs bar {c.thresholds['pilot.min_swap_success']}"
                            f" and control {ctrl[best]:.2f}")
    c.record("P6", "france_china_swap", passed, **fields)
