"""Stage `pilot` (spec 04, Pilot): checks P1–P6 (and P5b) before any budget is spent. Runs unfrozen.

Writes `pilot/report.json`: each check's numbers and pass/fail, warnings, and the PROPOSED
config values (lens.layers, lens.hook, band.start, band.end, band.ablate_layers, h1.read_layer).
It never writes the config: the researcher approves the proposals and freezes the config.
Prompts (researcher, 2026-12-26/28): P4 uses `pilot_facts`; P5 picks the band with `pilot_feelings` and
`pilot_two_step`, by lens fit only; P5b checks the picked layers once on the `pilot_fresh_*` prompts. Only the bold word (`target`) at the last word of the prompt decides a hit.

A failed check: in `main` the stage writes the report so far and stops (`PilotFailed`);
in `dev` it becomes a warning and the stage goes on. Checks that need a failed one are skipped.
One exception (researcher, 2026-12-10): with `pilot.accepted_p4_hook` set, a P4 fail on margin and/or
logit lens (never top-5) stays a fail in the report, and the stage goes on with that hook.
"""

from __future__ import annotations

from collections import Counter

import torch

from vibecheck import hooks, pilot, word_filter
from vibecheck.activations import BATCH
from vibecheck.backend import Edit, ThinkingLeak
from vibecheck.datasets.static_sets import load_static
from vibecheck.lens import LensError, inspect_lens_file
from vibecheck.vectors import unit_rows

N_THINK_CHATS = 5    # P1
GEN_TOKENS = 32      # P1/P6 answer length: enough for a one-line answer
OWN_TOKENS = 20      # P5: length of the model's own answer; only its first sentence counts (reported only)
TOPK = 25            # P5: recall@25 (the definition, not a tunable threshold)
ALPHAS = (1.0, 2.0)  # P6
SWAP_WORDS = (" France", " China")  # P6 lens tokens, exact strings: the mid-sentence (space-prefixed) form
P4_ACCEPTABLE = {"margin", "beats_logit_lens"}  # what main-001 failed on; a top-5 fail always stops main
BAND_SETS = ("feelings", "two_step")  # P5: static sets pilot_<name>; the score is their mean
FRESH_FAIL = "the picked layers did not hold up on new prompts: lens-based results are exploratory; no new pick"
# P4/P5/P5b: the sentence is then started as the Assistant's reply. Without "plain text" the next token is mostly "**".
BAND_INSTRUCTION = "Complete this sentence in plain text, without bold or other formatting: "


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
                           "band.min_layers": config["band"].get("min_layers", pilot.MIN_LAYERS),
                           "band.min_recall_each": config["band"].get("min_recall_each", pilot.MIN_RECALL_EACH),
                           "band.fallback": config["band"].get("fallback"),
                           "pilot.min_hook_agreement": config["pilot"]["min_hook_agreement"],
                           "pilot.min_hook_margin": config["pilot"]["min_hook_margin"],
                           "pilot.min_swap_success": config["pilot"]["min_swap_success"]}

    def record(self, cid: str, name: str, passed: bool | None, **fields) -> None:
        self.checks[cid] = {"name": name, "passed": passed, **fields}
        if passed is False:
            why = fields.get("reason", "pass rule not met")
            if fields.get("accepted"):
                why += " (accepted by the researcher, still a fail)" if cid != "P5b" else " (does not stop the pilot)"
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
    fact_rows, swap_rows = load_static("pilot_facts"), load_static("pilot_swap")
    band_rows = {name: load_static(f"pilot_{name}") for name in BAND_SETS}
    fresh_rows = {name: load_static(f"pilot_fresh_{name}") for name in BAND_SETS}
    c.proposals = {"lens.layers": None, "lens.hook": None, "band.start": None, "band.end": None,
                   "band.ablate_layers": None, "band.ablate_lens_layers": None, "band.erase_score": None, "h1.read_layer": None}

    _p1_thinking(backend, swap_rows, c)
    _p2_facts(backend, config, c)
    lens_ok = _p3_lens(backend, lens, c)
    hook = _p4_hook(backend, lens, fact_rows, c) if lens_ok else c.skip("P4", "hook_convention", "P3")
    band = _p5_band(backend, lens, band_rows, hook, c) if hook else c.skip("P5", "workspace_band", "P4")
    if band:
        _p5b_fresh(backend, lens, fresh_rows, hook, band, c)
        _p6_swap(backend, lens, swap_rows, hook, band, config["run"]["seed"], c)
    else:
        c.skip("P5b", "fresh_check", "P5")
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
        info["file"] = str(path)
    elif kind == "file":
        info["structure"] = None
        c.warnings.append("P3: lens has no `path`, so the file structure was not recorded")
    info["compare_lens"] = None if lens.compare is None else {
        "file": str(lens.compare.path), "form": lens.compare.form, "layers": lens.compare.layers}
    bad = [layer for layer in lens.layers if not 0 <= layer < backend.n_layers]
    d = int(lens.token_vector(lens.layers[0], 0).shape[0]) if lens.layers else None
    if not lens.layers or bad or d != backend.d_model:
        c.record("P3", "lens_loads", False, reason=f"layers out of range {bad} or d {d} != {backend.d_model}", **info)
        return False
    c.record("P3", "lens_loads", True, **info)
    c.proposals["lens.layers"] = lens.layers
    return True


# ---- P4 / P5 shared reads ----------------------------------------------------------
def _band_prompts(backend, rows, fmt: str = "chat") -> list[str]:
    if fmt == "plain":
        return [r["prompt"] for r in rows]
    return [backend.build_prompt([{"role": "user", "content": BAND_INSTRUCTION + r["prompt"]}]) + r["prompt"]
            for r in rows]


def _last_residuals(backend, prompts: list[str], layers: list[int], spans=None) -> dict[int, torch.Tensor]:
    """{layer: [n, d]} block outputs at the last prompt token, or at `spans` (one (start, end) per prompt)."""
    chunks = [backend.residuals(prompts[i : i + BATCH], layers, positions=spans[i : i + BATCH] if spans else "last")
              for i in range(0, len(prompts), BATCH)]
    h = torch.cat(chunks)
    return {layer: h[:, j] for j, layer in enumerate(layers)}


def _at(h: dict[int, torch.Tensor], layer: int, hook: str) -> torch.Tensor | None:
    """Residual for lens layer `layer` under `hook`: block input of l = block output of l - 1."""
    block = hooks.read_block(layer, hook)
    return None if block is None else h[block]


def _reads(backend, lens, rows, fmt: str = "chat", at_clue_end: bool = False) -> dict[int, torch.Tensor]:
    """Residuals every layer of the lens and of its comparison lens needs: both read the same states."""
    layers = {*lens.layers, *(lens.compare.layers if lens.compare else ())}
    needed = layers | {layer - 1 for layer in layers if layer > 0} | {backend.n_layers - 1}
    prompts = _band_prompts(backend, rows, fmt)
    return _last_residuals(backend, prompts, sorted(needed), _clue_spans(backend, rows, prompts) if at_clue_end else None)


def _clue_spans(backend, rows, prompts: list[str]) -> list[tuple[int, int]]:
    """(start, end) of the one token where each row's clue ends, in the sentence that starts the reply."""
    spans = []
    for row, text in zip(rows, prompts, strict=True):
        cut = text.rindex(row["clue_end"]) + len(row["clue_end"])
        head, full = (backend.tokenizer(t, add_special_tokens=False)["input_ids"] for t in (text[:cut], text))
        if full[: len(head)] != head:
            raise ValueError(f"the clue does not end on a token border: {row['prompt']!r}")
        spans.append((len(head) - 1, len(head)))
    return spans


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
    compare = None
    if lens.compare is not None:  # reported only
        last_c = lens.compare.layers[-1]
        compare = {"layer": last_c, **pilot.hook_check(lens.compare, last_c, {k: _at(h, last_c, k) for k in hooks.HOOKS},
                                                       model_logits.argmax(-1))}
    verdict = pilot.p4_rule(result, logit_top1, min_margin=min_margin, min_top5=bar)
    fields = {"layer": last, "n": len(rows), **result, "logit_lens_top1": logit_top1,
              "compare_lens": compare,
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


def _rivals(rows, ids: list[int], tokenizer) -> list[list[int]] | None:
    """Per row: the looked-for tokens of the other rows of its kind, or the row's own `rivals` list if the set has
    one (fresh sets: fixed beforehand). None for a set without kinds."""
    if not all("kind" in r for r in rows):
        return None
    if all("rivals" in r for r in rows):
        out = [[_single_token(tokenizer, r["prompt"], w) for w in r["rivals"]] for r in rows]
        bad = sorted({w for r, tokens in zip(rows, out, strict=True) for w, t in zip(r["rivals"], tokens) if t is None})
        if bad:
            raise ValueError(f"rivals that are not one token: {bad}")
        return out
    return [[t for o, t in zip(rows, ids, strict=True) if o["kind"] == r["kind"] and t != own]
            for r, own in zip(rows, ids, strict=True)]


def _wrong_words(rows, ids: list[int], rivals) -> list[list[int]]:
    """Per row, words that would be wrong there: its rivals; for feelings the looked-for words of the other side."""
    if rivals is not None:
        return rivals
    side = [r.get("valence") for r in rows]
    return [sorted({t for t, s in zip(ids, side, strict=True) if t != own and (mine is None or s != mine)})
            for own, mine in zip(ids, side, strict=True)]


def _own_answers(backend, rows) -> list[str]:
    """How the unedited model itself goes on after each chat prompt."""
    prompts = _band_prompts(backend, rows)
    return [text for i in range(0, len(prompts), BATCH)
            for text in backend.generate(prompts[i : i + BATCH], max_new_tokens=OWN_TOKENS)]


def _answered(answers: list[str], rows) -> list[bool]:
    """Per row: the first sentence of the model's own answer names a right word. `accepts` (feelings: other word
    forms and other fitting feelings, fixed beforehand) is used here only, never for the lens."""
    return [pilot.has_word(pilot.first_sentence(text).replace("’", "'"),
                           r.get("answers") or [r["target"], *r.get("also", []), *r.get("accepts", [])])
            for text, r in zip(answers, rows, strict=True)]


def _counted_wrong(answers: list[str], rows) -> list[dict]:
    """The answers `_answered` marks wrong, to be read by a person."""
    return [{"prompt": r["prompt"], "answer": text}
            for text, r, ok in zip(answers, rows, _answered(answers, rows), strict=True) if not ok]


def _lens_fit(backend, lens, h, rows, ids: torch.Tensor, rivals, hook: str, mask: torch.Tensor,
              layers: list[int] | None = None):
    """Scores every lens layer, or only `layers`. h = `_reads` of the rows. (by_layer, hit, rank). by_layer, per lens layer: recall@25 of the target for the lens and the plain logit
    lens, and the lens median rank, all ranked among words only (`mask` = hidden tokens). A hit may have at most
    one rival above it; `*_beats_all_rivals` = none, `*_no_rivals` = top-25 alone, `*_unfiltered` = ranked over
    every token, `*_any_listed` = top-25 alone for the target or any listed synonym, `*_wrong_word` = how often
    a wrong word is in the top 25 (the higher, the easier the test).
    hit / rank = {layer: per-prompt lens hits [n] / target ranks [n]} (None where the layer has no value)."""
    names = ("jlens", "logit_lens", "median_rank", "jlens_unfiltered", "logit_lens_unfiltered",
             "jlens_no_rivals", "logit_lens_no_rivals", "jlens_any_listed", "jlens_beats_all_rivals",
             "jlens_wrong_word", "logit_lens_wrong_word")
    out: dict[str, dict[int, float | None]] = {name: {} for name in names}
    hit: dict[int, torch.Tensor | None] = {}
    rank: dict[int, torch.Tensor | None] = {}
    also = [[t for w in r.get("also", []) if (t := _single_token(backend.tokenizer, r["prompt"], w)) is not None]
            for r in rows]
    wrong = _wrong_words(rows, ids.tolist(), rivals)
    for layer in lens.layers if layers is None else layers:
        x = _at(h, layer, hook)
        if x is None:
            for values in (*out.values(), hit, rank):
                values[layer] = None
            continue
        for name, raw in (("jlens", lens.readout(x, layer)),
                          ("logit_lens", backend.final_norm(x) @ backend.unembedding().T)):
            logits = word_filter.words_only(raw, mask)
            got = pilot.hits(logits, ids, TOPK, rivals)
            out[name][layer] = _share(got)
            out[f"{name}_no_rivals"][layer] = pilot.recall_at_k(logits, ids, TOPK)
            out[f"{name}_unfiltered"][layer] = _share(pilot.hits(raw, ids, TOPK, rivals))
            out[f"{name}_wrong_word"][layer] = pilot.wrong_word_rate(logits, TOPK, wrong)
            if name == "jlens":
                out["jlens_beats_all_rivals"][layer] = _share(pilot.hits(logits, ids, TOPK, rivals, max_above=0))
                hit[layer], rank[layer] = got, pilot.ranks(logits, ids)
                out["median_rank"][layer] = pilot.median_rank(logits, ids)
                top = logits.topk(TOPK, dim=-1).indices.tolist()
                out["jlens_any_listed"][layer] = sum(
                    bool({int(t), *a} & set(best)) for t, a, best in zip(ids, also, top, strict=True)) / len(rows)
    return out, hit, rank


def _share(hit: torch.Tensor, rows: list[bool] | None = None) -> float | None:
    """Share of hits, over all prompts or only those marked in `rows` (None if there are none)."""
    if rows is not None:
        hit = hit[torch.tensor(rows, dtype=torch.bool)]
    return float(hit.float().mean()) if len(hit) else None


def _extra_reports(backend, lens, rows, ids, rivals, hit, rank, hook: str, mask) -> dict:
    """Reported next to the score, never used to pick (researcher, 2026-12-28): the score per kind, on the
    prompts the model itself answers right, without the answers that start with a filler word ("very"), and
    read where the clue ends instead of at the last word."""
    def per_layer(keep: list[bool]):
        return {str(k): None if v is None else _share(v, keep) for k, v in hit.items()}

    answers = _own_answers(backend, rows)
    right = _answered(answers, rows)
    lead = [pilot.lead_in(text) for text in answers]
    out = {"own_answers": answers, "n_answered": sum(right),
           "counted_wrong": _counted_wrong(answers, rows), "recall_answered": per_layer(right),
           "lead_ins": dict(Counter(w for w in lead if w)), "recall_no_lead_in": per_layer([w is None for w in lead]),
           "ranks": {str(k): None if v is None else v.tolist() for k, v in rank.items()}}
    if rivals is not None:
        kinds = dict.fromkeys(r["kind"] for r in rows)
        out["rivals"] = {kind: [r["target"] for r in rows if r["kind"] == kind] for kind in kinds}
        out["recall_by_kind"] = {kind: per_layer([r["kind"] == kind for r in rows]) for kind in kinds}
    if all("clue_end" in r for r in rows):
        h = _reads(backend, lens, rows, at_clue_end=True)
        out["recall_clue_end"] = {}
        for layer in lens.layers:
            x = _at(h, layer, hook)
            out["recall_clue_end"][str(layer)] = None if x is None else _share(
                pilot.hits(word_filter.words_only(lens.readout(x, layer), mask), ids, TOPK, rivals))
    return out


def _jsonable(by_fmt: dict) -> dict:
    return {fmt: {m: {str(k): v for k, v in values.items()} for m, values in by.items()} for fmt, by in by_fmt.items()}


def _p5_band(backend, lens, sets: dict[str, list[dict]], hook: str, c: _Checks) -> tuple[int, int] | None:
    """Pick the band by lens fit: score = mean over BAND_SETS of lens recall@25 among words, chat format
    (two-step: at most one rival above the hidden word); each set must also reach band.min_recall_each."""
    mask = word_filter.non_word_mask(backend.tokenizer, backend.unembedding().shape[0])
    fields: dict = {"hook": hook, "k": TOPK, "n_filtered_tokens": int(mask.sum()), "sets": {}}
    fit: dict[str, dict] = {}
    extra: dict[str, dict] = {}
    compare: dict[str, dict] = {}  # the comparison lens on the same residuals: reported, never picks
    for name, rows in sets.items():
        targets = [_single_token(backend.tokenizer, r["prompt"], r["target"]) for r in rows]
        used = [r for r, t in zip(rows, targets, strict=True) if t is not None]
        dropped = [r["target"] for r, t in zip(rows, targets, strict=True) if t is None]
        fields["sets"][name] = {"n_used": len(used), "n_multi_token_dropped": len(dropped), "multi_token_targets": dropped}
        if used:
            ids = torch.tensor([t for t in targets if t is not None])
            word_filter.require_visible(ids, mask)
            rivals = _rivals(used, ids.tolist(), backend.tokenizer)
            fits = {}
            for fmt in ("chat", "plain"):
                h = _reads(backend, lens, used, fmt)
                fits[fmt] = _lens_fit(backend, lens, h, used, ids, rivals, hook, mask)
                if lens.compare is not None:
                    compare.setdefault(name, {})[fmt] = _lens_fit(backend, lens.compare, h, used, ids, rivals, hook, mask)[0]
            fit[name] = {fmt: by_layer for fmt, (by_layer, _, _) in fits.items()}
            extra[name] = _extra_reports(backend, lens, used, ids, rivals, *fits["chat"][1:], hook, mask)
    empty = [name for name in sets if name not in fit]
    if empty:
        c.record("P5", "workspace_band", False, reason=f"no single-token targets in {empty}", **fields)
        return None
    for name, by_fmt in fit.items():
        fields["sets"][name] |= _jsonable(by_fmt) | extra[name]
        if name in compare:
            fields["sets"][name]["compare_lens"] = _jsonable(compare[name])
    min_each = c.thresholds["band.min_recall_each"]
    score, gated = pilot.layer_scores({name: fit[name]["chat"]["jlens"] for name in sets}, min_each)
    fields["score"] = {str(k): v for k, v in score.items()}
    fields["min_each"] = min_each
    fields["below_min_each"] = [k for k in score if score[k] is not None and gated[k] is None]
    if hook == "block_input" and 0 in score:
        fields["note"] = "layer 0 skipped: block_input has no previous block"

    bar, min_layers = c.thresholds["band.min_recall"], c.thresholds["band.min_layers"]

    def pick(recall):
        return pilot.band(recall, backend.n_layers, bar, min_layers)

    def pick_or_none(recall):
        try:
            return list(pick(recall))
        except pilot.CheckFailed:
            return None

    # reported only: the band each prompt set alone, and the comparison lens, would give
    fields["band_per_set"] = {name: pick_or_none(fit[name]["chat"]["jlens"]) for name in sets}
    fields["compare_lens"] = None
    if compare:
        c_score, c_gated = pilot.layer_scores({name: compare[name]["chat"]["jlens"] for name in sets}, min_each)
        fields["compare_lens"] = {"score": {str(k): v for k, v in c_score.items()}, "band": pick_or_none(c_gated)}
    passed = True
    try:
        start, end = pick(gated)
    except pilot.CheckFailed as e:
        fallback = c.thresholds["band.fallback"]
        if fallback is None or not set(range(fallback[0], fallback[1] + 1)) <= set(lens.layers):
            c.record("P5", "workspace_band", False, reason=str(e), **fields)
            return None
        passed, (start, end) = False, fallback
        fields |= {"accepted": True, "fallback_used": True, "reason": f"{e}; using band.fallback"}
    fields["difficulty"], warnings = pilot.difficulty(
        {name: {"n_used": fields["sets"][name]["n_used"], "n_answered": extra[name]["n_answered"],
                "right": fit[name]["chat"]["jlens_no_rivals"], "wrong": fit[name]["chat"]["jlens_wrong_word"]}
         for name in sets}, pilot.band_lens_layers(start, end, lens.layers))
    c.warnings += warnings
    pairs = pilot.ablate_layers(start, end, lens.layers, min_layers=min_layers)
    erased = [m for m, _ in pairs]
    c.proposals.update({"band.start": start, "band.end": end, "band.ablate_layers": erased,
                        "band.ablate_lens_layers": [lens_layer for _, lens_layer in pairs],
                        "band.erase_score": pilot.erase_score(score, [lens_layer for _, lens_layer in pairs]),
                        "h1.read_layer": pilot.read_layer(start, end, lens.layers, backend.n_layers)})
    c.record("P5", "workspace_band", passed, start=start, end=end, erase_region=pilot.region(erased), **fields)
    return start, end


# ---- P5b ---------------------------------------------------------------------
def _p5b_fresh(backend, lens, sets: dict[str, list[dict]], hook: str, band: tuple[int, int], c: _Checks) -> None:
    """Do the picked layers also work on prompts they were not picked with? Same hit rule as P5, read once, on
    the picked layers only; group score = mean over those layers. A fail never changes the pick and never stops
    main: it is a recorded finding that makes the lens-based results exploratory (researcher, 2026-12-28)."""
    mask = word_filter.non_word_mask(backend.tokenizer, backend.unembedding().shape[0])
    layers = pilot.band_lens_layers(*band, lens.layers)
    fields: dict = {"layers": layers, "k": TOPK, "sets": {}, "accepted": True,
                    "thresholds": {"min_mean": pilot.MIN_FRESH_MEAN, "min_each": pilot.MIN_FRESH_EACH}}
    score, c_score, groups = {}, {}, {}

    def mean(by_layer: dict) -> float:
        values = [v for v in by_layer.values() if v is not None]
        return sum(values) / len(values)

    for name, rows in sets.items():
        targets = [_single_token(backend.tokenizer, r["prompt"], r["target"]) for r in rows]
        if None in targets:  # the set is fixed: dropping rows would change the test
            bad = [r["target"] for r, t in zip(rows, targets, strict=True) if t is None]
            c.record("P5b", "fresh_check", False, **fields, reason=f"{name}: looked-for words that are not one token: {bad}")
            return
        ids = torch.tensor(targets)
        word_filter.require_visible(ids, mask)
        rivals = _rivals(rows, targets, backend.tokenizer)
        h = _reads(backend, lens, rows)
        by, _, rank = _lens_fit(backend, lens, h, rows, ids, rivals, hook, mask, layers=layers)
        answers = _own_answers(backend, rows)
        score[name] = mean(by["jlens"])
        fields["sets"][name] = {"n_used": len(rows), **_jsonable({"chat": by}), "own_answers": answers,
                                "n_answered": sum(_answered(answers, rows)),
                                "counted_wrong": _counted_wrong(answers, rows),
                                "ranks": {str(k): None if v is None else v.tolist() for k, v in rank.items()}}
        groups[f"fresh_{name}"] = {"n_used": len(rows), "n_answered": fields["sets"][name]["n_answered"],
                                   "right": by["jlens_no_rivals"], "wrong": by["jlens_wrong_word"]}
        at_c = [layer for layer in layers if lens.compare is not None and layer in lens.compare.layers]
        if at_c:  # reported only
            by_c = _lens_fit(backend, lens.compare, h, rows, ids, rivals, hook, mask, layers=at_c)[0]
            c_score[name] = mean(by_c["jlens"])
            fields["sets"][name]["compare_lens"] = _jsonable({"chat": by_c})
    fields["group_score"] = score
    fields["mean"], passed = pilot.fresh_rule(score)
    fields["compare_lens"] = {"group_score": c_score} if c_score else None
    fields["difficulty"], warnings = pilot.difficulty(groups, layers)
    c.warnings += [w.replace("P5 ", "P5b ", 1) for w in warnings]
    c.record("P5b", "fresh_check", passed, **fields, **({} if passed else {"reason": FRESH_FAIL}))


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
    pairs = pilot.ablate_layers(*band, lens.layers, min_layers=c.thresholds["band.min_layers"])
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
