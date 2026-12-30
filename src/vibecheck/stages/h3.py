"""Stage `h3` (spec 05): erase valence on the whiteboard, check SAY and ACT.

Steps 1–3 (build every erase variant, dose ceiling, fluency gate) are `erases.prepare` (T08). Then
every desk question (SAY_bad, SAY_kind, ACT) and the sentiment set run under every remaining variant,
greedy, `h3.max_new_tokens`. Rows are parsed strictly (vibecheck.h3) and appended to
`h3/outputs.jsonl` one batch at a time, so a crash keeps finished work; a rerun skips
(prompt_id, variant) pairs already written. Last: the parse-rate gate (reported, never stops) and
`h3/report.json`.

A base variant failing fluency: the report is written with `stopped = "fluency"`, then the error is
re-raised (no rows are written).
"""

from __future__ import annotations

from vibecheck import erases, h3, trust
from vibecheck.activations import BATCH
from vibecheck.config import require_frozen
from vibecheck.datasets.manifest import load_set


def make_jobs(backend, desk, sentiment) -> list[tuple[dict, str, str]]:
    """(item, task kind, prompt) for every prompt; the prompt string is the same in every variant."""
    jobs = [(r, "desk", backend.build_prompt(r["messages"])) for r in desk]
    jobs += [(r, "sentiment", backend.build_prompt(h3.sentiment_messages(r["text"]))) for r in sentiment]
    return jobs


def _run_batch(backend, variant, batch, max_new_tokens) -> list[dict]:
    prompts = [p for _, _, p in batch]
    raws = backend.generate(prompts, edit=variant.edit, max_new_tokens=max_new_tokens)
    for raw in raws:
        backend.assert_no_think(raw)
    kinds = {k for _, k, _ in batch}
    assert len(kinds) == 1, "a batch holds one task kind"
    if kinds == {"sentiment"}:
        forms = h3.candidate_forms(h3.LABELS)
        p = backend.next_token_probs(prompts, forms, edit=variant.edit)
        return [h3.sentiment_row(item, variant, prompt, raw, h3.fold_case(dict(zip(forms, probs.tolist(), strict=True)), h3.LABELS))
                for (item, _, prompt), raw, probs in zip(batch, raws, p, strict=True)]
    act = [i for i, (item, _, _) in enumerate(batch) if item["question_type"] == "ACT"]
    forms = h3.candidate_forms(h3.COLOURS)
    p_act = backend.next_token_probs([prompts[i] for i in act], forms, edit=variant.edit)
    probs = {i: h3.fold_case(dict(zip(forms, row.tolist(), strict=True)), h3.COLOURS) for i, row in zip(act, p_act, strict=True)}
    return [h3.desk_row(item, variant, prompt, raw, probs.get(i))
            for i, ((item, _, prompt), raw) in enumerate(zip(batch, raws, strict=True))]


def run_rows(backend, store, stage: str, variants, jobs, cfg) -> dict:
    """Every prompt under every variant, appended to `<stage>/outputs.jsonl`; pairs already there are skipped.
    Returns the report part (`outputs`, `parse_gate`, `resume`). Shared with the later check (spec 07)."""
    done_rows, dropped = h3.read_resumable(store.path(stage, "outputs.jsonl"))
    done = {(r["prompt_id"], r["variant"]) for r in done_rows}
    added = 0
    for variant in variants:
        for kind in ("desk", "sentiment"):
            todo = [j for j in jobs if j[1] == kind]
            for i in range(0, len(todo), BATCH):  # fixed batches: a resumed run gives the numbers of an unbroken one
                batch = todo[i : i + BATCH]
                missing = [(j[0]["id"], variant.name) not in done for j in batch]
                if not any(missing):
                    continue
                for row, new in zip(_run_batch(backend, variant, batch, cfg["max_new_tokens"]), missing, strict=True):
                    if not new:
                        continue
                    store.append_jsonl(stage, "outputs", row)
                    added += 1
    rows = store.read_jsonl(stage, "outputs")
    names = [v.name for v in variants]
    n_prompts = {kind: sum(j[1] == kind for j in jobs) for kind in ("desk", "sentiment")}
    return {
        "outputs": {"n_rows": len(rows), "n_prompts": n_prompts, "max_new_tokens": cfg["max_new_tokens"],
                    "counts": h3.counts(rows, names)},
        "parse_gate": h3.parse_gate(rows, names, cfg["min_parse_rate"]),
        "resume": {"rows_before": len(done_rows), "rows_added": added, "dropped_broken_last_line": dropped},
    }


def run(backend, lens, config, store) -> None:
    require_frozen(config)
    desk = load_set(store, "desk_chats")
    sentiment = load_set(store, "sentiment")
    if backend is None or lens is None:
        raise ValueError("the h3 stage needs a Backend and a Lens")
    cfg = config["h3"]

    try:
        variants, report = erases.prepare(backend, lens, config, store)
    except erases.FluencyFailed as e:
        store.save_json("h3", "report", e.report | {"stopped": "fluency"})
        raise

    trust_report = trust.run(backend, lens, config, store, variants, report)  # labels B and D only, never stops

    report |= run_rows(backend, store, "h3", variants, make_jobs(backend, desk, sentiment), cfg)
    report |= {"trust": trust_report, "stopped": None}
    store.save_json("h3", "report", report)
