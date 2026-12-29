"""Stage `later_split` (spec 07, optional): runs B, C, D (and RD) at `later.ablate_layers`, dose 1 only.

Needs a finished `later` stage and `later.erase_score` at or above the lens bar. The trust checks for B
and D are the main run's (spec 05).
"""

from __future__ import annotations

from vibecheck import erases, trust
from vibecheck.config import lookup, require_frozen
from vibecheck.datasets.manifest import load_set
from vibecheck.stages.h3 import make_jobs, run_rows

RUNS = ("B", "C", "D", "RD")


def run(backend, lens, config, store) -> None:
    require_frozen(config)
    desk, sentiment = load_set(store, "desk_chats"), load_set(store, "sentiment")
    if backend is None or lens is None:
        raise ValueError("the later_split stage needs a Backend and a Lens")
    if store.load_json("later", "report")["stopped"]:
        raise RuntimeError("stage 'later' stopped before its erases: B and D don't run there")
    score = lookup(config, "later.erase_score")
    if not trust.lens_gate(score)["passed"]:
        raise RuntimeError(f"later.erase_score {score} is below {trust.MIN_LENS_SCORE}: B and D don't run there")
    layers = list(config["later"]["ablate_layers"])
    try:
        variants, report = erases.prepare(backend, lens, config, store, ablate_layers=layers, runs=RUNS)
    except erases.FluencyFailed as e:
        store.save_json("later_split", "report", e.report | {"stopped": "fluency"})
        raise
    # the trust check also reads E and RE (forward passes only, their answers are in `later`)
    neutral = [r["text"] for r in load_set(store, "neutral")]
    built = erases.build(backend, lens, config, store.load_tensors("h2", "split"), neutral, layers).variants
    checked = variants + [v for v in built if v.run in ("E", "RE")]
    labels = trust.run(backend, lens, config, store, checked, report, stage="later_split", erase_score=score, past_band=True)

    todo = [v for v in variants if v.run != "A"]
    report |= run_rows(backend, store, "later_split", todo, make_jobs(backend, desk, sentiment), config["h3"])
    report |= {"variants": [v.name for v in todo], "trust": labels, "stopped": None}
    store.save_json("later_split", "report", report)
