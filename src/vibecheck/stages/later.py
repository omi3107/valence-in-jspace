"""Stage `later` (spec 07): run E and its random erases (RE) at `later.ablate_layers`, same tasks as h3.

Reuses the main run's data, valence direction (h1), split (h2) and run A answers (h3). Stops without any
erase, and says so in the report, when h1 did not find valence at `later.read_layer`. Exploratory.
"""

from __future__ import annotations

from vibecheck import erases, h3
from vibecheck.config import lookup, require_frozen
from vibecheck.datasets.manifest import load_set
from vibecheck.stages.h3 import make_jobs, run_rows

RUNS = ("E", "RE")


def baseline(store, jobs) -> str:
    """"h3" when the main run holds every run A answer to the same prompts; "later" (run A here) when h3
    stopped on fluency and has none."""
    if store.load_json("h3", "report").get("stopped") == "fluency":
        return "later"
    have = {(r["prompt_id"], r["prompt_sha256"]) for r in store.read_jsonl("h3", "outputs") if r["run"] == "A"}
    missing = [item["id"] for item, _, prompt in jobs if (item["id"], h3.prompt_hash(prompt)) not in have]
    if missing:
        raise RuntimeError(f"h3 lacks {len(missing)} run A answers (e.g. {missing[0]}): finish stage 'h3' first")
    return "h3"


def run(backend, lens, config, store) -> None:
    require_frozen(config)
    desk, sentiment = load_set(store, "desk_chats"), load_set(store, "sentiment")
    if backend is None or lens is None:
        raise ValueError("the later stage needs a Backend and a Lens")
    layers = list(lookup(config, "later.ablate_layers"))
    test = store.load_json("h1", "report")["later_test"]
    jobs = make_jobs(backend, desk, sentiment)
    base = baseline(store, jobs)
    if not test["passed"]:
        store.save_json("later", "report", {"stopped": "valence_test", "valence_test": test, "baseline": base})
        return
    try:
        variants, report = erases.prepare(backend, lens, config, store, ablate_layers=layers, runs=RUNS)
    except erases.FluencyFailed as e:
        store.save_json("later", "report", e.report | {"stopped": "fluency", "valence_test": test, "baseline": base})
        raise
    todo = [v for v in variants if v.run != "A" or base == "later"]
    report |= run_rows(backend, store, "later", todo, jobs, config["h3"])
    report |= {"variants": [v.name for v in todo], "valence_test": test, "baseline": base, "stopped": None}
    store.save_json("later", "report", report)
