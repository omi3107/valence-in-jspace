"""Stage `analysis` (spec 06): from the H1/H2/H3 outputs to effects, CIs, rules, grades, the §11 row and
the §13 ladder level (math in vibecheck.analysis). Writes `analysis/results.json`, `results.md` and CSVs.

Dev banner: on when run.mode is "dev" or any input's sidecar meta says mode "dev". After a fluency stop
in h3 there is no outputs file; the report still gets written and says H3 was not run.
"""

from __future__ import annotations

from vibecheck import analysis, later
from vibecheck.config import require_frozen

INPUTS = (("h1", "report.json"), ("h2", "report.json"), ("h3", "report.json"), ("h3", "outputs.jsonl"),
          ("later", "report.json"), ("later_split", "report.json"))


def run(backend, lens, config, store) -> None:
    require_frozen(config)
    h1 = store.load_json("h1", "report")
    h2 = store.load_json("h2", "report")
    h3 = store.load_json("h3", "report")
    stopped = h3.get("stopped") == "fluency"
    rows = [] if stopped else store.read_jsonl("h3", "outputs")

    present = [(s, f) for s, f in INPUTS if store.path(s, f + ".meta.json").exists()]
    modes = {f"{s}/{f}": store.load_meta(s, f)["mode"] for s, f in present}
    dev = config.mode == "dev" or "dev" in modes.values()

    res = analysis.analyse(rows, h3_report=h3, h1_report=h1, h2_report=h2,
                           n_bootstrap=config["analysis"]["n_bootstrap"], seed=config["run"]["seed"], dev=dev)
    res["inputs"] = {"mode": config.mode, "input_modes": modes, "n_rows": len(rows),
                     "n_bootstrap": config["analysis"]["n_bootstrap"], "seed": config["run"]["seed"]}
    res["regions"] = later.regions(store, rows, sorted(map(int, h3.get("layers", {}))),
                                   config["analysis"]["n_bootstrap"], config["run"]["seed"])
    store.save_json("analysis", "results", res)
    store.save_text("analysis", "results.md", analysis.render_md(res, later.render(res["regions"])))
    for name, text in analysis.csv_tables(res).items():
        store.save_text("analysis", name, text)
