"""The later check (spec 07): the whole-signal erase (run E) at a second set of layers, read next to the main run.

Pure rules on `outputs.jsonl` rows. Exploratory: nothing here feeds H1-H3, the grades or the ladder.
Region = one place where E ran, against no erase (A) and its 3 size-matched random erases (RE).
"""

from __future__ import annotations

from vibecheck import analysis

METRICS = analysis.PRIMARY_METRICS
LEVEL = analysis.PRIMARY_LEVEL  # every CI here (spec 07)
LIMIT = analysis.SIZE_LIMIT  # a CI fully inside +-limit = "no meaningful change", or "tiny" if it is a clear change
SMALL_LIMIT = {"say_bad": 2.0}  # rating only: the weaker statement

VERDICT_TEXT = {
    "changes": "Changes",
    "weak": "Weak: E changes it, but random erases of the same size move it too",
    "no_change": "No meaningful change",
    "small_change": "At most a small change",
    "unclear": "Unclear",
    "cant_tell": "Can't tell: without any erase the model showed no clear preference for the kind desk, so there was none to remove",
    "not_tested": "Not tested",
}


def verdict(metric: str, e_a: dict | None, e_re: dict | None, re_a: dict | None, reacts: bool = True) -> str:
    """"changes": E-A and E-RE both exclude 0, same sign, and the random erases alone don't move it
    ("weak" if they do). Otherwise "cant_tell" if run A doesn't react to the insults (analysis.starting_point),
    else how small any change must be, from the CI of E-A."""
    hit = analysis.changes(e_a, e_re)
    if hit is None or re_a is None:
        return "not_tested"
    if hit:
        return "weak" if re_a["excludes_0"] else "changes"
    if not reacts:
        return "cant_tell"

    def inside(limit):
        return limit is not None and -limit < e_a["lo"] and e_a["hi"] < limit
    return "no_change" if inside(LIMIT[metric]) else "small_change" if inside(SMALL_LIMIT.get(metric)) else "unclear"


def _ci(um, metric, x, n_bootstrap, seed, y=None):
    return analysis.bootstrap_ci(analysis.paired(um, metric, analysis.PRIMARY_CONDITION, x, y=y), LEVEL, n_bootstrap, seed)


def region(rows: list[dict], n_bootstrap: int, seed: int) -> dict:
    """{metric: {"E-A", "E-RE", "RE-A": CI, "verdict"}}, self condition. `rows` must hold A, E and RE."""
    um = analysis.unit_metrics(rows)
    start = analysis.starting_point(um, n_bootstrap, seed)
    out = {}
    for m in METRICS:
        e = {"E-A": _ci(um, m, "E", n_bootstrap, seed), "E-RE": _ci(um, m, "E", n_bootstrap, seed, y="RE"),
             "RE-A": _ci(um, m, "RE", n_bootstrap, seed)}
        v = verdict(m, e["E-A"], e["E-RE"], e["RE-A"], bool(start[m]["reacts"]))
        out[m] = e | {"verdict": v, "tiny": analysis.is_tiny(m, e["E-A"]) if v == "changes" else None}
    return out


def split_effects(rows: list[dict], n_bootstrap: int, seed: int) -> dict:
    """Runs B and D in the later region, each against no erase and random erases of its size."""
    um = analysis.unit_metrics(rows)
    control = "RD" if "RD" in um else "RE"
    return {m: {"B-A": _ci(um, m, "B@1", n_bootstrap, seed), "B-C": _ci(um, m, "B@1", n_bootstrap, seed, y="C@1"),
                "D-A": _ci(um, m, "D", n_bootstrap, seed), "D-random": _ci(um, m, "D", n_bootstrap, seed, y=control)}
            for m in METRICS}


def together(middle: str, late: str) -> str:
    """Both verdicts side by side (spec 07 table). Only "changes" and "no_change" allow a conclusion."""
    if "not_tested" in (middle, late):
        return "Not tested in both regions"
    if not {middle, late} <= {"changes", "no_change"}:
        return "No conclusion from the comparison: at least one region gives no clear answer; read each region on its own"
    return {
        ("changes", "changes"): "Erasing the valence signal changed the answers in both regions",
        ("changes", "no_change"): "Only the middle-layers erase changed the answers; the late-layers test would have missed it",
        ("no_change", "changes"): "Only the late-layers erase changed the answers; the middle-layers test would have missed it",
        ("no_change", "no_change"): "No sign that it drives behaviour in these tests",
    }[middle, late]


def compare(a: dict, b: dict) -> dict:
    """{metric: sentence}. The region with the lower layers is "middle", whichever run it came from."""
    middle, late = sorted((a, b), key=lambda r: min(r["layers"], default=0))
    out = {}
    for m in METRICS:
        tiny = [name for name, r in (("middle", middle), ("late", late)) if r[m].get("tiny")]
        out[m] = together(middle[m]["verdict"], late[m]["verdict"]) + (f" (clear but tiny: {', '.join(tiny)})" if tiny else "")
    return out


def _where(r: dict) -> str:
    x = r["layers"]
    if not x:
        return "layers not recorded"
    return f"{x[0]}-{x[-1]} ({len(x)} layers)" if len(x) > 1 else f"{x[0]} (1 layer)"


def render(regions: dict) -> str:
    fmt = analysis._fmt
    out = ["## 7. Whole-signal erase by region (exploratory, spec 07)", "",
           "Self condition, 97.5% CIs. Doesn't change any grade above.", "",
           "| Region | Measure | E − A | E − random | random − A | We say |", "|---|---|---|---|---|---|"]
    for name in ("main", "later"):
        r = regions[name]
        if r:
            out += [f"| {name} run, {_where(r)} | {m} | {fmt(r[m]['E-A'])} | {fmt(r[m]['E-RE'])} | {fmt(r[m]['RE-A'])} "
                    f"| {analysis.TINY_TEXT if r[m].get('tiny') else VERDICT_TEXT[r[m]['verdict']]} |" for m in METRICS]
    if regions["later_stopped"]:
        out += ["", f"**The later check stopped before any erase result** ({regions['later_stopped']})."]
    if regions["together"]:
        out += ["", "| Measure | Both regions together |", "|---|---|"]
        out += [f"| {m} | {text} |" for m, text in regions["together"].items()]
        out += ["", "No ranking: the regions differ in number of erased layers, and an earlier erase has more layers after it."]
    s = regions["later_split"]
    if s:
        out += ["", "Word part (B) and non-word part (D) in the later region:", "",
                "| Measure | B − A | B − random | D − A | D − random |", "|---|---|---|---|---|"]
        out += [f"| {m} | " + " | ".join(fmt(s["effects"][m][k]) for k in ("B-A", "B-C", "D-A", "D-random")) + " |"
                for m in METRICS]
        out += ["", "| Run | Trust | Why |", "|---|---|---|"]
        out += [f"| {k} | {x['trust']} | {'; '.join(x['reasons']) or 'all three checks passed'} |" for k, x in s["trust"].items()]
    return "\n".join(out)


def regions(store, main_rows: list[dict], main_layers: list[int], n_bootstrap: int, seed: int) -> dict:
    """Everything spec 07 reports, from whatever has run so far."""
    out = {"main": None, "later": None, "later_stopped": None, "later_split": None, "together": None,
           "limits": {"level": LEVEL, "no_change": LIMIT, "small_change": SMALL_LIMIT}}
    if main_rows:
        out["main"] = {"layers": main_layers} | region(main_rows, n_bootstrap, seed)
    if not store.path("later", "report.json").exists():
        return out
    report = store.load_json("later", "report")
    out["later_stopped"] = report["stopped"]
    if report["stopped"]:
        return out
    rows = [r for r in main_rows if r["run"] == "A" and report["baseline"] == "h3"] + store.read_jsonl("later", "outputs")
    out["later"] = {"layers": sorted(map(int, report["layers"]))} | region(rows, n_bootstrap, seed)
    if out["main"]:
        out["together"] = compare(out["main"], out["later"])
    if store.path("later_split", "report.json").exists():
        split = store.load_json("later_split", "report")
        if not split["stopped"]:
            out["later_split"] = {"effects": split_effects(rows + store.read_jsonl("later_split", "outputs"), n_bootstrap, seed),
                                  "trust": split["trust"]["labels"]}
    return out
