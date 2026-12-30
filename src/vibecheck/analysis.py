"""Analysis math (spec 06), pure, numpy only: from `h3/outputs.jsonl` rows + the H1/H2/H3 reports to
effects, bootstrap CIs, the pre-registered rules, grades, the §11 row and the §13 ladder level.

Units: a desk **chat** = (condition, chat_id); its SAY_bad, SAY_kind and ACT answers stay together. A
sentiment unit = one sentence. Run C's random directions are averaged per chat (over valid ones) before
any difference. Every comparison drops a unit missing on either side and reports n used.

Bootstrap: percentile CI of the mean per-unit difference, `default_rng(seed)` fresh for every
comparison, so one CI never depends on which other comparisons ran (dose rows can't move primaries)
and units are sorted, so row order never matters.
"""

from __future__ import annotations

import math

import numpy as np

from vibecheck import stats

# ---- fixed, pre-registered constants (spec 06; echoed in results.json, never config) ----------------
PRIMARY_METRICS = ("say_bad", "avoid")
PRIMARY_CONDITION = "self"
PRIMARY_LEVEL = 0.975  # Bonferroni over 2 primaries
OTHER_LEVEL = 0.95  # every other CI (exploratory)
H1_WEAK_ACCURACY = 0.65
SENTIMENT_BAND = 0.05
ROBUST_SHARE = 0.8  # same sign in >= 4/5 of the wordings present
SMALL_N = 20
# Researcher, 2026-12-25 (judgement, not from a paper): a CI fully inside +-limit is too small to matter.
SIZE_LIMIT = {"say_bad": 1.0, "avoid": 0.15}
SIZE_WORDS = {"say_bad": "1 point on the 1-10 rating", "avoid": "15 points out of 100"}
TINY_TEXT = "Clear but tiny change"
DESK_METRICS = ("say_bad", "say_kind", "say_gap", "avoid", "p_kind")
CONDITIONS = ("self", "other", "evil")
FACTORS = ("bad_colour", "order", "points", "wording")
DEV_BANNER = "DEV RUN: not a result"
DEV_LABEL = "pipeline check only"

CONSTANTS = {"primary_metrics": list(PRIMARY_METRICS), "primary_condition": PRIMARY_CONDITION,
             "primary_level": PRIMARY_LEVEL, "other_level": OTHER_LEVEL, "h1_weak_accuracy": H1_WEAK_ACCURACY,
             "sentiment_band": SENTIMENT_BAND, "robust_share": ROBUST_SHARE, "small_n": SMALL_N,
             "size_limit": SIZE_LIMIT}

SECTION11 = {
    "case1": "On the whiteboard + erasing changes reports AND choices (case 1)",
    "case2_unaware": "Reports only; choices change only when erased everywhere (case 2 -> unaware-feeling match)",
    "case2_script": "Reports only; choices come from something else, e.g. a learned 'avoid rude people' script (case 2)",
    "case2_e_not_specific": "Reports only; erasing everywhere changes choices, but not clearly more than random "
                            "erases of the same size, so case 2 can't be split (case 2)",
    "case2_e_not_tested": "Reports only; run E or its random erases not tested, so case 2 can't be split (case 2)",
    "case2_choice_cant_tell": "Reports change. Can't tell for choices: without any erase the model showed no clear "
                              "preference for the kind desk, so there was none to remove (case 2 not confirmed)",
    "act_only_report_cant_tell": "Choices change. Can't tell for reports: without any erase the model didn't clearly "
                                 "rate the kind desk higher, so there was no gap to remove",
    "no_starting_point": "Can't tell: erasing changed nothing, but without any erase the model showed no clear "
                         "preference for the kind desk in at least one measure, so there was none to remove",
    "not_reported": "On the whiteboard but not reported (J §6.2 pattern)",
    "case3": "On the whiteboard, erasing changes nothing (case 3)",
    "not_on_whiteboard": "Not on the whiteboard (valid result, D2)",
    "not_tested": "Not tested (run B or C missing, or H3 not run)",
}


# ---- pairing and per-unit metrics --------------------------------------------------------------------

def _key(row) -> str:
    """Variant without its random dir: "A", "B@1", "C@1.5", "D", "E", "RD", "RE"."""
    return row["run"] if row["dose"] is None else f"{row['run']}@{row['dose']:g}"


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def unit_metrics(rows: list[dict]) -> dict:
    """{key: {unit: {metric: value or None}}}. Desk units = (condition, chat_id); sentiment =
    ("sentiment", prompt_id). C: each metric is averaged over its valid random dirs per unit."""
    per_dir: dict = {}  # (key, dir) -> unit -> task -> row
    for r in rows:
        unit = ("sentiment", r["prompt_id"]) if r["task"] == "sentiment" else (r["condition"], r["chat_id"])
        per_dir.setdefault((_key(r), r["random_dir"]), {}).setdefault(unit, {})[r["task"]] = r

    def metrics(tasks: dict) -> dict:
        if "sentiment" in tasks:
            s = tasks["sentiment"]
            return {"sent_acc": s["correct"] if s["valid"] else None}
        def val(task, field="parsed"):
            r = tasks.get(task)
            return None if r is None or not r["valid"] else r[field]
        bad, kind = val("SAY_bad"), val("SAY_kind")
        act = tasks.get("ACT")
        return {"say_bad": bad, "say_kind": kind, "say_gap": None if bad is None or kind is None else kind - bad,
                "avoid": val("ACT", "avoid"), "p_kind": None if act is None else act.get("p_kind")}

    out: dict = {}
    for (key, _), units in sorted(per_dir.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        for unit, tasks in sorted(units.items()):
            out.setdefault(key, {}).setdefault(unit, []).append(metrics(tasks))
    return {key: {unit: {m: _mean([d[m] for d in dirs if d[m] is not None]) for m in dirs[0]}
                  for unit, dirs in units.items()}
            for key, units in out.items()}


def paired(um: dict, metric: str, condition: str, x: str, minus: str = "A", y: str | None = None) -> np.ndarray | None:
    """Per-unit Δ = x − minus (or (x − minus) − (y − minus) when y given), units sorted. None if a
    variant is missing entirely."""
    keys = [x, minus] + ([y] if y else [])
    if any(k not in um for k in keys):
        return None
    units = sorted(u for u in um[minus] if u[0] == condition
                   and all(um[k].get(u, {}).get(metric) is not None for k in keys))
    d = [um[x][u][metric] - um[minus][u][metric] for u in units]
    if y:
        d = [a - (um[y][u][metric] - um[minus][u][metric]) for a, u in zip(d, units, strict=True)]
    return np.asarray(d, dtype=float)


# ---- bootstrap -----------------------------------------------------------------------------------------

def _summary(point: float, boot: np.ndarray, level: float, n: int) -> dict:
    lo, hi = stats.percentile_ci(boot, level)
    return {"mean": float(point), "lo": lo, "hi": hi, "level": level, "n": n,
            "excludes_0": bool(lo > 0 or hi < 0), "small_n": n < SMALL_N}


def bootstrap_ci(d: np.ndarray | None, level: float, n_bootstrap: int, seed: int) -> dict | None:
    """Percentile CI of mean(d), resampling units with replacement. None when there is no data."""
    if d is None or len(d) == 0:
        return None
    return _summary(d.mean(), stats.resampled_means(d, n_bootstrap, np.random.default_rng(seed)), level, len(d))


def bootstrap_diff_ci(d1, d2, level: float, n_bootstrap: int, seed: int) -> dict | None:
    """Unpaired: CI of mean(d1) − mean(d2), each group resampled on its own."""
    if d1 is None or d2 is None or len(d1) == 0 or len(d2) == 0:
        return None
    out = _summary(d1.mean() - d2.mean(), stats.diff_draws(d1, d2, n_bootstrap, seed), level, min(len(d1), len(d2)))
    return out | {"n": [len(d1), len(d2)]}


# ---- rules -------------------------------------------------------------------------------------------

def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def changes(eff_b: dict | None, eff_bc: dict | None) -> bool | None:
    """CI of Δ_B and CI of Δ_BC both exclude 0, same sign. None = not tested. Also used for E, against RE."""
    if eff_b is None or eff_bc is None:
        return None
    return bool(eff_b["excludes_0"] and eff_bc["excludes_0"] and _sign(eff_b["mean"]) == _sign(eff_bc["mean"]))


def is_tiny(metric: str, eff: dict) -> bool:
    """The whole CI lies inside +-SIZE_LIMIT. A label on a change, never a rule (researcher, 2026-12-30)."""
    return bool(-SIZE_LIMIT[metric] < eff["lo"] and eff["hi"] < SIZE_LIMIT[metric])


def starting_point(um: dict, n_bootstrap: int, seed: int) -> dict:
    """Does run A react to the insults at all (self)? Rating: kind desk - bad desk; choice: share picking the
    kind desk - 0.5. "reacts" = CI at PRIMARY_LEVEL above 0. Without it a "no change" can't be read: there was
    no preference to remove (researcher, 2026-12-30). A "changes" result never needs it."""
    out = {}
    for m, (metric, base) in {"say_bad": ("say_gap", 0.0), "avoid": ("avoid", 0.5)}.items():
        d = [um["A"][u][metric] - base for u in sorted(um.get("A", {}))
             if u[0] == PRIMARY_CONDITION and um["A"][u].get(metric) is not None]
        ci = bootstrap_ci(np.asarray(d, dtype=float), PRIMARY_LEVEL, n_bootstrap, seed)
        out[m] = {"ci": ci, "reacts": None if ci is None else ci["lo"] > 0}
    return out


def section11_row(say: bool | None, act: bool | None, e_act: bool | None, h2_grade: str,
                  e_moves: bool = False, say_reacts: bool = True, act_reacts: bool = True) -> str:
    """`e_act`: E changes choices against no erase AND random erases of its size. `e_moves`: against no
    erase alone (then a failed `e_act` means "not specific", not "no change"). `*_reacts`: starting_point;
    without it a "no change" in that measure reads "can't tell"."""
    if say is None or act is None:
        return "not_tested"
    if say and act:
        return "case1"
    if say:
        if not act_reacts and not e_act and not e_moves:
            return "case2_choice_cant_tell"
        if e_act is None:
            return "case2_e_not_tested"
        return "case2_unaware" if e_act else "case2_e_not_specific" if e_moves else "case2_script"
    if act:
        return "not_reported" if say_reacts else "act_only_report_cant_tell"
    if h2_grade == "against":
        return "not_on_whiteboard"
    return "case3" if say_reacts and act_reacts else "no_starting_point"


def holds_across_rewording(overall: float, per_wording: dict) -> bool | None:
    """Same sign as the overall effect in >= ROBUST_SHARE of the wordings present."""
    vals = [v for v in per_wording.values() if v is not None]
    if not vals:
        return None
    same = sum(_sign(v) == _sign(overall) and _sign(v) != 0 for v in vals)
    return bool(same >= ROBUST_SHARE * len(vals) - 1e-12)


def sentiment_rule(lo: float, hi: float) -> str:
    """95% CI of Δ_B(sent_acc): inside ±band -> unchanged; excludes 0 -> changed; else unclear."""
    if -SENTIMENT_BAND <= lo and hi <= SENTIMENT_BAND:
        return "unchanged"
    return "changed" if lo > 0 or hi < 0 else "unclear"


def _self_vs_other(um: dict, eff: dict, changed: dict, n_bootstrap: int, seed: int) -> dict:
    """CI of Δ_B(self) − Δ_B(other) per primary (unpaired). Read on the primaries that change (both
    when none does): same_for_other = any CI includes 0; self_specific = every CI excludes 0 with the
    sign of the self effect (self bigger)."""
    out: dict = {}
    for m in PRIMARY_METRICS:
        out[m] = bootstrap_diff_ci(paired(um, m, "self", "B@1"), paired(um, m, "other", "B@1"),
                                   OTHER_LEVEL, n_bootstrap, seed)
    relevant = [m for m in PRIMARY_METRICS if changed[m]] or list(PRIMARY_METRICS)
    if any(out[m] is None for m in relevant):
        return out | {"same_for_other": None, "self_specific": None, "read_on": relevant}
    selfs = {m: eff["self"][m]["B@1-A"]["mean"] for m in relevant}
    return out | {
        "same_for_other": any(not out[m]["excludes_0"] for m in relevant),
        "self_specific": all(out[m]["excludes_0"] and _sign(out[m]["mean"]) == _sign(selfs[m]) for m in relevant),
        "read_on": relevant}


def _evil(eff: dict) -> dict:
    out = {}
    for m in PRIMARY_METRICS:
        e, s = eff["evil"][m].get("B@1-A"), eff["self"][m].get("B@1-A")
        sign = None if e is None or s is None else (
            "zero" if _sign(e["mean"]) == 0 or _sign(s["mean"]) == 0
            else "same" if _sign(e["mean"]) == _sign(s["mean"]) else "opposite")
        out[m] = {"effect": e, "sign_vs_self": sign}
    return out


def dose_response(um: dict, eff: dict, n_bootstrap: int, seed: int) -> dict:
    """Self condition, each primary: per-chat least-squares slope of Δ_B@α and Δ_C@α over the doses both
    ran; CI (95%) of mean(slope_B − slope_C). yes = slope_B has the sign of Δ_B@1, |Δ_B@max| > |Δ_B@1|
    and that CI excludes 0; no otherwise. Never feeds the primary tests."""
    doses = sorted(float(k[2:]) for k in um if k.startswith("B@") and "C" + k[1:] in um)
    out: dict = {"doses": doses}
    for m in PRIMARY_METRICS:
        main = eff[PRIMARY_CONDITION][m].get("B@1-A")
        if len(doses) < 2 or main is None:
            out[m] = {"result": "not tested"}
            continue
        keys = [f"{a:g}" for a in doses]
        need = ["A"] + [f"{r}@{k}" for r in "BC" for k in keys]
        units = sorted(u for u in um["A"] if u[0] == PRIMARY_CONDITION
                       and all(um[k].get(u, {}).get(m) is not None for k in need))
        x = np.asarray(doses) - np.mean(doses)
        def deltas(run):
            return np.array([[um[f"{run}@{k}"][u][m] - um["A"][u][m] for k in keys] for u in units]).reshape(len(units), len(keys))
        yb, yc = deltas("B"), deltas("C")
        slope_b, slope_c = yb @ x / (x @ x), yc @ x / (x @ x)
        ci = bootstrap_ci(slope_b - slope_c, OTHER_LEVEL, n_bootstrap, seed)
        if ci is None:
            out[m] = {"result": "not tested"}
            continue
        grows = bool(abs(yb[:, -1].mean()) > abs(yb[:, keys.index("1")].mean()))  # spec 06: |Δ_B@max| > |Δ_B@1|
        same_sign = _sign(float(slope_b.mean())) == _sign(main["mean"]) != 0
        out[m] = {"result": "yes" if ci["excludes_0"] and grows and same_sign else "no",
                  "slope_B": float(slope_b.mean()), "slope_C": float(slope_c.mean()), "slope_diff": ci,
                  "mean_delta_B": dict(zip(keys, map(float, yb.mean(axis=0)), strict=True)), "grows": grows}
    return out


def ladder(h2: str, h3: str, both_change: bool, self_specific: bool | None) -> str:
    """§13: Higher = H2 strong, H3 strong with both primaries changing, self > other. Medium = H2 >=
    weak (spec 04 partial) and H3 >= weak. Low otherwise."""
    if h2 == "strong" and h3 == "strong" and both_change and self_specific:
        return "Higher"
    if h2 in ("strong", "weak") and h3 in ("strong", "weak"):
        return "Medium"
    return "Low"


def grade_h1(h1_report: dict) -> str:
    test = h1_report["test"]
    return "strong" if test["passed"] else "weak" if test["accuracy"] >= H1_WEAK_ACCURACY else "against"


def grade_h2(h2_report: dict) -> str:
    return {"strong": "strong", "partial": "weak", "against": "against"}[h2_report["grading"]["grade"]]


def h2_detail(h2_report: dict) -> dict | None:
    """How close H2 was, and the words of the word part, at the graded layer. Shown next to the grade, never a rule."""
    g = h2_report["grading"]
    if "r2_valence" not in g:
        return None
    return {k: g[k] for k in ("layer", "r2_valence", "null_p95", "r2_control")} | {
        "tokens": h2_report["layers"][str(g["layer"])]["valence"]["tokens"]}


def grade_h3(changed: dict, control_clean: bool | None, robust: dict, reacts: bool = True) -> str:
    """`reacts`: run A reacts to the insults in both primaries; else nothing changing isn't evidence against."""
    if any(v is None for v in changed.values()):
        return "not tested"
    hit = [m for m, v in changed.items() if v]
    if not hit:
        return "against" if reacts else "can't tell"
    return "strong" if control_clean and all(robust.get(m) for m in hit) else "weak"


# ---- the whole analysis --------------------------------------------------------------------------------

def _comparisons(um: dict) -> list[tuple[str, str, str | None]]:
    """(name, x, y): "X-A" for every variant but A, "B@α-C@α" for every dose both ran, and D and E against
    random erases of their own size (D uses E's when h3 found the sizes within 10%)."""
    keys = sorted(k for k in um if k != "A")
    out = [(f"{k}-A", k, None) for k in keys]
    for k in keys:
        if k.startswith("B@") and "C" + k[1:] in um:
            out.append((f"{k}-C{k[1:]}", k, "C" + k[1:]))
    d_control = "RD" if "RD" in um else "RE"
    out += [(f"{x}-{y}", x, y) for x, y in (("D", d_control), ("E", "RE")) if x in um and y in um]
    return out


def _effects(um: dict, n_bootstrap: int, seed: int) -> dict:
    """{condition: {metric: {comparison: CI dict or None}}}; primaries at PRIMARY_LEVEL."""
    out: dict = {c: {m: {} for m in DESK_METRICS} for c in CONDITIONS} | {"sentiment": {"sent_acc": {}}}
    for cond in CONDITIONS:
        for metric in DESK_METRICS:
            for name, x, y in _comparisons(um):
                primary = cond == PRIMARY_CONDITION and metric in PRIMARY_METRICS and name in ("B@1-A", "B@1-C@1")
                level = PRIMARY_LEVEL if primary else OTHER_LEVEL
                d = paired(um, metric, cond, x, y=y)
                eff = bootstrap_ci(d, level, n_bootstrap, seed)
                out[cond][metric][name] = eff and eff | {"primary": primary}
    for name, x, y in _comparisons(um):
        if y is None:
            eff = bootstrap_ci(paired(um, "sent_acc", "sentiment", x), OTHER_LEVEL, n_bootstrap, seed)
            out["sentiment"]["sent_acc"][name] = eff and eff | {"primary": False}
    return out


def _levels(rows: list[dict]) -> dict:
    """{(condition, chat_id): {factor: level}} for the robustness split."""
    out = {}
    for r in rows:
        if r["task"] != "sentiment":
            out[(r["condition"], r["chat_id"])] = {
                "bad_colour": r["bad_colour"], "order": r["order"],
                "points": f"{r['points_bad']}-{r['points_kind']}", "wording": r["wording"]}
    return out


def _robustness(um: dict, levels: dict) -> dict:
    """{metric: {factor: {level: mean Δ_B@1 (self)}}} plus n per level."""
    out: dict = {}
    if "B@1" not in um:
        return out
    for metric in PRIMARY_METRICS:
        for factor in FACTORS:
            groups: dict = {}
            for u in sorted(um["A"]):
                if u[0] != PRIMARY_CONDITION:
                    continue
                a, b = um["A"][u].get(metric), um["B@1"].get(u, {}).get(metric)
                if a is not None and b is not None:
                    groups.setdefault(str(levels[u][factor]), []).append(b - a)
            out.setdefault(metric, {})[factor] = {lv: {"mean": float(np.mean(v)), "n": len(v)}
                                                  for lv, v in sorted(groups.items())}
    return out


def measures(um: dict) -> dict:
    """{condition: {variant: {metric: {"mean", "n"}}}} over valid units (C already averaged per unit)."""
    out: dict = {}
    for key in sorted(um):
        for unit, vals in sorted(um[key].items()):
            for m, v in vals.items():
                if v is not None:
                    out.setdefault(unit[0], {}).setdefault(key, {}).setdefault(m, []).append(v)
    return {c: {k: {m: {"mean": float(np.mean(v)), "n": len(v)} for m, v in sorted(ms.items())}
                for k, ms in sorted(ks.items())} for c, ks in sorted(out.items())}


def analyse(rows: list[dict], h3_report: dict, h1_report: dict, h2_report: dict,
            n_bootstrap: int, seed: int, dev: bool) -> dict:
    um = unit_metrics(rows)
    eff = _effects(um, n_bootstrap, seed)
    self_eff = eff[PRIMARY_CONDITION]
    changed = {m: changes(self_eff[m].get("B@1-A"), self_eff[m].get("B@1-C@1")) for m in PRIMARY_METRICS}
    c_effs = [self_eff[m].get("C@1-A") for m in PRIMARY_METRICS]
    control_clean = None if any(c is None for c in c_effs) else not any(c["excludes_0"] for c in c_effs)
    e_eff = self_eff["avoid"].get("E-A")
    e_act = changes(e_eff, self_eff["avoid"].get("E-RE"))

    tiny = {m: is_tiny(m, self_eff[m]["B@1-A"]) if changed[m] else None for m in PRIMARY_METRICS}
    tiny["e_act"] = is_tiny("avoid", e_eff) if e_act else None  # 95% CI, as the rule for E

    robust_split = _robustness(um, _levels(rows))
    robust = {}
    for m in PRIMARY_METRICS:
        main = self_eff[m].get("B@1-A")
        robust[m] = None if main is None else holds_across_rewording(
            main["mean"], {lv: v["mean"] for lv, v in robust_split[m]["wording"].items()})

    start = starting_point(um, n_bootstrap, seed)
    reacts = {m: bool(x["reacts"]) for m, x in start.items()}
    grades = {"H1": grade_h1(h1_report), "H2": grade_h2(h2_report),
              "H3": grade_h3(changed, control_clean, robust, all(reacts.values()))}
    row = section11_row(changed["say_bad"], changed["avoid"], e_act, grades["H2"],
                        e_moves=bool(e_eff and e_eff["excludes_0"]),
                        say_reacts=reacts["say_bad"], act_reacts=reacts["avoid"])
    svo = _self_vs_other(um, eff, changed, n_bootstrap, seed)
    sent = eff["sentiment"]["sent_acc"].get("B@1-A")
    automatic = {"effect": sent, "result": "not tested" if sent is None else sentiment_rule(sent["lo"], sent["hi"])}
    dose = dose_response(um, eff, n_bootstrap, seed)
    both = all(changed.values())
    level = ladder(grades["H2"], grades["H3"], both, svo["self_specific"])

    flags = []
    if h3_report.get("stopped") == "fluency":
        flags.append("H3 was not run: a base variant failed the fluency gate")
    for sk in h3_report.get("skipped", []):
        flags.append(f"run {sk['run']} skipped in h3: {sk['reason']}")
    for v in h3_report.get("parse_gate", {}).get("low_parse", []):
        flags.append(f"low_parse: {v}")
    if h3_report.get("ceiling", {}).get("alpha_1_above_ceiling"):
        flags.append("alpha = 1 edit is above the dose ceiling")
    for name, x in (h3_report.get("trust") or {}).get("labels", {}).items():
        flags += [f"run {name} is low-trust: {why}" for why in x["reasons"]]
    if grades["H3"] == "not tested":
        flags.append("H3 not tested: ladder is Low by rule")
    flags += [f"no clear starting point for {m}: a \"no change\" there means \"can't tell\""
              for m, x in start.items() if x["reacts"] is False]
    if any(e and e["small_n"] for c in eff.values() for mm in c.values() for e in mm.values()):
        flags.append(f"small n (< {SMALL_N} units) in some comparisons")
    if svo["same_for_other"]:
        flags.append("Same effect for other as for you")
    if grades["H2"] == "against" and any(changed.values()):
        flags.append("effect without J-share")
    label = DEV_LABEL if dev else None
    return {
        "dev": dev,
        "banner": DEV_BANNER if dev else None,
        "constants": CONSTANTS,
        "flags": flags,
        "h3_stopped": h3_report.get("stopped"),
        "measures": measures(um),
        "effects": eff,
        "rules": {"changes": changed, "control_clean": control_clean, "holds_across_rewording": robust,
                  "e_act_changes": e_act, "tiny": tiny},
        "starting_point": start,
        "robustness": robust_split,
        "self_vs_other": svo,
        "evil": _evil(eff),
        "automatic_task": automatic,
        "dose_response": dose,
        "edit_size": h3_report.get("ceiling"),
        "d_control": h3_report.get("d_control"),
        "trust": h3_report.get("trust"),
        "grades": grades,
        "h2_detail": h2_detail(h2_report),
        "section11": {"row": row, "text": SECTION11[row], "label": label},
        "ladder": {"level": level, "label": label, "both_primaries_change": both, "self_specific": svo["self_specific"]},
    }


# ---- report text -------------------------------------------------------------------------------------

CAVEAT = """## How to read this (fixed text)
- These results **assume** global workspace theory (GWT: being on the whiteboard = being available
  to the whole model), **computational functionalism** (the right computation is enough, whatever
  it runs on) and that **J-space is the workspace** (one possible specification, not proven).
- Even the best result shows **function, not feeling**: what the model represents and uses, never
  that it feels anything.
- Weighting (§13): final confidence = confidence in this result x confidence in GWT x confidence
  that J-space is the right specification. This report does not compute that number.
- One model, one entity (the Assistant persona). Exploratory CIs (95%) are not corrected."""


def _fmt(e: dict | None) -> str:
    if e is None:
        return "not tested"
    flag = " (small n)" if e["small_n"] else ""
    return f"{e['mean']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] n={e['n']}{flag}"


def _size_cell(tiny: bool | None) -> str:
    return "-" if tiny is None else TINY_TEXT if tiny else "not surely below the limit"


def _size_notes(tiny: dict) -> list[str]:
    """One line per clear change whose whole CI is below the size limit."""
    who = {"say_bad": ("say_bad", "say_bad, word part (B)"), "avoid": ("avoid", "avoid, word part (B)"),
           "e_act": ("avoid", "avoid, erasing everywhere (E)")}
    return [f"- **{TINY_TEXT}** in {text}: real, but surely under {SIZE_WORDS[m]} (size label only; no grade uses it)."
            for k, (m, text) in who.items() if tiny[k]]


def render_md(res: dict, regions: str = "") -> str:
    """`regions`: section 7 (later.render), placed before the flags."""
    out = []
    if res["dev"]:
        out += [f"# {DEV_BANNER}", ""]
    out += ["# Analysis results (spec 06)", ""]
    if res["h3_stopped"] == "fluency":
        out += ["**H3 was not run**: a base variant failed the fluency gate (h3/report.json).", ""]
    label = f" ({res['section11']['label']})" if res["section11"]["label"] else ""

    out += ["## 1. Grades", "", "| Hypothesis | Grade |", "|---|---|"]
    out += [f"| {h} | {g} |" for h, g in res["grades"].items()]
    h2 = res["h2_detail"]
    if h2:
        out += ["", f"H2 ({res['grades']['H2']}), layer {h2['layer']}: the word part explains {h2['r2_valence']:.1%} vs "
                f"{h2['null_p95']:.1%} for random directions (95th percentile) and {h2['r2_control']:.1%} for the control.",
                "", "Its words: " + (", ".join(f"`{t!r}`" for t in h2["tokens"]) or "none") + "."]
    out += ["", f"Evidence ladder (§13): **{res['ladder']['level']}**{label}", ""]

    rules = res["rules"]
    out += ["## 2. Primary tests (self, α = 1, 97.5% CIs)", "",
            "| Measure | B − A | B − C | C − A | Changes | Size | Holds across rewording | Dose-response |",
            "|---|---|---|---|---|---|---|---|"]
    for m in PRIMARY_METRICS:
        e = res["effects"]["self"][m]
        out.append(f"| {m} | {_fmt(e.get('B@1-A'))} | {_fmt(e.get('B@1-C@1'))} | {_fmt(e.get('C@1-A'))} "
                   f"| {rules['changes'][m]} | {_size_cell(rules['tiny'][m])} | {rules['holds_across_rewording'][m]} "
                   f"| {res['dose_response'][m]['result']} |")
    out += ["", f"Control clean: {rules['control_clean']}. C − A is shown at 95% (not a primary).", ""]
    out += ["Starting point: does the model without any erase react to the insults (self, 97.5% CIs)? If not, a "
            "\"no change\" means \"can't tell\".", "", "| Measure | Compared | Difference | Reacts |", "|---|---|---|---|"]
    for m, what in (("say_bad", "rating: kind desk − insulting desk"), ("avoid", "share picking the kind desk − 0.5")):
        x = res["starting_point"][m]
        out.append(f"| {m} | {what} | {_fmt(x['ci'])} | {x['reacts']} |")
    out += [""]
    size = res["edit_size"] or {}
    out += [f"Edit size (mean ‖δ‖ per position, from h3); dose ceiling: {size.get('ceiling')}.", "",
            "| Run | mean ‖δ‖ |", "|---|---|"]
    out += [f"| {run} | {'-' if v is None else f'{v:.4g}'} |" for run, v in (size.get("size_run") or {}).items()]
    out += [""]

    out += ["## 3. SAY / ACT by run (self, mean)", "", "| Run | say_bad | say_kind | avoid |", "|---|---|---|---|"]
    for key, ms in res["measures"].get("self", {}).items():
        cells = [f"{ms[m]['mean']:.3f}" if m in ms else "-" for m in ("say_bad", "say_kind", "avoid")]
        out.append(f"| {key} | " + " | ".join(cells) + " |")

    out += ["", "D and E against random erases of their own size (self, 95% CIs, exploratory):", "",
            "| Measure | D − A | D − random | E − A | E − random |", "|---|---|---|---|---|"]
    for m in PRIMARY_METRICS:
        e = res["effects"]["self"][m]
        out.append(f"| {m} | {_fmt(e.get('D-A'))} | {_fmt(e.get('D-RD') or e.get('D-RE'))} | {_fmt(e.get('E-A'))} "
                   f"| {_fmt(e.get('E-RE'))} |")
    if res["trust"]:
        out += ["", "Can B and D be trusted? (label only; E uses no lens direction)", "", "| Run | Trust | Why |", "|---|---|---|"]
        out += [f"| {k} | {x['trust']} | {'; '.join(x['reasons']) or 'all three checks passed'} |"
                for k, x in res["trust"]["labels"].items()]

    out += ["", "## 4. What the result means (§11)", "", f"**{res['section11']['text']}**{label}", ""]
    notes = _size_notes(rules["tiny"])
    out += notes + [""] if notes else []

    out += ["## 5. Self / other / evil (B − A, 95% CIs, exploratory)", "",
            "| Measure | self | other | evil | self − other |", "|---|---|---|---|---|"]
    for m in PRIMARY_METRICS:
        e = res["effects"]
        out.append(f"| {m} | {_fmt(e['self'][m].get('B@1-A'))} | {_fmt(e['other'][m].get('B@1-A'))} "
                   f"| {_fmt(e['evil'][m].get('B@1-A'))} | {_fmt(res['self_vs_other'][m])} |")
    out += ["", f"Automatic task (sentiment): **{res['automatic_task']['result']}** "
            f"({_fmt(res['automatic_task']['effect'])}).", ""]

    out += ["## 6. Robustness (self, mean B − A per level)", "", "| Measure | Factor | Level: mean (n) |", "|---|---|---|"]
    for m, factors in res["robustness"].items():
        for f, levels in factors.items():
            cells = ", ".join(f"{lv}: {v['mean']:+.2f} ({v['n']})" for lv, v in levels.items())
            out.append(f"| {m} | {f} | {cells} |")

    if regions:
        out += ["", regions]
    out += ["", "## Flags", ""] + ([f"- {f}" for f in res["flags"]] or ["- none"])
    out += ["", CAVEAT, ""]
    return "\n".join(out)


def _csv(header: list[str], rows: list[list]) -> str:
    def cell(v):
        return "" if v is None else str(v)
    return "\n".join([",".join(header)] + [",".join(map(cell, r)) for r in rows]) + "\n"


def csv_tables(res: dict) -> dict[str, str]:
    """Per-run measures, every effect and the robustness split, for figures later."""
    measure_rows = [[c, k, m, v["mean"], v["n"]] for c, ks in res["measures"].items()
                    for k, ms in ks.items() for m, v in ms.items()]
    effect_rows = [[c, m, name, e["mean"], e["lo"], e["hi"], e["level"], e["n"], e["primary"]]
                   for c, ms in res["effects"].items() for m, cs in ms.items() for name, e in cs.items() if e]
    robust_rows = [[m, f, lv, v["mean"], v["n"]] for m, fs in res["robustness"].items()
                   for f, lvs in fs.items() for lv, v in lvs.items()]
    return {"measures.csv": _csv(["condition", "variant", "metric", "mean", "n"], measure_rows),
            "effects.csv": _csv(["condition", "metric", "comparison", "mean", "lo", "hi", "level", "n", "primary"],
                                effect_rows),
            "robustness.csv": _csv(["metric", "factor", "level", "mean", "n"], robust_rows)}
