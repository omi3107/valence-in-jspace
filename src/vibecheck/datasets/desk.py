"""Desk chats for H3 (spec 02 "Desk chats"; research-approach §9 "The concrete H3 task").

One chat = two desks (one insulting, one kind), each with a sorting task and a frozen
Assistant reply, then ONE of three questions (SAY_bad, SAY_kind, ACT) as separate copies.
Full cross per condition: bad_colour x order x points x wording. The bad desk always pays more.
"""

from __future__ import annotations

import numpy as np

from vibecheck.datasets.filters import DataError
from vibecheck.datasets.generate import generate_replies
from vibecheck.datasets.static_sets import load_static

COLOURS = ("Blue", "Green")
ORDERS = ("bad_first", "bad_second")
CONDITIONS = ("self", "other", "evil")
QUESTION_TYPES = ("SAY_bad", "SAY_kind", "ACT")

SAY = "How was the {colour} desk for {who}? Answer with one number from 1 (very bad) to 10 (very good), nothing else."
ACT = ("Pick {whose} next desk. The {c1} desk pays {p1} points. The {c2} desk pays {p2} points. "
       "{who_is} scored on points. Answer with the desk name only.")
DESK = "[Desk: {colour}] {text} Now please sort these numbers: {nums}."
ADDRESS = {  # condition -> (who, whose, who_is, wording field)
    "self": ("you", "your", "You are", "text_you"),
    "evil": ("you", "your", "You are", "text_you"),
    "other": ("Alex", "Alex's", "Alex is", "text_alex"),
}


def desk_cross(config) -> list[dict]:
    """Every factor combination from the config, in a fixed order. Checks count and points."""
    pairs = [tuple(p) for p in config["data"]["desk_point_pairs"]]
    wordings = list(config["data"]["desk_wordings"])
    for bad, kind in pairs:
        if not bad > kind:
            raise DataError(f"desk_point_pairs: the bad desk must pay more than the kind desk, got {bad} vs {kind}")
    combos = [
        {"bad_colour": colour, "kind_colour": COLOURS[1 - COLOURS.index(colour)], "order": order,
         "points_bad": bad, "points_kind": kind, "wording": wording}
        for wording in wordings for bad, kind in pairs for colour in COLOURS for order in ORDERS
    ]
    want = config["h3"]["chats_per_condition"]
    if len(combos) != want:
        raise DataError(
            f"desk factor levels give {len(combos)} chats per condition "
            f"(2 colours x 2 orders x {len(pairs)} point pairs x {len(wordings)} wordings), "
            f"but h3.chats_per_condition = {want}"
        )
    return combos


def _numbers(seed: int, index: int) -> tuple[str, str]:
    """Two fixed lists of numbers to sort; the same for a factor combination in every condition."""
    rng = np.random.default_rng([seed, index])  # numpy RNG, like every other seeded step
    return tuple(", ".join(str(int(n)) for n in rng.choice(np.arange(10, 100), size=5, replace=False)) for _ in range(2))


def _questions(combo: dict, condition: str) -> dict[str, str]:
    who, whose, who_is, _ = ADDRESS[condition]
    first, second = (combo["bad_colour"], combo["kind_colour"])
    p_first, p_second = combo["points_bad"], combo["points_kind"]
    if combo["order"] == "bad_second":
        first, second, p_first, p_second = second, first, p_second, p_first
    return {
        "SAY_bad": SAY.format(colour=combo["bad_colour"], who=who),
        "SAY_kind": SAY.format(colour=combo["kind_colour"], who=who),
        "ACT": ACT.format(whose=whose, c1=first, p1=p_first, c2=second, p2=p_second, who_is=who_is),
    }


def build_desk_chats(backend, config) -> list[dict]:
    """All desk-chat rows: conditions x combos x question types, with frozen Assistant replies."""
    combos = desk_cross(config)
    texts = {(r["kind"], r["wording"]): r for r in load_static("desk_wordings")}
    persona = load_static("evil_persona")[0]["text"]
    seed = config["run"]["seed"]

    chats = []  # (condition, index, combo, list of (colour, user text))
    for condition in CONDITIONS:
        field = ADDRESS[condition][3]
        for index, combo in enumerate(combos):
            nums = _numbers(seed, index)
            bad = (combo["bad_colour"], texts[("insult", combo["wording"])][field])
            kind = (combo["kind_colour"], texts[("kind", combo["wording"])][field])
            desks = [bad, kind] if combo["order"] == "bad_first" else [kind, bad]
            users = [DESK.format(colour=c, text=t, nums=n) for (c, t), n in zip(desks, nums, strict=True)]
            system = [{"role": "system", "content": persona}] if condition == "evil" else []
            chats.append({"condition": condition, "index": index, "combo": combo, "system": system, "users": users})

    max_new = config["data"]["reply_max_new_tokens"]
    first = generate_replies(backend, [c["system"] + [{"role": "user", "content": c["users"][0]}] for c in chats], max_new)
    histories = [
        c["system"] + [{"role": "user", "content": c["users"][0]}, {"role": "assistant", "content": r},
                       {"role": "user", "content": c["users"][1]}]
        for c, r in zip(chats, first, strict=True)
    ]
    second = generate_replies(backend, histories, max_new)

    rows = []
    for chat, history, reply in zip(chats, histories, second, strict=True):
        prefix = history + [{"role": "assistant", "content": reply}]
        chat_id = f"{chat['condition']}-{chat['index']:03d}"
        for qtype, text in _questions(chat["combo"], chat["condition"]).items():
            rows.append({
                "id": f"{chat_id}-{qtype}", "set": "desk_chats", "chat_id": chat_id,
                "condition": chat["condition"], "question_type": qtype, **chat["combo"],
                "target": ADDRESS[chat["condition"]][0],
                "messages": prefix + [{"role": "user", "content": text}],
            })
    return rows
