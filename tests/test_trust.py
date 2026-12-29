"""Trust checks for runs B and D (spec 05, researcher 2026-12-29): later layers, stability, lens gate."""

import numpy as np
import pytest
import torch

from vibecheck import trust

NB, SEED = 400, 3


def shares(**signal):
    """{run: (60 emotional shares, 60 neutral shares)} with the given emotional-minus-neutral signal."""
    rng = np.random.default_rng(0)  # each run has its own noise (mean exactly 0), so tiny gaps aren't "clear"

    def noise():
        x = rng.normal(0, 0.05, 60)
        return x - x.mean()

    return {run: (0.1 + s + noise(), 0.1 + noise()) for run, s in signal.items()}


def check(control="RD", **signal):
    return trust.later_layers(shares(**signal), d_control=control, n_bootstrap=NB, seed=SEED)


GOOD = {"A": 0.40, "B": 0.10, "C": 0.39, "D": 0.36, "RD": 0.37, "E": 0.05}


# ---- check 1: later layers ----------------------------------------------------------------------------

def test_a_clean_split_passes_for_b_and_d():
    r = check(**GOOD)
    assert r["cant_tell"] is None
    assert r["drop"]["B"] == pytest.approx(0.75) and r["drop"]["D"] == pytest.approx(0.10)
    assert r["B"]["passed"] is True and r["D"]["passed"] is True


@pytest.mark.parametrize("change, why", [
    ({"B": 0.30}, "50%"),                 # drops only 25%
    ({"B": 0.18, "C": 0.17}, "random"),   # drops enough, but random erases of that size do too
])
def test_b_fails_when_the_words_stay_or_random_erases_do_the_same(change, why):
    r = check(**GOOD | change)
    assert r["B"]["passed"] is False and why in r["B"]["reason"] and r["D"]["passed"] is True


@pytest.mark.parametrize("d, rd, passed", [
    (0.36, 0.384, True),   # D 10%, random 4%: small gap
    (0.32, 0.388, False),  # D 20%, random 3%: clear and >= 10 points
    (0.20, 0.36, False),   # D 50%, random 10%
    (0.28, 0.288, None),   # D 30%, random 28%: any erase of that size does this
    (0.28, 0.316, None),   # D 30%, random 21%: gap under 10 points
])
def test_d_fails_only_when_it_removes_clearly_more_than_random_and_by_ten_points(d, rd, passed):
    r = check(**GOOD | {"D": d, "RD": rd})
    assert r["D"]["passed"] is passed and r["B"]["passed"] is True
    assert r["D"]["gap"] == pytest.approx((rd - d) / 0.40)
    why = r["D"]["reason"]
    assert why is None if passed else ("random" in why and why.startswith("can't tell") == (passed is None))


def test_a_ten_point_gap_that_could_be_noise_is_not_a_fail():
    rng = np.random.default_rng(1)
    s = shares(**GOOD)
    s["RD"] = (s["RD"][0] + (lambda x: x - x.mean())(rng.normal(0, 0.6, 60)), s["RD"][1])
    for d, passed in ((0.31, True), (0.28, None)):  # gap >= 10 points but the CI includes 0
        s["D"] = (s["D"][0] - s["D"][0].mean() + 0.1 + d, s["D"][1])
        assert trust.later_layers(s, "RD", NB, SEED)["D"]["passed"] is passed


def test_d_can_be_compared_with_the_random_erases_of_e():
    r = trust.later_layers(shares(A=0.4, B=0.1, C=0.4, D=0.38, RE=0.38, E=0.0), "RE", NB, SEED)
    assert r["D"]["passed"] is True and r["D"]["control"] == "RE"


@pytest.mark.parametrize("change, why", [
    ({"E": 0.30}, "rebuild"),                    # even the whole erase leaves the words
    ({"A": 0.0, "B": 0.0, "D": 0.0}, "nothing"),  # no words to lose in the first place
])
def test_cant_tell_always_says_why(change, why):
    r = check(**GOOD | change)
    assert why in r["cant_tell"]
    assert r["B"] == {"passed": None, "reason": r["cant_tell"]} == r["D"]


def test_a_missing_version_is_named():
    s = shares(**{k: v for k, v in GOOD.items() if k not in ("B", "C")})
    r = trust.later_layers(s, "RD", NB, SEED)
    assert r["B"]["passed"] is None and "not run" in r["B"]["reason"] and r["D"]["passed"] is True


def test_hit_share_is_the_share_of_positions_with_a_wanted_word_in_the_top_k():
    logits = torch.tensor([[5.0, 1, 2, 3], [0, 9, 1, 2], [3, 2, 1, 0]])
    assert trust.hit_share(logits, [0], topk=1) == pytest.approx(2 / 3)
    assert trust.hit_share(logits, [0], topk=3) == pytest.approx(2 / 3)
    assert trust.hit_share(logits, [], topk=3) == 0.0


# ---- check 2: stability ---------------------------------------------------------------------------------

def test_story_halves_are_disjoint_reproducible_and_cover_every_emotion():
    labels = ["joy"] * 5 + ["fear"] * 4
    a, b = trust.story_halves(labels, seed=1)
    assert not set(a) & set(b) and sorted(a + b) == list(range(9))
    assert (a, b) == trust.story_halves(labels, seed=1)
    for half in (a, b):
        assert {labels[i] for i in half} == {"joy", "fear"}
    assert trust.story_halves(["joy", "fear", "fear"], seed=1) is None  # one story can't be halved


def test_stability_is_the_mean_over_the_erased_layers_and_undefined_is_not_solid():
    per = {"1": {"v": 0.9, "u_J": 0.9, "u_nonJ": 0.85}, "2": {"v": 0.9, "u_J": 0.7, "u_nonJ": 0.7},
           "3": {"v": 0.9, "u_J": None, "u_nonJ": 0.9}}
    r = trust.stability(per, [1, 2])
    assert r["u_J"]["mean"] == pytest.approx(0.8) and r["u_J"]["passed"] is True
    assert r["u_nonJ"]["passed"] is False
    assert trust.stability(per, [1, 3])["u_J"]["passed"] is False
    assert trust.stability(None, [1])["u_J"]["passed"] is None


# ---- check 3 and the label ------------------------------------------------------------------------------

def test_lens_gate_uses_the_recorded_pilot_score():
    assert trust.lens_gate(0.50)["passed"] is True and trust.lens_gate(0.49)["passed"] is False
    assert trust.lens_gate(None)["passed"] is None


def test_any_miss_or_cant_tell_gives_low_trust_with_every_reason():
    ok = trust.stability({"1": {"v": 1.0, "u_J": 1.0, "u_nonJ": 0.5}}, [1])
    r = trust.labels(check(**GOOD), ok, trust.lens_gate(0.6))
    assert r["B"] == {"trust": "normal", "reasons": []}
    assert r["D"]["trust"] == "low" and len(r["D"]["reasons"]) == 1
    r = trust.labels(check(**GOOD | {"E": 0.3}), ok, trust.lens_gate(None))
    assert r["B"]["trust"] == "low" and len(r["B"]["reasons"]) == 2
    assert "E" not in r


# ---- on the tiny model -----------------------------------------------------------------------------------

def test_edited_residuals_show_the_erase_downstream_and_leave_the_model_clean(backend):
    from vibecheck.backend import Edit

    prompts = [backend.build_prompt([{"role": "user", "content": "Hello there."}])]
    base = backend.residuals(prompts, [0, 3], positions="all")[0]
    edited = backend.residuals(prompts, [0, 3], positions="all", edit=Edit([1], lambda h, b: h + 1.0))[0]
    assert torch.equal(base[0], edited[0]) and not torch.equal(base[1], edited[1])
    assert torch.equal(backend.residuals(prompts, [0, 3], positions="all")[0], base)
