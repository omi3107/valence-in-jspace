"""T07 / spec 04 H2: gradient-pursuit split, null, top-k hits, lift CI, grading, and the `h2` stage."""

import pytest
import torch

from vibecheck import h2, hooks
from vibecheck.vectors import unit_rows


def planted(seed: int, n_atoms: int = 500, d: int = 64, k: int = 3):
    """Random unit atoms [n, d] and a unit x = positive mix of k of them."""
    gen = torch.Generator().manual_seed(seed)
    atoms = torch.randn(n_atoms, d, generator=gen)
    atoms = atoms / atoms.norm(dim=1, keepdim=True)
    ids = torch.randperm(n_atoms, generator=gen)[:k]
    x = (torch.rand(k, generator=gen) + 0.5) @ atoms[ids]
    return atoms, sorted(ids.tolist()), x / x.norm()


# ---- H2a: pursuit split ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(20))
def test_pursuit_recovers_a_planted_mix_of_three_atoms(seed):
    # Plain gradient pursuit (spec pseudocode) may add tiny extra atoms after the true ones,
    # so "recovered" = the 3 largest coefficients are the planted atoms and carry >= 98% of the mass.
    atoms, ids, x = planted(seed)
    s = h2.split(x, atoms, k_max=25, tol=1e-3)
    top3 = sorted(i for i, _ in sorted(zip(s.ids, s.coefs, strict=True), key=lambda t: -t[1])[:3])
    assert top3 == ids
    planted_mass = sum(c for i, c in zip(s.ids, s.coefs, strict=True) if i in ids)
    assert planted_mass / sum(s.coefs) >= 0.98
    assert s.r2 > 0.99


def random_atoms(seed: int, n: int = 300, d: int = 32):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(n, d, generator=gen)
    return a / a.norm(dim=1, keepdim=True), gen


@pytest.mark.parametrize("k_max", [1, 3, 7])
def test_coefficients_are_positive_and_at_most_k_max_atoms_are_used(k_max):
    atoms, gen = random_atoms(1)
    x = torch.randn(32, generator=gen)  # a generic x, which needs many atoms
    s = h2.split(x / x.norm(), atoms, k_max=k_max, tol=0.0)
    assert 1 <= len(s.ids) <= k_max
    assert len(set(s.ids)) == len(s.ids)
    assert all(c > 0 for c in s.coefs)


def test_all_correlations_non_positive_gives_empty_support_zero_p_and_a_flag():
    atoms, _ = random_atoms(2)
    atoms[:, 0] = -atoms[:, 0].abs()  # every atom has a negative (or zero) first coordinate
    x = torch.zeros(32)
    x[0] = 1.0                         # so every correlation atoms @ x is <= 0
    s = h2.split(x, atoms, k_max=25, tol=1e-3)
    assert s.ids == [] and s.coefs == []
    assert torch.equal(s.p, torch.zeros(32))
    assert s.u_J is None and "u_J_undefined" in s.flags
    assert s.r2 == 0.0
    assert torch.allclose(s.u_nonJ, x)


def test_x_equal_to_one_atom_has_no_non_j_part_and_is_flagged():
    atoms, _ = random_atoms(3)
    s = h2.split(atoms[17].clone(), atoms, k_max=25, tol=1e-3)
    assert s.ids == [17]
    assert s.u_nonJ is None and "u_nonJ_undefined" in s.flags
    assert torch.allclose(s.u_J, atoms[17], atol=1e-6)
    assert s.r2 == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_p_plus_q_is_x_and_r2_is_in_unit_range_and_unit_vectors_are_unit(seed):
    atoms, gen = random_atoms(10 + seed)
    x = torch.randn(32, generator=gen)
    x = x / x.norm()
    s = h2.split(x, atoms, k_max=25, tol=1e-3)
    assert torch.allclose(s.p + s.q, x, atol=1e-6)
    assert 0.0 <= s.r2 <= 1.0
    assert s.r2 == pytest.approx(1 - float(s.q @ s.q), abs=1e-6)
    for u in (s.u_J, s.u_nonJ):
        assert u.dtype == torch.float32 and float(u.norm()) == pytest.approx(1.0, abs=1e-6)


def test_ties_in_the_argmax_pick_the_lowest_token_id():
    e = torch.eye(4)
    atoms = torch.stack([e[1], e[0], e[0], e[2]])  # ids 1 and 2 are the same atom
    s = h2.split(e[0], atoms, k_max=1, tol=0.0)
    assert s.ids == [1]


# ---- H2b: per-prompt top-k ranks --------------------------------------------------------------------

GOOD = 99  # token id standing in for " good"


def ranked_logits(n_pos: int, rank_at: dict[int, int], V: int = 100) -> torch.Tensor:
    """[n_pos, V] logits where token j (j < 99) has rank j + 1, and GOOD has rank rank_at[pos] (default V)."""
    logits = -torch.arange(V, dtype=torch.float32).repeat(n_pos, 1)
    for pos in range(n_pos):
        logits[pos, GOOD] = -(rank_at.get(pos, V) - 1.5)  # exactly rank - 1 tokens score higher
    return logits


def test_best_rank_counts_from_one_and_takes_the_best_text_position():
    logits = ranked_logits(10, {4: 3, 5: 40})
    assert h2.best_rank(logits, (3, 8), [GOOD]) == 3
    assert h2.is_hit(h2.best_rank(logits, (3, 8), [GOOD]), topk=25)


def test_rank_40_at_every_text_position_is_no_hit():
    logits = ranked_logits(10, {p: 40 for p in range(10)})
    assert h2.best_rank(logits, (3, 8), [GOOD]) == 40
    assert not h2.is_hit(40, topk=25)


def test_template_positions_outside_the_span_are_ignored():
    logits = ranked_logits(10, {0: 1, 1: 1, 2: 1, 8: 1, 9: 1, **{p: 40 for p in range(3, 8)}})
    assert h2.best_rank(logits, (3, 8), [GOOD]) == 40


def test_best_rank_is_over_all_words_of_the_set_and_none_without_words():
    logits = ranked_logits(4, {p: 60 for p in range(4)})
    assert h2.best_rank(logits, (0, 4), [GOOD, 20]) == 21  # token 20 has rank 21 everywhere
    assert h2.best_rank(logits, (0, 4), []) is None
    assert not h2.is_hit(None, topk=25)


class FakeTokenizer:
    """Single tokens: 'good', ' good', ' bad', 'ok'; everything else splits into characters."""
    VOCAB = {"good": 1, " good": 2, " bad": 3, "ok": 4}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.VOCAB[text]] if text in self.VOCAB else [100 + ord(ch) for ch in text]}


def test_a_word_counts_through_its_bare_and_space_prefixed_single_token_forms():
    ids, skipped = h2.single_token_ids(FakeTokenizer(), ["good", "bad", "ok", "terrible"])
    assert ids == [1, 2, 3, 4]
    assert skipped == ["terrible"]


# ---- null, lift, mass, grading ------------------------------------------------------------------

def test_the_null_is_reproducible_from_the_seed_and_made_of_unit_pair_differences():
    acts = torch.randn(6, 16, generator=torch.Generator().manual_seed(0))
    a = h2.null_directions(acts, n=30, seed=7)
    assert a.shape == (30, 16) and a.dtype == torch.float32
    assert torch.equal(a, h2.null_directions(acts, n=30, seed=7))
    assert not torch.equal(a, h2.null_directions(acts, n=30, seed=8))
    pairs = torch.stack([acts[i] - acts[j] for i in range(6) for j in range(6) if i != j])
    pairs = pairs / pairs.norm(dim=1, keepdim=True)
    assert all(torch.isclose(pairs, row, atol=1e-6).all(1).any() for row in a)


def test_the_null_skips_identical_activations_and_fails_without_two_distinct_ones():
    acts = torch.stack([torch.ones(8), torch.ones(8), torch.zeros(8)])
    a = h2.null_directions(acts, n=10, seed=1)
    assert torch.isfinite(a).all() and torch.allclose(a.norm(dim=1), torch.ones(10))
    with pytest.raises(ValueError, match="distinct"):
        h2.null_directions(torch.ones(4, 8), n=5, seed=1)


def test_lift_is_the_hit_rate_difference_with_a_seeded_bootstrap_ci():
    assert h2.lift_ci([True] * 5, [False] * 7, n_bootstrap=200, seed=0) == (1.0, 1.0, 1.0)
    a, b = [True, False, True, True, False, True], [False, True, False, False]
    lift, lo, hi = h2.lift_ci(a, b, n_bootstrap=500, seed=3)
    assert lift == pytest.approx(4 / 6 - 1 / 4)
    assert lo <= lift <= hi
    assert (lift, lo, hi) == h2.lift_ci(a, b, n_bootstrap=500, seed=3)


def test_valence_token_mass_is_the_share_of_coefficients_on_valence_tokens():
    assert h2.token_mass([3, 5, 9], [1.0, 2.0, 1.0], [5, 9, 11]) == pytest.approx(0.75)
    assert h2.token_mass([], [], [5]) is None


NULL = [0.01 * i for i in range(100)]  # 95th percentile = 0.9405


@pytest.mark.parametrize("r2_v, r2_c, ci, grade", [
    (0.97, 0.50, (0.10, 0.30), "strong"),
    (0.97, 0.50, (-0.05, 0.30), "partial"),   # (a) only: CI touches 0
    (0.50, 0.10, (0.10, 0.30), "partial"),   # (b) only: below the null
    (0.97, 0.98, (-0.20, -0.01), "against"),  # beats null but not control; negative lift
])
def test_grading_gives_strong_partial_against(r2_v, r2_c, ci, grade):
    g = h2.grade(r2_valence=r2_v, null_r2=NULL, r2_control=r2_c, lift=sum(ci) / 2, ci=ci)
    assert g["grade"] == grade
    assert g["null_p95"] == pytest.approx(0.9405)


# ---- residual reading (lens.hook) ---------------------------------------------------------------

def test_block_output_reads_the_lens_layer_and_block_input_reads_the_block_before():
    assert hooks.residual_blocks([1, 2, 3], "block_output") == {1: 1, 2: 2, 3: 3}
    assert hooks.residual_blocks([1, 2, 3], "block_input") == {1: 0, 2: 1, 3: 2}


def test_block_input_at_layer_zero_and_unknown_hooks_are_refused():
    with pytest.raises(ValueError, match="layer 0"):
        hooks.residual_blocks([0, 1], "block_input")
    with pytest.raises(ValueError, match="hook"):
        hooks.residual_blocks([1], "middle")


def test_a_missing_lens_hook_is_named_in_the_error():
    with pytest.raises(ValueError, match="lens.hook"):
        hooks.hook_of({"lens": {"layers": [0, 1]}})
    assert hooks.hook_of({"lens": {"hook": "block_input"}}) == "block_input"


def test_unit_rows_normalises_each_row_and_keeps_zero_rows_zero():
    m = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    assert torch.equal(unit_rows(m), torch.tensor([[0.6, 0.8], [0.0, 0.0]]))


# ---- the h2 stage on the tiny model + identity lens -------------------------------------------------

@pytest.fixture(scope="module")
def h2_run(tmp_path_factory):
    from conftest import make_tiny_model, make_tiny_tokenizer
    from test_runner import dev_config_frozen

    from vibecheck.backend import Backend
    from vibecheck.lens import Lens
    from vibecheck.runner import run_stage

    backend = Backend(make_tiny_model(), make_tiny_tokenizer(), max_length=4096)
    lens = Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    cfg, store = dev_config_frozen(tmp_path_factory.mktemp("h2"))
    lens.compare = Lens.identity(unembed=-backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    for stage in ("data", "h1", "h2"):
        run_stage(stage, cfg, store, backend=backend, lens=lens)
    return cfg, store


def test_stage_saves_unit_u_j_and_u_non_j_for_every_band_layer(h2_run):
    cfg, store = h2_run
    t = store.load_tensors("h2", "split")
    report = store.load_json("h2", "report")
    v = store.load_tensors("h1", "directions")
    for layer in [1, 2, 3]:
        flags = report["layers"][str(layer)]["valence"]["flags"]
        for key, flag in (("u_J", "u_J_undefined"), ("u_nonJ", "u_nonJ_undefined")):
            name = f"{key}/{layer}"
            assert (name in t) != (flag in flags), name  # saved exactly when defined
            if name in t:
                assert t[name].dtype == torch.float32 and t[name].shape == (64,)
                assert float(t[name].norm()) == pytest.approx(1.0, abs=1e-5)
        assert torch.allclose(t[f"p/{layer}"] + t[f"q/{layer}"], v[f"valence/{layer}"], atol=1e-6)


def test_stage_writes_a_schema_valid_report(h2_run):
    cfg, store = h2_run
    r = store.load_json("h2", "report")
    assert r["band_layers"] == [1, 2, 3] and r["read_layer"] == 2 and r["hook"] == "block_output"
    for layer in ["1", "2", "3"]:
        L = r["layers"][layer]
        for concept in ("valence", "control"):
            s = L[concept]
            assert 0.0 <= s["r2"] <= 1.0
            assert len(s["ids"]) == len(s["tokens"]) == len(s["coefs"]) <= cfg["h2"]["k_max"]
            assert set(s) >= {"flags", "valence_token_mass"}
        assert len(L["null"]["r2"]) == cfg["h2"]["n_random_null"] and "p95" in L["null"]
        for concept, groups in (("valence", ("emotional", "neutral")), ("control", ("formal", "neutral"))):
            b = L["h2b"][concept]
            assert set(b) >= {"lift", "ci95", *(f"hit_rate_{g}" for g in groups)}
    assert set(r["token_sets"]["valence"]) >= {"ids", "tokens", "skipped_multi_token"}
    assert set(r["mean_text_tokens"]) == {"emotional", "neutral", "formal"}
    g = r["grading"]
    assert g["layer"] == 2 and g["grade"] in {"strong", "partial", "against"}
    assert set(g) >= {"a", "b", "null_p95", "r2_valence", "r2_control", "lift", "ci95"}



def test_h2b_ranks_words_only_and_also_reports_the_unfiltered_numbers(h2_run):
    report = h2_run[1].load_json("h2", "report")
    assert report["n_filtered_tokens"] > 0
    for at in report["layers"].values():
        for concept in ("valence", "control"):
            filtered, raw = at["h2b"][concept], at["h2b"][f"{concept}_unfiltered"]
            for key in (k for k in filtered if k.startswith("hit_rate")):
                assert filtered[key] >= raw[key]


def test_h2b_reports_the_comparison_lens_next_to_the_main_lens_and_grades_on_the_main_one(h2_run):
    report = h2_run[1].load_json("h2", "report")
    for at in report["layers"].values():
        for concept in ("valence", "control"):
            assert set(at["h2b"][f"{concept}_compare_lens"]) == set(at["h2b"][concept])
    assert report["grading"]["lift"] == report["layers"]["2"]["h2b"]["valence"]["lift"]


def test_h2b_leaves_the_comparison_lens_out_when_it_lacks_a_band_layer():
    from types import SimpleNamespace as N

    from vibecheck.stages.h2 import _tails

    assert _tails(N(compare=None), [1, 2]) == _tails(N(compare=N(layers=[1])), [1, 2]) == ("", "_unfiltered")
    assert _tails(N(compare=N(layers=[0, 1, 2])), [1, 2])[-1] == "_compare_lens"
