"""T08: erases for runs A–E, doses, dose ceiling, fluency gate (spec 05)."""

import re

import pytest
import torch

from vibecheck import erases


def toy(seed: int, n: int = 6, d: int = 4):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g), torch.randn(d, generator=g)


# ---- 1–3: the erase operator --------------------------------------------------------------------

def test_erase_sets_the_component_to_neutral_and_leaves_the_orthogonal_part():
    h, u = toy(0)
    Q = (u / u.norm())[:, None]
    m = torch.tensor([0.7])
    out = erases.erase(h, Q, m)
    assert torch.allclose(out @ Q, m.expand(len(h), 1), atol=1e-6)
    P = torch.eye(4) - Q @ Q.T
    assert torch.allclose(out @ P, h @ P, atol=1e-6)


def test_with_zero_mean_the_erase_is_a_plain_projection_and_idempotent():
    h, u = toy(1)
    Q = (u / u.norm())[:, None]
    once = erases.erase(h, Q, torch.zeros(1))
    assert torch.allclose(once @ u, torch.zeros(len(h)), atol=1e-6)  # result ⟂ u
    assert torch.allclose(erases.erase(once, Q, torch.zeros(1)), once, atol=1e-6)
    m = torch.tensor([-0.3])
    assert torch.allclose(erases.erase(erases.erase(h, Q, m), Q, m), erases.erase(h, Q, m), atol=1e-6)


def test_dose_two_mirrors_the_component_around_neutral_and_dose_one_is_the_plain_erase():
    h, u = toy(2)
    Q = (u / u.norm())[:, None]
    m = torch.tensor([0.4])
    assert torch.allclose(erases.erase(h, Q, m, alpha=2.0) @ Q - m, -(h @ Q - m), atol=1e-6)
    assert torch.equal(erases.erase(h, Q, m, alpha=1.0), erases.erase(h, Q, m))


# ---- 4: run E's basis -------------------------------------------------------------------------------

def test_e_erases_the_valence_direction_itself_whatever_the_lens_split(backend):
    """Researcher, 2026-12-28: E = the whole valence signal (word + non-word part together) = v."""
    lens, h = lens_on(backend, [0, 2]), torch.randn(3, 5, 64, generator=torch.Generator().manual_seed(9))
    v, outs = unit(50), []
    for seed in (1, 2):  # two different splits of the same v
        p = unit(seed) * 0.4
        split = {f"{k}/{layer}": t for layer in (0, 2)
                 for k, t in {"p": p, "q": v - p, "u_J": erases.unit(p), "u_nonJ": erases.unit(v - p)}.items()}
        built = erases.build(backend, lens, toy_config(), split, NEUTRAL)
        assert built.params[2].Q_E.shape == (64, 1) and torch.allclose(built.params[2].Q_E[:, 0], v, atol=1e-5)
        outs.append({x.name: x for x in built.variants}["E"].edit.fn(h, 2))
    assert torch.allclose(outs[0], outs[1], atol=1e-4)


# ---- 5: run C, matched-norm random ------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [1.0, 1.5, 2.0])
def test_c_changes_h_by_the_size_of_b_along_r_and_scales_with_the_dose(alpha):
    h, u = toy(4, n=10, d=6)
    u = u / u.norm()
    g = torch.Generator().manual_seed(5)
    r = torch.randn(6, generator=g)
    r = r / r.norm()
    m_u, m_r = 0.3, -0.2
    b = erases.erase(h, u[:, None], torch.tensor([m_u]), alpha)
    c = erases.matched_random(h, u, m_u, r, m_r, alpha)
    c1 = erases.matched_random(h, u, m_u, r, m_r, 1.0)
    size_b = (b - h).norm(dim=-1)
    assert torch.allclose((c - h).norm(dim=-1), size_b, atol=1e-5)
    assert torch.allclose((c - h).norm(dim=-1), alpha * (c1 - h).norm(dim=-1), atol=1e-5)
    change = c - h  # along r, and toward neutral: −sign(rᵀh − m_r) · r
    expected = -size_b[:, None] * torch.sign(h @ r - m_r)[:, None] * r
    assert torch.allclose(change, expected, atol=1e-5)


def test_c_directions_are_reproducible_from_the_seed_and_distinct():
    g = torch.Generator().manual_seed(6)
    acts = torch.randn(10, 6, generator=g)
    a = erases.random_directions(acts, 3, seed=1)
    assert torch.equal(a, erases.random_directions(acts, 3, seed=1))
    assert a.shape == (3, 6) and torch.allclose(a.norm(dim=-1), torch.ones(3), atol=1e-6)
    assert len(torch.unique(a, dim=0)) == 3


# ---- 7: the reference (J-style top-k) erase ------------------------------------------------------

@pytest.fixture
def identity_lens(backend):
    from vibecheck.lens import Lens

    return Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)


def test_reference_change_is_the_projection_onto_the_top_k_lens_vectors(identity_lens):
    g = torch.Generator().manual_seed(7)
    h = torch.randn(5, 64, generator=g)
    delta = erases.reference_delta(h, identity_lens, layer=2, k=10)
    top = identity_lens.readout(h, 2).topk(10, dim=-1).indices
    for i in range(len(h)):
        V = identity_lens.vectors(2)[top[i]].T  # [d, k]
        expected = V @ (torch.linalg.pinv(V) @ h[i])
        assert torch.allclose(delta[i], expected, atol=1e-4)


# ---- 6, 10: building the variants -----------------------------------------------------------------

NEUTRAL = [f"Plain text number {i}: the {w} sits on a shelf near the window." for i, w in
           enumerate(["box", "cup", "lamp", "book", "chair", "plate"])]


def unit(seed: int, d: int = 64) -> torch.Tensor:
    x = torch.randn(d, generator=torch.Generator().manual_seed(seed))
    return x / x.norm()


def toy_split(lens_layers, u_j=True, u_non_j=True) -> dict:
    t = {}
    for layer in lens_layers:
        if u_j:
            t[f"u_J/{layer}"] = unit(100 + layer)
        if u_non_j:
            t[f"u_nonJ/{layer}"] = unit(200 + layer)
        t[f"p/{layer}"] = 0.6 * unit(100 + layer) if u_j else torch.zeros(64)
        t[f"q/{layer}"] = 0.8 * unit(200 + layer) if u_non_j else torch.zeros(64)
    return t


def toy_config(ablate=(1, 2), hook="block_output", doses=(1.0, 1.5, 2.0)) -> dict:
    return {"run": {"seed": 1}, "lens": {"hook": hook}, "band": {"ablate_layers": list(ablate)},
            "h1": {"skip_tokens": 2}, "h3": {"doses": list(doses), "n_random_dirs": 3}}


def lens_on(backend, layers):
    from vibecheck.lens import Lens

    return Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers,
                         layers=layers)


def names(variants):
    return [v.name for v in variants]


def test_build_makes_every_variant_with_c_directions_shared_across_doses(backend):
    lens = lens_on(backend, [0, 2])
    variants, report, _ = erases.build(backend, lens, toy_config(), toy_split([0, 2]), NEUTRAL)
    assert names(variants) == ["A", "B@1", "B@1.5", "B@2", *(f"C@{a}#{i}" for a in ("1", "1.5", "2") for i in range(3)),
                               "D", *(f"RD#{i}" for i in range(3)), "E", *(f"RE#{i}" for i in range(3))]
    assert variants[0].edit is None
    # model layer 1 uses lens layer 0 (nearest at or below), model layer 2 uses lens layer 2
    got = {k: (v["block"], v["lens_layer"]) for k, v in report["layers"].items()}
    assert got == {"1": (1, 0), "2": (2, 2)}
    assert all(v.edit.layers == [1, 2] for v in variants[1:])
    assert report["skipped"] == []
    by = {v.name: v for v in variants}
    h = torch.randn(3, 5, 64, generator=torch.Generator().manual_seed(8))
    for i in range(3):  # same random direction at every dose: C@2 moves h twice as far, the same way
        c1, c2 = by[f"C@1#{i}"].edit.fn(h, 2) - h, by[f"C@2#{i}"].edit.fn(h, 2) - h
        assert torch.allclose(c2, 2 * c1, atol=1e-5)


def test_edits_touch_only_the_mapped_ablate_blocks(backend, tiny_model):
    lens = lens_on(backend, [0, 1, 2, 3])
    variants, _, _ = erases.build(backend, lens, toy_config(ablate=(2,), hook="block_input"), toy_split([0, 1, 2, 3]),
                               NEUTRAL)
    prompts = [backend.build_prompt([{"role": "user", "content": "Tell me about the sea."}])]

    def outputs(edit):
        seen = {}
        hooks = [b.register_forward_hook(lambda _m, _i, o, k=k: seen.__setitem__(k, o[0] if isinstance(o, tuple) else o))
                 for k, b in enumerate(tiny_model.model.layers)]
        try:
            probs = backend.next_token_probs(prompts, ["a", "b"], edit=edit)
        finally:
            for x in hooks:
                x.remove()
        return seen, probs

    base, p0 = outputs(None)
    for v in variants[1:]:
        assert v.edit.layers == [1]  # block_input: model layer 2's input = block 1's output
        seen, p = outputs(v.edit)
        assert torch.equal(seen[0], base[0])  # before the first edited block: unchanged
        assert not torch.equal(seen[2], base[2]), v.name  # after it: changed


def test_u_j_undefined_at_every_layer_drops_b_c_and_lists_them(backend):
    lens = lens_on(backend, [0, 2])
    variants, report, _ = erases.build(backend, lens, toy_config(), toy_split([0, 2], u_j=False), NEUTRAL)
    assert {v.run for v in variants} == {"A", "D", "RD", "E", "RE"}  # E needs no split
    assert {s["run"] for s in report["skipped"]} == {"B", "C"}


def test_u_j_undefined_at_one_layer_drops_only_that_layer_from_b_c(backend):
    lens = lens_on(backend, [0, 2])
    split = toy_split([0, 2])
    del split["u_J/0"]
    variants, report, _ = erases.build(backend, lens, toy_config(), split, NEUTRAL)
    by = {v.name: v for v in variants}
    assert by["B@1"].edit.layers == by["C@1#0"].edit.layers == [2]
    assert by["D"].edit.layers == by["E"].edit.layers == [1, 2]
    assert report["run_model_layers"] == {"B": [2], "C": [2], "D": [1, 2], "RD": [1, 2], "E": [1, 2], "RE": [1, 2]}


@pytest.mark.parametrize("doses", [[1.0, 2.5], [1.5, 2.0], [1.0, 1.0], [0.5, 1.0]])
def test_doses_above_two_below_one_or_without_one_are_refused(backend, doses):
    with pytest.raises(ValueError, match="h3.doses"):
        erases.build(backend, lens_on(backend, [0, 2]), toy_config(doses=doses), toy_split([0, 2]), NEUTRAL)


# ---- 7, 8: the dose ceiling -----------------------------------------------------------------------

def test_ceiling_rule_drops_doses_at_or_above_it_but_alpha_one_always_runs():
    sizes = {1.0: 1.0, 1.5: 1.5, 2.0: 2.0}
    r = erases.ceiling_rule(sizes, ceiling=1.8)
    assert r["kept"] == [1.0, 1.5] and r["dropped"] == [2.0] and r["alpha_1_above_ceiling"] is False
    assert erases.ceiling_rule(sizes, ceiling=1.5)["dropped"] == [1.5, 2.0]  # "at or above"
    r = erases.ceiling_rule(sizes, ceiling=0.5)
    assert r["kept"] == [1.0] and r["dropped"] == [1.5, 2.0] and r["alpha_1_above_ceiling"] is True


def test_measuring_the_ceiling_changes_nothing_and_sizes_scale_with_the_dose(backend):
    lens = lens_on(backend, [0, 2])
    built = erases.build(backend, lens, toy_config(), toy_split([0, 2]), NEUTRAL)
    prompts = [backend.build_prompt([{"role": "user", "content": t}]) for t in ("Hi there.", "What is a cloud?")]
    before = backend.generate(prompts, max_new_tokens=6)
    m = erases.measure_ceiling(backend, lens, built.params, prompts, k=10, doses=[1.0, 1.5, 2.0])
    assert backend.generate(prompts, max_new_tokens=6) == before  # measure-only: no edit stays behind
    assert m["ceiling"] > 0
    assert m["size"][1.5] == pytest.approx(1.5 * m["size"][1.0]) and m["size"][2.0] == pytest.approx(2 * m["size"][1.0])


# ---- 9: the fluency gate ----------------------------------------------------------------------------

def fake(name: str) -> erases.Variant:
    run, _, rest = name.partition("@")
    dose, _, i = rest.partition("#")
    return erases.Variant(run, float(dose) if dose else None, int(i) if i else None)


ALL = ["A", "B@1", "B@1.5", "C@1#0", "C@1#1", "C@1.5#0", "C@1.5#1", "D", "E"]


def test_a_failing_extra_dose_is_dropped_with_its_control():
    means = {n: -2.0 for n in ALL} | {"C@1.5#1": -3.5}  # drop 1.5 > 1.0
    kept, result = erases.fluency_gate([fake(n) for n in ALL], means, max_drop=1.0)
    assert names(kept) == ["A", "B@1", "C@1#0", "C@1#1", "D", "E"]
    assert result["dropped_doses"] == [1.5] and result["failed"] == ["C@1.5#1"]
    assert result["drop"]["C@1.5#1"] == pytest.approx(1.5) and result["drop"]["A"] == 0.0


@pytest.mark.parametrize("bad", ["B@1", "C@1#0", "D", "E"])
def test_a_failing_base_variant_stops_and_names_it(bad):
    means = {n: -2.0 for n in ALL} | {bad: -3.01}
    with pytest.raises(erases.FluencyFailed, match=re.escape(bad)) as e:
        erases.fluency_gate([fake(n) for n in ALL], means, max_drop=1.0)
    assert e.value.result["failed"] == [bad]  # T09 writes this into the report before stopping


def test_a_huge_vector_edit_fails_the_fluency_check_on_the_tiny_model(backend):
    from vibecheck.backend import Edit

    push = 300.0 * unit(9)
    huge = erases.Variant("D", edit=Edit([1], lambda h, b: h + push.to(h.device)))
    variants = [erases.Variant("A"), huge]
    prompts = erases.fluency_prompts(backend, 2)
    assert prompts[0].count("Write a short paragraph about") == 1
    means = erases.fluency_scores(backend, variants, prompts, n_tokens=12)
    with pytest.raises(erases.FluencyFailed, match="D"):
        erases.fluency_gate(variants, means["mean_logprob"], max_drop=1.0)


# ---- prepare: the entry point for T09, on the tiny model + identity lens ---------------------------

@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    from conftest import make_tiny_model, make_tiny_tokenizer
    from test_runner import dev_config_frozen

    from vibecheck.backend import Backend
    from vibecheck.config import load_config
    from vibecheck.lens import Lens
    from vibecheck.runner import run_stage
    from vibecheck.store import Store

    tmp = tmp_path_factory.mktemp("erases")
    cfg, _ = dev_config_frozen(tmp)
    text = cfg.text.replace("[band]\n", "[band]\nablate_layers = [1, 2]\n", 1)
    p = tmp / "config.h3.toml"
    p.write_bytes(text.encode("utf-8"))
    cfg = load_config(p)
    store = Store(tmp / "results", cfg)
    backend = Backend(make_tiny_model(), make_tiny_tokenizer(), max_length=4096)
    lens = Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)
    for stage in ("data", "h1", "h2"):
        run_stage(stage, cfg, store, backend=backend, lens=lens)
    variants, report = erases.prepare(backend, lens, cfg, store)
    return cfg, store, variants, report


def test_prepare_builds_every_variant_from_the_saved_split_and_reports_both_gates(prepared):
    cfg, store, variants, report = prepared
    split = store.load_tensors("h2", "split")
    expected_runs = {"A"} | ({"B", "C"} if any(f"u_J/{x}" in split for x in (1, 2)) else set()) \
        | ({"D"} if any(f"u_nonJ/{x}" in split for x in (1, 2)) else set())
    assert expected_runs <= {v.run for v in variants}
    assert report["variants"] == names(variants)
    assert set(report["ceiling"]) >= {"ceiling", "size", "kept", "dropped", "alpha_1_above_ceiling", "sample", "topk"}
    assert report["ceiling"]["sample"] == cfg["h3"]["ceiling_sample"]
    f = report["fluency"]
    assert f["n_prompts"] == cfg["h3"]["n_fluency_prompts"] and set(f["mean_logprob"]) >= set(report["variants"])
    kept_doses = {v.dose for v in variants if v.dose is not None}
    assert kept_doses == set(report["ceiling"]["kept"]) - set(f["dropped_doses"])


def test_prepare_report_is_strict_json(prepared):
    import json

    _, _, _, report = prepared
    json.dumps(report, allow_nan=False)


def test_a_variant_with_only_empty_fluency_outputs_fails():
    means = {n: -2.0 for n in ALL} | {"B@1.5": None}
    kept, result = erases.fluency_gate([fake(n) for n in ALL], means, max_drop=1.0)
    assert result["failed"] == ["B@1.5"] and result["drop"]["B@1.5"] is None and "B@1.5" not in names(kept)


# ---- review S3/S4: edit size of every run, and the J-part size per layer ------------------------------

def test_ceiling_also_measures_the_edit_size_of_d_and_e(backend):
    lens = lens_on(backend, [0, 2])
    built = erases.build(backend, lens, toy_config(), toy_split([0, 2]), NEUTRAL)
    prompts = [backend.build_prompt([{"role": "user", "content": t}]) for t in ("Hi there.", "What is a cloud?")]
    m = erases.measure_ceiling(backend, lens, built.params, prompts, k=10, doses=[1.0, 1.5, 2.0])
    by = {v.name: v for v in built.variants}
    blocks = list(built.params)
    for run in ("D", "E"):
        moved = []
        for h in backend.residuals(prompts, blocks, positions="all"):
            for j, b in enumerate(blocks):
                x = h[j].float()[None]
                moved.append((by[run].edit.fn(x, b) - x).norm(dim=-1).flatten())
        assert m["size_run"][run] == pytest.approx(float(torch.cat(moved).mean()), rel=1e-4)
    assert m["size_run"]["B@1"] == pytest.approx(m["size"][1.0])


def test_report_lists_the_j_part_and_non_j_part_size_per_layer(backend):
    lens = lens_on(backend, [0, 2])
    split = toy_split([0, 2]) | {"p/0": 0.6 * unit(5), "q/0": 0.8 * unit(6), "p/2": 0.3 * unit(7), "q/2": 0.9 * unit(8)}
    _, report, _ = erases.build(backend, lens, toy_config(), split, NEUTRAL)
    assert report["layers"]["1"]["norm_p"] == pytest.approx(0.6) and report["layers"]["1"]["norm_q"] == pytest.approx(0.8)
    assert report["layers"]["2"]["norm_p"] == pytest.approx(0.3)


# ---- random erases as big as D's and E's (researcher, 2026-12-25/26) ------------------------------------

def test_random_erases_of_d_and_e_match_their_size_at_every_position(backend):
    built = erases.build(backend, lens_on(backend, [0, 2]), toy_config(), toy_split([0, 2]), NEUTRAL)
    by = {v.name: v for v in built.variants}
    h = torch.randn(3, 5, 64, generator=torch.Generator().manual_seed(8))
    for run in ("D", "E"):
        size = (by[run].edit.fn(h, 2) - h).norm(dim=-1)
        moves = [by[f"R{run}#{i}"].edit.fn(h, 2) - h for i in range(3)]
        for m in moves:
            assert torch.allclose(m.norm(dim=-1), size, atol=1e-4)
        assert not torch.allclose(moves[0], moves[1], atol=1e-3)


@pytest.mark.parametrize("d, e, control, ratio", [
    (0.95, 1.0, "RE", 0.95), (1.10, 1.0, "RE", 1.10), (0.90, 1.0, "RE", 0.90),
    (0.89, 1.0, "RD", 0.89), (1.11, 1.0, "RD", 1.11), (None, 1.0, None, None)])
def test_d_reuses_the_random_erases_of_e_only_within_ten_percent(d, e, control, ratio):
    r = erases.d_control({"D": d, "E": e})
    assert r["control"] == control and r["ratio"] == (None if ratio is None else pytest.approx(ratio))


def test_prepare_keeps_ds_own_random_erases_only_when_needed(prepared):
    _, _, variants, report = prepared
    runs = {v.run for v in variants}
    assert "RE" in runs and ("RD" in runs) == (report["d_control"]["control"] == "RD")
