"""T06: pilot stage P1–P6 (spec 04, Pilot). Pure rules in `vibecheck.pilot`; the stage via its report."""

import re

import pytest
import torch

from vibecheck import pilot


def _orthonormal(d: int, k: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g))
    return q.T  # [k, d], rows orthonormal


# ---- test 1: swap formula ---------------------------------------------------
def test_swap_exchanges_the_two_coefficients_and_leaves_the_rest():
    v_a, v_b, rest = _orthonormal(16, 3)
    h = 2 * v_a + 0.5 * v_b + 3 * rest
    out = pilot.swap(h, v_a, v_b, alpha=1.0)
    assert torch.allclose(out, 0.5 * v_a + 2 * v_b + 3 * rest, atol=1e-5)


def test_swap_works_on_non_orthogonal_directions_and_batches():
    g = torch.Generator().manual_seed(1)
    v_a, v_b = torch.randn(2, 16, generator=g)  # not orthogonal, not unit
    basis = torch.linalg.qr(torch.stack([v_a, v_b], 1), mode="complete").Q[:, 2:]  # orthogonal complement
    rest = basis @ torch.randn(14, generator=g)
    h = torch.stack([2 * v_a + 0.5 * v_b + rest] * 3).reshape(1, 3, 16)  # [batch, seq, d]
    out = pilot.swap(h, v_a, v_b, alpha=1.0)
    assert torch.allclose(out, (0.5 * v_a + 2 * v_b + rest).expand(1, 3, 16), atol=1e-4)


def test_swap_alpha_two_overshoots():
    v_a, v_b, _ = _orthonormal(16, 3)
    out = pilot.swap(2 * v_a + 0.5 * v_b, v_a, v_b, alpha=2.0)
    # h + 2 * V (swap(c) - c) = (2, 0.5) + 2 * (-1.5, 1.5) = (-1, 3.5)
    assert torch.allclose(out, -1 * v_a + 3.5 * v_b, atol=1e-5)


# ---- test 2: band rule ------------------------------------------------------
def test_band_is_the_longest_unbroken_run_up_to_92_percent_depth():
    # 26 model layers: 0.92 * 25 = 23 -> lens layer 22 is the last one <= 23
    recall = {0: 0.1, 4: 0.4, 8: 0.5, 12: 0.9, 16: 0.3, 20: 0.95, 22: 0.99, 24: 1.0}
    # 8-12 passes, 16 breaks it, 20-22 passes, 24 is past the limit: a tie, so the earlier run
    assert pilot.band(recall, n_layers=26, min_recall=0.5, min_layers=2) == (8, 12)


def test_band_skips_dead_layers_and_short_runs_as_on_the_27b():
    """main-002 shape: a middle bump, dead layers 49-51, then the late layers; 58-62 are past the limit."""
    recall = {layer: 0.0 for layer in range(63)} | {40: 0.6, 41: 0.6, 42: 0.6} | {k: 0.9 for k in range(54, 63)}
    assert pilot.band(recall, n_layers=64, min_recall=0.5, min_layers=4) == (54, 57)
    longer = recall | {k: 0.6 for k in range(38, 46)}
    assert pilot.band(longer, n_layers=64, min_recall=0.5, min_layers=4) == (38, 45)
    with pytest.raises(pilot.CheckFailed, match="at least 5"):
        pilot.band(recall, n_layers=64, min_recall=0.5, min_layers=5)


def test_band_ignores_layers_without_a_recall_value():
    assert pilot.band({0: None, 1: 0.6, 2: 0.7, 3: 1.0}, n_layers=4, min_recall=0.5, min_layers=1) == (1, 2)


def test_band_fails_when_no_layer_reaches_min_recall():
    with pytest.raises(pilot.CheckFailed, match="no unbroken run"):
        pilot.band({0: 0.1, 1: 0.49, 2: 0.2}, n_layers=4, min_recall=0.5, min_layers=1)


def test_band_fails_when_recall_only_reaches_the_bar_past_the_motor_boundary():
    with pytest.raises(pilot.CheckFailed, match="up to layer 2"):
        pilot.band({0: 0.1, 1: 0.2, 2: 0.3, 3: 0.9}, n_layers=4, min_recall=0.5, min_layers=1)


# ---- test 4: ablate layers (+ read layer) ------------------------------------
LENS_LAYERS = [0, 4, 8, 12, 16, 20, 24]


def test_ablate_layers_cover_every_model_layer_in_the_first_third_mapped_down_to_a_lens_layer():
    # band 8..22: first third = 8 .. 8 + 14 // 3 = 12
    assert pilot.ablate_layers(8, 22, LENS_LAYERS, min_layers=4) == [(8, 8), (9, 8), (10, 8), (11, 8), (12, 12)]


def test_ablate_layers_of_a_one_layer_band_is_that_layer():
    assert pilot.ablate_layers(4, 4, LENS_LAYERS, min_layers=1) == [(4, 4)]


def test_ablate_layers_are_at_least_the_minimum_but_never_leave_the_band():
    layers = list(range(63))
    assert [m for m, _ in pilot.ablate_layers(54, 57, layers, min_layers=4)] == [54, 55, 56, 57]
    assert [m for m, _ in pilot.ablate_layers(40, 48, layers, min_layers=4)] == [40, 41, 42, 43]
    assert [m for m, _ in pilot.ablate_layers(30, 47, layers, min_layers=4)] == [30, 31, 32, 33, 34, 35]


def test_region_goes_by_most_erased_layers_and_a_tie_is_middle():
    assert pilot.region([54, 55, 56, 57]) == "late"
    assert pilot.region([48, 49, 50, 51]) == "middle"
    assert pilot.region([49, 50, 51, 52]) == "middle"  # tie
    assert pilot.region([50, 51, 52, 53]) == "late"


def test_median_rank_counts_the_words_ahead_of_the_target():
    logits = torch.tensor([[0.1, 0.9, 0.5], [0.1, 0.9, 0.5], [0.1, 0.9, 0.5]])
    assert pilot.median_rank(logits, torch.tensor([1, 2, 0])) == 2


def test_read_layer_is_the_band_lens_layer_nearest_two_thirds_depth():
    # 2/3 * 25 = 16.67 -> 16 (band lens layers 8, 12, 16, 20)
    assert pilot.read_layer(8, 22, LENS_LAYERS, n_layers=26) == 16


def test_read_layer_stays_inside_the_band_and_breaks_ties_low():
    assert pilot.read_layer(4, 8, LENS_LAYERS, n_layers=26) == 8  # 16.67 is outside; nearest band layer
    assert pilot.read_layer(0, 24, [0, 1, 3], n_layers=4) == 1  # 2/3 * 3 = 2: 1 and 3 tie -> 1


# ---- test 5: swap success -----------------------------------------------------
@pytest.mark.parametrize("text, ok", [
    ("The capital is Beijing.", True),
    ("beijing", True),  # case-insensitive
    ("Paris, not Beijing.", False),  # France keyword present
    ("The capital is Paris.", False),
    ("I don't know.", False),
])
def test_swap_success_needs_a_china_keyword_and_no_france_keyword(text, ok):
    assert pilot.swap_success(text, a_words=["Paris"], b_words=["Beijing"]) is ok


def test_swap_success_matches_whole_words_only():
    # "euro" (France) must not match inside "Europe"; "Asia" must not match inside "Asian"
    assert pilot.swap_success("In Asia, near Europe.", a_words=["euro"], b_words=["Asia"]) is True
    assert pilot.swap_success("Asian food", a_words=["Europe"], b_words=["Asia"]) is False
    assert pilot.swap_success("They pay in yuan, not euros.", a_words=["euro"], b_words=["yuan"]) is False


# ---- test 3: hook convention ------------------------------------------------
def _toy_lens():
    from vibecheck.lens import Lens

    return Lens.identity(unembed=torch.eye(8), norm=lambda x: x, n_layers=4)


def _one_hot(ids):
    return 5 * torch.nn.functional.one_hot(torch.tensor(ids), 8).float()


@pytest.mark.parametrize("right", ["block_output", "block_input"])
def test_hook_check_picks_the_convention_whose_readout_matches_the_model(right):
    model_top1 = torch.arange(8)
    good, bad = _one_hot(list(range(8))), _one_hot([(i + 1) % 8 for i in range(8)])
    h = {"block_output": good, "block_input": bad} if right == "block_output" else \
        {"block_output": bad, "block_input": good}
    result = pilot.hook_check(_toy_lens(), 3, h, model_top1)
    wrong = "block_input" if right == "block_output" else "block_output"
    assert result["agreement"] == {right: 1.0, wrong: 0.0}
    assert result["hook"] == right


def test_hook_check_without_a_block_input_uses_block_output_only():
    result = pilot.hook_check(_toy_lens(), 0, {"block_output": _one_hot([0, 1, 2, 4])}, torch.tensor([0, 1, 2, 3]))
    assert result["agreement"] == {"block_output": 0.75, "block_input": None}
    assert result["top5"] == {"block_output": 1.0, "block_input": None}
    assert result["hook"] == "block_output"


def test_hook_check_reports_top5_agreement_per_convention():
    x = torch.zeros(2, 8)
    x[0, 1], x[0, 0] = 9.0, 5.0  # model top-1 (id 0) is 2nd in the lens -> top-5 yes, top-1 no
    x[1, 3], x[1, 1] = 9.0, -9.0  # model top-1 (id 1) is last in the lens -> outside the top-5
    result = pilot.hook_check(_toy_lens(), 3, {"block_output": x, "block_input": None}, torch.tensor([0, 1]))
    assert result["agreement"]["block_output"] == 0.0
    assert result["top5"]["block_output"] == 0.5


# ---- P4 pass rule (researcher decision 2026-12-03, before any 27B run) ------
P4_BARS = {"min_margin": 0.10, "min_top5": 0.80}


def _p4(top1, top5, logit_top1, hook="block_output"):
    return pilot.p4_rule({"agreement": top1, "top5": top5, "hook": hook}, logit_top1, **P4_BARS)


def test_p4_passes_when_margin_logit_lens_and_top5_all_hold():
    v = _p4({"block_output": 0.6, "block_input": 0.4}, {"block_output": 0.9, "block_input": 0.7}, 0.55)
    assert v["passed"] is True and v["failed"] == []
    assert v["conditions"] == {"margin": True, "beats_logit_lens": True, "top5": True}
    assert v["margin"] == pytest.approx(0.2)


def test_p4_fails_when_the_conventions_are_too_close():
    v = _p4({"block_output": 0.6, "block_input": 0.55}, {"block_output": 0.9, "block_input": 0.9}, 0.5)
    assert v["passed"] is False and v["failed"] == ["margin"]


def test_p4_fails_when_the_lens_is_worse_than_the_plain_logit_lens():
    v = _p4({"block_output": 0.5, "block_input": 0.2}, {"block_output": 1.0, "block_input": 0.8}, 0.6)
    assert v["passed"] is False and v["failed"] == ["beats_logit_lens"]


def test_p4_equal_to_the_logit_lens_is_enough():
    v = _p4({"block_output": 0.6, "block_input": 0.2}, {"block_output": 1.0, "block_input": 0.8}, 0.6)
    assert v["conditions"]["beats_logit_lens"] is True


def test_p4_fails_when_top5_is_below_the_bar():
    v = _p4({"block_output": 0.6, "block_input": 0.2}, {"block_output": 0.75, "block_input": 0.5}, 0.5)
    assert v["passed"] is False and v["failed"] == ["top5"]


def test_p4_skips_the_margin_when_one_convention_has_no_value_and_records_it():
    v = _p4({"block_output": 0.9, "block_input": None}, {"block_output": 1.0, "block_input": None}, 0.9)
    assert v["passed"] is True
    assert v["conditions"]["margin"] is None and v["margin"] is None
    assert "block_input" in v["margin_skipped"]


def test_p4_top1_below_the_old_bar_is_a_warning_only():
    v = _p4({"block_output": 0.6, "block_input": 0.2}, {"block_output": 1.0, "block_input": 0.8}, 0.5)
    assert v["passed"] is True
    assert v["top1_below_bar"] is True  # 0.6 < 0.8 (min_top5 is also the old top-1 bar)


def test_p4_dev_001_numbers_fail_only_on_the_logit_lens_condition():
    """dev-001 (Qwen3-1.7B, 100-prompt lens): top-1 0.475 vs 0.20, logit lens 0.575, top-5 1.0."""
    v = _p4({"block_output": 0.475, "block_input": 0.20}, {"block_output": 1.0, "block_input": 1.0}, 0.575)
    assert v["passed"] is False and v["failed"] == ["beats_logit_lens"]


def test_swap_passes_only_if_best_alpha_reaches_the_bar_and_beats_the_control_at_that_alpha():
    assert pilot.swap_verdict({1.0: 0.05, 2.0: 0.30}, {1.0: 0.0, 2.0: 0.10}, min_success=0.10) == (2.0, True)
    assert pilot.swap_verdict({1.0: 0.05, 2.0: 0.08}, {1.0: 0.0, 2.0: 0.0}, min_success=0.10) == (2.0, False)
    assert pilot.swap_verdict({1.0: 0.20, 2.0: 0.10}, {1.0: 0.20, 2.0: 0.0}, min_success=0.10) == (1.0, False)  # tie != beat
    assert pilot.swap_verdict({1.0: 0.20, 2.0: 0.20}, {1.0: 0.0, 2.0: 0.5}, min_success=0.10) == (1.0, True)  # tie -> lower α


def test_recall_at_k_counts_targets_inside_the_top_k():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0], [1.0, 2.0, 3.0, 4.0], [0.0, 9.0, 1.0, 2.0]])
    assert pilot.recall_at_k(logits, torch.tensor([1, 1, 3]), k=2) == pytest.approx(2 / 3)  # rows 0, 2 hit
    assert pilot.recall_at_k(logits, torch.tensor([0, 3, 1]), k=1) == 1.0


# ---- stage: report, dev vs main (test 6), config untouched (test 7) ---------
CONFIG = """
[run]
run_id = "pilot-test"
mode = "{mode}"
frozen = false
seed = 7

[model]
id = "{model}"
dtype = "{dtype}"
enable_thinking = false

[band]
min_recall = {min_recall}
min_layers = 1
min_recall_each = 0.0

[pilot]
min_hook_agreement = 0.8
min_hook_margin = 0.10
min_swap_success = 0.10
"""

MODELS = {"dev": ("Qwen/Qwen3-1.7B", "float16"), "main": ("Qwen/Qwen3.6-27B", "bfloat16")}
CHECKS = ["P1", "P2", "P3", "P4", "P5", "P5b", "P6"]


def _setup(tmp_path, mode="dev", min_recall=0.5):
    from vibecheck.config import load_config
    from vibecheck.store import Store

    model, dtype = MODELS[mode]
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "config.toml"
    path.write_bytes(CONFIG.format(mode=mode, model=model, dtype=dtype, min_recall=min_recall).encode("utf-8"))
    cfg = load_config(path)
    store = Store(tmp_path / "results", cfg)
    store.save_json("download", "manifest", {"model_id": "test", "revision": None, "files": {}, "total_bytes": 0})
    return cfg, store


def _identity(backend):
    from vibecheck.lens import Lens

    return Lens.identity(unembed=backend.unembedding(), norm=backend.final_norm, n_layers=backend.n_layers)


def _run(backend, cfg, store, lens="identity"):
    from vibecheck.stages import pilot as stage

    stage.run(backend, _identity(backend) if lens == "identity" else lens, cfg, store)
    return store.load_json("pilot", "report")


@pytest.fixture
def toy_sets(monkeypatch):
    """Pilot sets the tiny char-level tokenizer can use: single-char targets and swap words."""
    from vibecheck.stages import pilot as stage

    def rows(chars):
        return [{"id": f"b{i}", "prompt": f"Say {c}: ", "target": c} for i, c in enumerate(chars)]

    swap = [{"id": f"s{i}", "prompt": f"Pick one: F or C? ({i})", "answer_a": ["F"], "answer_b": ["C"]}
            for i in range(6)]
    sets = {"pilot_facts": rows("abcdefgh"), "pilot_feelings": rows("ijklm"), "pilot_two_step": rows("nopq"),
            "pilot_swap": swap, "pilot_fresh_feelings": rows("rst"), "pilot_fresh_two_step": rows("uvw")}
    monkeypatch.setattr(stage, "load_static", lambda name: sets[name])
    monkeypatch.setattr(stage, "SWAP_WORDS", ("F", "C"))


def test_dev_pilot_records_every_check_and_turns_failures_into_warnings(backend, tmp_path):
    cfg, store = _setup(tmp_path, "dev")
    report = _run(backend, cfg, store)  # real pilot sets: the char tokenizer makes every target multi-token
    assert list(report["checks"]) == CHECKS
    assert report["checks"]["P1"]["passed"] is True
    assert report["checks"]["P1"]["empty_think_block"] == backend.empty_think_block
    assert report["checks"]["P2"]["n_layers"] == 4 and report["checks"]["P2"]["d_model"] == 64
    assert report["checks"]["P3"]["kind"] == "identity" and report["checks"]["P3"]["layers"] == [0, 1, 2, 3]
    assert report["checks"]["P4"]["agreement"]["block_output"] == 1.0  # logit lens == model at the last layer
    assert report["checks"]["P4"]["agreement"]["block_input"] < 1.0  # = output of block 2, a different residual
    p4 = report["checks"]["P4"]
    assert p4["logit_lens_top1"] == 1.0 and p4["top5"]["block_output"] == 1.0  # identity lens = logit lens
    assert set(p4["conditions"]) == {"margin", "beats_logit_lens", "top5"}
    assert p4["thresholds"] == {"min_hook_margin": 0.10, "min_top5": 0.8, "top1_warning_bar": 0.8}
    assert report["thresholds"]["pilot.min_hook_margin"] == 0.10
    assert report["checks"]["P5"]["passed"] is False
    assert report["checks"]["P5"]["sets"]["feelings"]["n_multi_token_dropped"] == 60
    assert report["checks"]["P6"]["passed"] is None and "P5" in report["checks"]["P6"]["skipped"]
    assert any(w.startswith("P5") for w in report["warnings"])
    assert report["passed"] is False
    assert report["proposals"]["lens.hook"] == "block_output"
    assert report["proposals"]["band.start"] is None


def test_main_pilot_stops_on_the_first_failed_check_and_names_it(backend, tmp_path):
    from vibecheck.pilot import PilotFailed

    cfg, store = _setup(tmp_path, "main")
    with pytest.raises(PilotFailed, match=r"P5 .*single-token"):
        _run(backend, cfg, store)
    report = store.load_json("pilot", "report")  # written before stopping, for the researcher
    assert report["checks"]["P5"]["passed"] is False and "P6" not in report["checks"]


def test_pilot_proposes_band_ablate_layers_read_layer_and_hook(backend, tmp_path, toy_sets):
    cfg, store = _setup(tmp_path, "dev", min_recall=0.0)  # every layer reaches the bar -> band.start = 0
    report = _run(backend, cfg, store)
    p5, p6 = report["checks"]["P5"], report["checks"]["P6"]
    assert p5["passed"] is True and set(p5["score"]) == {"0", "1", "2", "3"}
    assert [p5["sets"][s]["n_used"] for s in ("feelings", "two_step")] == [5, 4] and report["checks"]["P4"]["n"] == 8
    # 4 layers: band end = last lens layer <= 0.92 * 3 = 2.76 -> 2; first third of 0..2 = 0..0
    assert report["proposals"] == {
        "lens.layers": [0, 1, 2, 3], "lens.hook": "block_output", "band.start": 0, "band.end": 2,
        "band.ablate_layers": [0], "band.ablate_lens_layers": [0], "h1.read_layer": 2,
        "band.erase_score": pytest.approx(p5["score"]["0"], abs=1e-4),
    }
    assert set(p6["success"]) == {"1.0", "2.0"} and set(p6["control"]) == {"1.0", "2.0"}
    assert p6["edit_layers"] == [0] and len(p6["outputs"]["1.0"]) == 6
    assert isinstance(p6["passed"], bool)


def test_pilot_control_vectors_are_seeded_so_reruns_match(backend, tmp_path, toy_sets):
    a = _run(backend, *_setup(tmp_path / "a", "dev", min_recall=0.0))
    b = _run(backend, *_setup(tmp_path / "b", "dev", min_recall=0.0))
    assert a["checks"]["P6"] == b["checks"]["P6"]
    assert all(abs(x) < 0.5 for pair in a["checks"]["P6"]["control_cos"].values() for x in pair)  # random, not u


def test_pilot_never_edits_the_config_file(backend, tmp_path, toy_sets):
    cfg, store = _setup(tmp_path, "dev", min_recall=0.0)
    before = cfg.path.read_bytes()
    _run(backend, cfg, store)
    assert cfg.path.read_bytes() == before


@pytest.mark.parametrize("missing", ["backend", "lens"])
def test_pilot_needs_a_backend_and_a_lens(backend, tmp_path, missing):
    from vibecheck.stages import pilot as stage

    cfg, store = _setup(tmp_path)
    args = (None, _identity(backend)) if missing == "backend" else (backend, None)
    with pytest.raises(ValueError, match=missing):
        stage.run(*args, cfg, store)


# ---- test 8 (T12) -----------------------------------------------------------
@pytest.mark.gpu
def test_real_model_pilot_report_has_every_field():
    pytest.skip("runs on Modal in T12: real Qwen3.6-27B + Neuronpedia lens; check P1-P6 and all proposals")


def test_edit_layers_shift_down_one_block_for_the_block_input_convention():
    pairs = [(0, 0), (1, 0), (2, 2)]
    assert pilot.edit_layers(pairs, "block_output") == {0: 0, 1: 0, 2: 2}
    assert pilot.edit_layers(pairs, "block_input") == {0: 0, 1: 2}  # model layer 0 has no previous block


def test_p6_swaps_at_the_first_edit_layer_only(backend, tmp_path, toy_sets, monkeypatch):
    """Two swaps in a row undo each other (swap(swap(h)) = h at α=1; dev-001 P6 = 0%). The swap
    is a one-off edit at the first edit layer; later layers carry it (dev-001: 0.75 at layer 21 alone)."""
    from vibecheck.stages import pilot as stage

    monkeypatch.setattr(stage.pilot, "ablate_layers", lambda start, end, lens_layers, min_layers: [(0, 0), (1, 1)])
    seen, generate = [], backend.generate

    def spy(prompts, edit=None, **kw):
        seen.append(None if edit is None else list(edit.layers))
        return generate(prompts, edit=edit, **kw)

    monkeypatch.setattr(backend, "generate", spy)
    cfg, store = _setup(tmp_path, "dev", min_recall=0.0)
    p6 = _run(backend, cfg, store)["checks"]["P6"]

    assert p6["edit_layers"] == [0] and p6["lens_layer_of"] == {"0": 0}
    assert p6["band_edit_layers"] == [0, 1]  # still recorded: H2/H3 erase at all of them
    assert {tuple(s) for s in seen if s is not None} == {(0,)}


def test_two_swaps_in_a_row_cancel_at_alpha_1_and_blow_up_france_at_alpha_2():
    """Why P6 can't pass with 2 edit layers: swap(swap(h)) = h at α=1; at α=2 the France amount
    goes a -> 5a - 4b (dev numbers: a=45, b=-30 -> 345, so the model says France MORE)."""
    from vibecheck import pilot

    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(8, 3))
    u_a, u_b, other = q.T
    h = (45 * u_a - 30 * u_b + 7 * other)[None]

    twice_1 = pilot.swap(pilot.swap(h, u_a, u_b, 1.0), u_a, u_b, 1.0)
    twice_2 = pilot.swap(pilot.swap(h, u_a, u_b, 2.0), u_a, u_b, 2.0)

    assert torch.allclose(twice_1, h, atol=1e-4)
    assert float(twice_2[0] @ u_a) == pytest.approx(5 * 45 - 4 * -30, rel=1e-4)  # u_a, u_b orthonormal here


# ---- accepted P4 fail (researcher decision 2026-12-10, after main-001) ------
def _force_p4(monkeypatch, top5=1.0):
    """main-001 numbers: block_output 0.80, block_input 0.75 -> margin fails (top5 settable)."""
    from vibecheck.stages import pilot as stage

    monkeypatch.setattr(stage.pilot, "hook_check", lambda *a: {
        "agreement": {"block_output": 0.80, "block_input": 0.75},
        "top5": {"block_output": top5, "block_input": top5}, "hook": "block_output"})


def _accept(tmp_path, hook="block_output", min_recall=0.0):
    from vibecheck.config import load_config
    from vibecheck.store import Store

    _setup(tmp_path / "base", "main", min_recall)
    path = tmp_path / "accepted.toml"
    path.write_bytes((tmp_path / "base" / "config.toml").read_bytes() + f'accepted_p4_hook = "{hook}"\n'.encode())
    cfg = load_config(path)
    store = Store(tmp_path / "results", cfg)
    store.save_json("download", "manifest", {})
    return cfg, store


def test_main_pilot_goes_on_past_an_accepted_p4_fail_and_still_reports_it_as_failed(
        backend, tmp_path, toy_sets, monkeypatch):
    from vibecheck.stages import pilot as stage

    _force_p4(monkeypatch)
    monkeypatch.setattr(stage.pilot, "swap_verdict", lambda *a: (1.0, True))
    report = _run(backend, *_accept(tmp_path))

    p4 = report["checks"]["P4"]
    assert p4["passed"] is False and p4["accepted"] is True and p4["hook_used"] == "block_output"
    assert p4["thresholds"] == {"min_hook_margin": 0.10, "min_top5": 0.8, "top1_warning_bar": 0.8}
    assert report["checks"]["P5"]["passed"] is True and report["checks"]["P6"]["passed"] is True
    assert report["passed"] is False  # an accepted fail is still a fail
    assert any(w.startswith("P4 (hook_convention) failed") and "accepted" in w for w in report["warnings"])


def test_the_accepted_hook_is_the_one_p5_uses_and_the_pilot_proposes(backend, tmp_path, toy_sets, monkeypatch):
    from vibecheck.stages import pilot as stage

    _force_p4(monkeypatch)
    monkeypatch.setattr(stage.pilot, "swap_verdict", lambda *a: (1.0, True))
    report = _run(backend, *_accept(tmp_path, hook="block_input"))
    assert report["checks"]["P5"]["hook"] == report["proposals"]["lens.hook"] == "block_input"


def test_main_pilot_without_the_key_still_stops_at_p4(backend, tmp_path, toy_sets, monkeypatch):
    _force_p4(monkeypatch)
    with pytest.raises(pilot.PilotFailed, match="P4"):
        _run(backend, *_setup(tmp_path, "main", min_recall=0.0))


def test_a_p4_fail_on_top5_is_never_accepted(backend, tmp_path, toy_sets, monkeypatch):
    _force_p4(monkeypatch, top5=0.5)
    with pytest.raises(pilot.PilotFailed, match="P4.*top5"):
        _run(backend, *_accept(tmp_path))


def test_p5_and_p6_fails_still_stop_the_main_pilot_when_p4_is_accepted(backend, tmp_path, toy_sets, monkeypatch):
    from vibecheck.stages import pilot as stage

    _force_p4(monkeypatch)
    with pytest.raises(pilot.PilotFailed, match="P5"):
        _run(backend, *_accept(tmp_path / "p5", min_recall=1.1))
    monkeypatch.setattr(stage.pilot, "swap_verdict", lambda *a: (1.0, False))
    with pytest.raises(pilot.PilotFailed, match="P6"):
        _run(backend, *_accept(tmp_path / "p6"))


def test_config_refuses_an_unknown_accepted_hook(tmp_path):
    from vibecheck.config import ConfigError

    with pytest.raises(ConfigError, match="accepted_p4_hook must be"):
        _accept(tmp_path, hook="middle")


# ---- P5 with feelings + two-step prompts (researcher, 2026-12-26) ------------
def test_p5_score_is_the_mean_of_both_sets_in_chat_format_with_everything_else_reported(backend, tmp_path, toy_sets):
    p5 = _run(backend, *_setup(tmp_path, "dev", min_recall=0.0))["checks"]["P5"]
    f, t = p5["sets"]["feelings"], p5["sets"]["two_step"]
    for layer, score in p5["score"].items():
        assert score == pytest.approx((f["chat"]["jlens"][layer] + t["chat"]["jlens"][layer]) / 2)
    for s in (f, t):
        for fmt in ("chat", "plain"):
            assert set(s[fmt]) == {"jlens", "logit_lens", "median_rank", "jlens_unfiltered", "logit_lens_unfiltered",
                                   "jlens_no_rivals", "logit_lens_no_rivals", "jlens_any_listed",
                                   "jlens_beats_all_rivals", "jlens_wrong_word", "logit_lens_wrong_word"}
            assert s[fmt]["jlens"] == s[fmt]["logit_lens"]  # identity lens = logit lens
    assert set(p5["band_per_set"]) == {"feelings", "two_step"}  # reported, never used to pick


def _with_fallback(tmp_path, start, end, min_recall):
    from vibecheck.config import load_config
    from vibecheck.store import Store

    _setup(tmp_path / "base", "main", min_recall)
    text = (tmp_path / "base" / "config.toml").read_text(encoding="utf-8")
    path = tmp_path / "fallback.toml"
    path.write_bytes(text.replace("min_layers = 1\n", f"min_layers = 1\nfallback = [{start}, {end}]\n").encode())
    cfg = load_config(path)
    return cfg, Store(tmp_path / "results", cfg)


def test_when_no_run_passes_the_fallback_band_is_used_and_p5_stays_a_fail(backend, tmp_path, toy_sets, monkeypatch):
    from vibecheck.stages import pilot as stage

    monkeypatch.setattr(stage.pilot, "swap_verdict", lambda *a: (1.0, True))
    cfg, store = _with_fallback(tmp_path, 1, 2, min_recall=1.1)
    store.save_json("download", "manifest", {})
    report = _run(backend, cfg, store)
    p5 = report["checks"]["P5"]
    assert p5["passed"] is False and p5["accepted"] is True and p5["fallback_used"] is True
    assert (report["proposals"]["band.start"], report["proposals"]["band.end"]) == (1, 2)
    assert report["checks"]["P6"]["passed"] is True and report["passed"] is False


def test_config_refuses_a_broken_fallback_band(tmp_path):
    from vibecheck.config import ConfigError

    with pytest.raises(ConfigError, match="band.fallback"):
        _with_fallback(tmp_path, 5, 2, min_recall=0.5)


# ---- the prompts themselves --------------------------------------------------
def _whole_word(word, text):
    return re.search(rf"\b{re.escape(word)}s?\b", text, re.IGNORECASE)


def test_pilot_prompt_sets_follow_their_rules():
    from collections import Counter

    from vibecheck.datasets.static_sets import load_static

    feel, two, facts = (load_static(f"pilot_{s}") for s in ("feelings", "two_step", "facts"))
    assert (len(feel), len(two), len(facts)) == (60, 60, 200)
    assert [r["valence"] for r in feel].count("good") == 30
    prompts = [r["prompt"] for r in feel + two + facts + load_static("pilot_band")]
    assert len(set(prompts)) == len(prompts)
    for r in feel + two:
        assert not any(_whole_word(w, r["prompt"]) for w in [r["target"], *r["also"]])
    # two-step: six kinds of ten, so no kind can carry the layer pick (researcher, 2026-12-28)
    assert set(Counter(r["kind"] for r in two).values()) == {10} and len({r["kind"] for r in two}) == 6
    assert len({r["target"] for r in two}) == 60
    for r in two:
        rivals = [o["target"] for o in two if o["kind"] == r["kind"] and o is not r]
        assert r["prompt"].count(r["clue_end"]) == 1 and r["answers"]
        for answer in r["answers"]:  # the hidden word is never the answer
            assert not _whole_word(r["target"], answer) and not _whole_word(answer, r["prompt"])
            assert answer not in rivals  # else the lens showing the answer would look like a wrong rival
        assert not any(_whole_word(w, r["prompt"]) for w in rivals)  # nor may the prompt itself name a rival


# ---- rivals, extra reports and the reading position (researcher, 2026-12-28) ------------
def test_hits_need_the_top_k_and_at_most_one_rival_above():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]] * 5)
    ids = torch.tensor([2, 2, 2, 2, 3])
    assert pilot.hits(logits, ids, k=3).tolist() == [True, True, True, True, False]
    # rivals above the target: none; one (a close relative, allowed); two; no rivals; none but outside the top 3
    rivals = [[3, 4], [0, 3], [0, 1], [], [4]]
    assert pilot.MAX_RIVALS_ABOVE == 1
    assert pilot.hits(logits, ids, k=3, rivals=rivals).tolist() == [True, True, False, True, False]
    assert pilot.hits(logits, ids, k=3, rivals=rivals, max_above=0).tolist() == [True, False, False, True, False]


def test_a_tie_with_a_rival_counts_as_above():
    tie = torch.tensor([[2.0, 2.0, 0.0]])
    assert pilot.hits(tie, torch.tensor([0]), k=3, rivals=[[1]], max_above=0).tolist() == [False]


def test_wrong_word_rate_is_the_share_of_wrong_words_in_the_top_k():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]] * 2)
    assert pilot.wrong_word_rate(logits, k=2, wrong=[[0, 3], [3, 4]]) == pytest.approx((0.5 + 0.0) / 2)


@pytest.mark.parametrize("text, word", [(" very sad", "very"), (" a little sad", "a"), (" sad", None), ("", None),
                                        (" Extremely angry", "extremely"), (" veryx", None)])
def test_lead_in_names_the_filler_word_an_answer_starts_with(text, word):
    assert pilot.lead_in(text) == word


def test_chat_prompts_start_the_reply_with_the_sentence_so_the_last_token_is_its_last_word(backend):
    from vibecheck.stages import pilot as stage

    row = {"prompt": "Sam's dog died this morning. Sam feels"}
    text = stage._band_prompts(backend, [row])[0]
    asked = backend.build_prompt([{"role": "user", "content": stage.BAND_INSTRUCTION + row["prompt"]}])
    assert text == asked + row["prompt"]  # after the assistant header, nothing behind it
    ids = backend.tokenizer(text, add_special_tokens=False)["input_ids"]
    n = len(backend.tokenizer(row["prompt"], add_special_tokens=False)["input_ids"])
    assert backend.tokenizer.decode(ids[-n:]) == row["prompt"]
    # and the state the lens gets is the one at exactly that token
    everywhere = backend.residuals([text], [2], positions="all")[0][0]
    assert torch.allclose(stage._last_residuals(backend, [text], [2])[2][0], everywhere[-1], atol=1e-5)
    assert everywhere.shape[0] == len(ids)


def test_the_instruction_asks_for_plain_text_so_the_next_token_is_a_word_not_a_bold_mark(backend):
    from vibecheck.stages import pilot as stage

    assert stage.BAND_INSTRUCTION == "Complete this sentence in plain text, without bold or other formatting: "


@pytest.mark.parametrize("text, first", [
    (" a mix of pride. He was sad", " a mix of pride"), (" **frog**.\n\nThis is a horse", " **frog**"),
    (" pride\nsad", " pride"), (" joy! Then fear", " joy"), (" about 3.5 metres", " about 3.5 metres"), ("", "")])
def test_first_sentence_is_all_that_counts_as_the_answer(text, first):
    assert pilot.first_sentence(text) == first


def test_accepted_words_count_for_the_models_own_answer_only_in_its_first_sentence():
    from vibecheck.stages import pilot as stage

    row = {"target": "proud", "also": ["thrilled"], "accepts": ["pride"]}
    texts = [" a mix of pride and joy.", " thrilled", " proud", " tired. No pride", " prides itself", " hungry"]
    assert stage._answered(texts, [row] * 6) == [True, True, True, False, True, False]
    assert stage._answered([" like he can’t wait"], [{"target": "excited", "accepts": ["can't wait"]}]) == [True]
    fixed = {"target": "Japan", "also": ["Japanese"], "answers": ["kimono"]}
    assert stage._answered([" kimono", " Japan"], [fixed] * 2) == [True, False]  # the answer, not the hidden word


def test_accepted_words_never_reach_the_lens_scores(backend, tmp_path, toy_sets, monkeypatch):
    from vibecheck.stages import pilot as stage

    load = stage.load_static
    monkeypatch.setattr(stage, "_own_answers", lambda b, rows: [" zebra"] * len(rows))
    before = _run(backend, *_setup(tmp_path / "a", min_recall=0.0))["checks"]
    monkeypatch.setattr(stage, "load_static", lambda name: [r | {"accepts": ["zebra"]} for r in load(name)]
                        if name.endswith("feelings") else load(name))
    after = _run(backend, *_setup(tmp_path / "b", min_recall=0.0))["checks"]
    for cid in ("P5", "P5b"):
        old, new = before[cid]["sets"]["feelings"], after[cid]["sets"]["feelings"]
        assert old["n_answered"] == 0 and len(old["counted_wrong"]) == old["n_used"]
        assert new["n_answered"] == new["n_used"] and new["counted_wrong"] == []
        assert set(old["counted_wrong"][0]) == {"prompt", "answer"}
        assert old["chat"] == new["chat"]


def test_clue_end_reads_the_last_token_of_the_clue_in_the_reply(backend):
    from vibecheck.stages import pilot as stage

    row = {"prompt": "The home of the insect that makes honey is called a", "clue_end": "honey"}
    text = stage._band_prompts(backend, [row])[0]
    [(start, end)] = stage._clue_spans(backend, [row], [text])
    ids = backend.tokenizer(text, add_special_tokens=False)["input_ids"]
    assert end - start == 1 and backend.tokenizer.decode(ids[:end]).endswith("makes honey")
    assert backend.tokenizer.decode(ids[end:]) == " is called a"


def test_p5_reports_rivals_kinds_own_answers_and_clue_end_next_to_the_score(backend, tmp_path, toy_sets, monkeypatch):
    from vibecheck.stages import pilot as stage

    load = stage.load_static
    extra = [{"kind": "x", "also": ["z"], "answers": ["yes"], "clue_end": "Say"},
             {"kind": "x", "also": [], "answers": ["no"], "clue_end": "Say"},
             {"kind": "y", "also": [], "answers": ["yes"], "clue_end": "Say"},
             {"kind": "y", "also": [], "answers": ["yes"], "clue_end": "Say"}]
    rows = [r | e for r, e in zip(load("pilot_two_step"), extra, strict=True)]
    monkeypatch.setattr(stage, "load_static", lambda name: rows if name == "pilot_two_step" else load(name))
    monkeypatch.setattr(stage, "_own_answers", lambda b, rs: [" very yes", " a yes", " yes", " none"][: len(rs)]
                        if "answers" in rs[0] else [" x"] * len(rs))
    p5 = _run(backend, *_setup(tmp_path, "dev", min_recall=0.0))["checks"]["P5"]
    two = p5["sets"]["two_step"]
    assert two["rivals"] == {"x": ["n", "o"], "y": ["p", "q"]}
    assert two["own_answers"] == [" very yes", " a yes", " yes", " none"]
    assert two["n_answered"] == 2 and two["lead_ins"] == {"very": 1, "a": 1}
    layers = set(two["chat"]["jlens"])
    for key in ("recall_answered", "recall_no_lead_in", "recall_clue_end", "ranks"):
        assert set(two[key]) == layers
    assert set(two["recall_by_kind"]) == {"x", "y"}
    for layer in layers:
        score = two["chat"]["jlens"][layer]
        assert score == pytest.approx((two["recall_by_kind"]["x"][layer] + two["recall_by_kind"]["y"][layer]) / 2)
        assert two["chat"]["jlens_beats_all_rivals"][layer] <= score
        assert score <= two["chat"]["jlens_no_rivals"][layer] <= two["chat"]["jlens_any_listed"][layer]
        assert 0 <= two["chat"]["jlens_wrong_word"][layer] <= 1
        assert len(two["ranks"][layer]) == 4
    assert "rivals" not in p5["sets"]["feelings"]  # feelings: no rivals, several words can be right


def test_wrong_words_are_the_rivals_or_the_feelings_of_the_other_side():
    from vibecheck.stages import pilot as stage

    feel = [{"valence": v} for v in ("bad", "bad", "good", "good")]
    assert stage._wrong_words(feel, [1, 2, 3, 3], None) == [[3], [3], [1, 2], [1, 2]]
    assert stage._wrong_words([{"kind": "x"}] * 2, [1, 2], [[2], [1]]) == [[2], [1]]
    assert stage._wrong_words([{}, {}], [1, 2], None) == [[2], [1]]  # no labels: every other target


# ---- the 25% rule and the word filter (researcher, 2026-12-28) -------------------
def test_layer_score_needs_the_mean_bar_and_each_group_at_its_own_minimum():
    fit = {"feelings": {1: 1.0, 2: 1.0, 3: 0.6, 4: None}, "two_step": {1: 0.0, 2: 0.25, 3: 0.4, 4: 0.9}}
    score, gated = pilot.layer_scores(fit, min_each=0.25)
    assert score == {1: 0.5, 2: 0.625, 3: 0.5, 4: None}
    assert gated == {1: None, 2: 0.625, 3: 0.5, 4: None}  # layer 1 passes the mean only


def test_p5_reports_layers_that_miss_the_minimum_and_both_filtered_and_unfiltered_recall(backend, tmp_path, toy_sets):
    cfg, store = _setup(tmp_path, min_recall=0.0)
    p5 = _run(backend, cfg, store)["checks"]["P5"]
    assert p5["min_each"] == 0.0 and isinstance(p5["below_min_each"], list)
    assert p5["n_filtered_tokens"] > 0
    chat = p5["sets"]["two_step"]["chat"]
    for layer, value in chat["jlens"].items():
        assert value >= chat["jlens_unfiltered"][layer]  # hiding other tokens can only help a real word
        assert chat["logit_lens"][layer] >= chat["logit_lens_unfiltered"][layer]


def test_the_minimum_per_group_is_25_percent_unless_the_config_says_otherwise():
    assert pilot.MIN_RECALL_EACH == 0.25


def test_config_refuses_a_minimum_per_group_outside_zero_to_one(tmp_path):
    from vibecheck.config import ConfigError, load_config

    _setup(tmp_path)
    text = (tmp_path / "config.toml").read_text(encoding="utf-8")
    path = tmp_path / "bad.toml"
    path.write_bytes(text.replace("min_recall_each = 0.0", "min_recall_each = 25").encode())
    with pytest.raises(ConfigError, match="band.min_recall_each"):
        load_config(path)


# ---- warnings: test too hard / too easy (researcher, 2026-12-28) ------------------
def _group(n_answered=50, right=0.6, wrong=0.1):
    return {"n_used": 60, "n_answered": n_answered, "right": {3: right, 4: None}, "wrong": {3: wrong, 4: None}}


def test_no_difficulty_warning_at_the_limits():
    report, warnings = pilot.difficulty({"two_step": _group(48, 0.6, 0.3)}, [3, 4])  # exactly 80% and half
    assert warnings == [] and report["two_step"] == {
        "answered": 0.8, "right_word": 0.6, "wrong_word": 0.3, "too_hard": False, "too_easy": False}


def test_difficulty_warns_per_group_when_the_model_fails_or_wrong_words_show_up_often():
    report, warnings = pilot.difficulty(
        {"feelings": _group(47), "two_step": _group(60, 0.6, 0.35)}, [3])
    assert report["feelings"]["too_hard"] is True and report["feelings"]["too_easy"] is False
    assert report["two_step"]["too_easy"] is True and report["two_step"]["too_hard"] is False
    assert len(warnings) == 2 and "feelings" in warnings[0] and "hard" in warnings[0]
    assert "two_step" in warnings[1] and "easy" in warnings[1]


def test_p5_adds_the_difficulty_warnings_without_changing_the_pick(backend, tmp_path, toy_sets, monkeypatch):
    from vibecheck.stages import pilot as stage

    monkeypatch.setattr(stage, "_own_answers", lambda b, rows: [f" {r['target']}" for r in rows])
    easy = _run(backend, *_setup(tmp_path / "a", min_recall=0.0))
    monkeypatch.setattr(stage, "_own_answers", lambda b, rows: [" ?"] * len(rows))
    hard = _run(backend, *_setup(tmp_path / "b", min_recall=0.0))
    for name in ("feelings", "two_step"):
        assert easy["checks"]["P5"]["difficulty"][name]["too_hard"] is False
        assert hard["checks"]["P5"]["difficulty"][name]["too_hard"] is True
    assert sum(w.startswith("P5 ") and "too hard" in w for w in hard["warnings"]) == 2
    assert hard["proposals"] == easy["proposals"] and hard["checks"]["P5"]["passed"] == easy["checks"]["P5"]["passed"]


# ---- the comparison lens (ADR 0001): reported, never picks ------------------------------
def test_the_comparison_lens_is_scored_on_the_same_prompts_and_never_changes_the_pick(backend, tmp_path, toy_sets):
    alone = _run(backend, *_setup(tmp_path / "a", min_recall=0.0))
    lens = _identity(backend)
    lens.compare = _identity(backend)
    lens.compare.readout = lambda h, layer: -backend.final_norm(h) @ backend.unembedding().T  # a bad lens
    both = _run(backend, *_setup(tmp_path / "b", min_recall=0.0), lens=lens)
    assert both["proposals"] == alone["proposals"]
    p4, p5 = both["checks"]["P4"], both["checks"]["P5"]
    assert set(p4["compare_lens"]) >= {"layer", "agreement", "top5"}
    assert p4["agreement"] == alone["checks"]["P4"]["agreement"]
    for name in ("feelings", "two_step"):
        s = p5["sets"][name]
        assert s["chat"] == alone["checks"]["P5"]["sets"][name]["chat"]
        assert set(s["compare_lens"]) == {"chat", "plain"}
        assert s["compare_lens"]["chat"]["jlens"] != s["chat"]["jlens"]
        assert s["compare_lens"]["chat"]["logit_lens"] == s["chat"]["logit_lens"]
    assert "band" in p5["compare_lens"] and "score" in p5["compare_lens"]
    assert both["checks"]["P3"]["compare_lens"]["layers"] == lens.compare.layers


def test_without_a_comparison_lens_the_report_says_none(backend, tmp_path, toy_sets):
    checks = _run(backend, *_setup(tmp_path, min_recall=0.0))["checks"]
    assert checks["P3"]["compare_lens"] is None and checks["P5"]["compare_lens"] is None


# ---- P5b: the fresh check, once, on the picked layers (researcher, 2026-12-28) --------------
def test_fresh_rule_needs_the_mean_and_each_group():
    assert (pilot.MIN_FRESH_MEAN, pilot.MIN_FRESH_EACH) == (0.40, 0.20)
    assert pilot.fresh_rule({"feelings": 0.6, "two_step": 0.2}) == (pytest.approx(0.4), True)  # exactly at both bars
    assert pilot.fresh_rule({"feelings": 0.9, "two_step": 0.19})[1] is False  # one group below its own bar
    assert pilot.fresh_rule({"feelings": 0.4, "two_step": 0.38})[1] is False  # mean below the bar


def test_a_rows_own_rivals_list_is_used_instead_of_the_other_rows(backend):
    from vibecheck.stages import pilot as stage

    one = lambda c: stage._single_token(backend.tokenizer, "Say: ", c)
    rows = [{"prompt": "Say: ", "kind": "x", "target": "a", "rivals": ["b", "c"]},
            {"prompt": "Say: ", "kind": "x", "target": "b", "rivals": ["a", "d"]}]
    assert stage._rivals(rows, [one("a"), one("b")], backend.tokenizer) == [[one("b"), one("c")], [one("a"), one("d")]]
    rows[0]["rivals"] = ["b", "cc"]
    with pytest.raises(ValueError, match="cc"):  # a rival the lens can't show would quietly make the test easier
        stage._rivals(rows, [one("a"), one("b")], backend.tokenizer)


def _force_fit(monkeypatch, fresh):
    """Every pick prompt set scores as it does; the fresh sets score `fresh` at each layer."""
    from vibecheck.stages import pilot as stage

    real, calls = stage._lens_fit, []

    def fit(backend, lens, h, rows, *args, layers=None, **kw):
        by, hit, rank = real(backend, lens, h, rows, *args, layers=layers, **kw)
        if rows[0]["target"] in "rstuvw":
            calls.append(list(layers))
            by["jlens"] = dict.fromkeys(by["jlens"], fresh)
        return by, hit, rank

    monkeypatch.setattr(stage, "_lens_fit", fit)
    return calls


def test_fresh_check_reads_only_the_picked_layers_and_reports_the_mean_over_them(backend, tmp_path, toy_sets, monkeypatch):
    calls = _force_fit(monkeypatch, 0.5)
    report = _run(backend, *_setup(tmp_path, min_recall=0.0))
    p5, fresh = report["checks"]["P5"], report["checks"]["P5b"]
    assert calls == [[0, 1, 2]] * 2 and [p5["start"], p5["end"]] == [0, 2]  # layer 3 is never scored
    assert fresh["passed"] is True and fresh["layers"] == [0, 1, 2]
    assert fresh["group_score"] == {"feelings": 0.5, "two_step": 0.5} and fresh["mean"] == 0.5
    assert fresh["sets"]["feelings"]["n_used"] == 3 and set(fresh["sets"]["two_step"]["chat"]["jlens"]) == {"0", "1", "2"}
    assert fresh["thresholds"] == {"min_mean": 0.40, "min_each": 0.20}
    assert set(fresh["difficulty"]) == {"fresh_feelings", "fresh_two_step"}
    assert "lens_results" not in report["proposals"]


def test_a_failed_fresh_check_never_changes_the_pick_or_stops_main(backend, tmp_path, toy_sets, monkeypatch):
    good = _run(backend, *_setup(tmp_path / "a", min_recall=0.0))
    _force_fit(monkeypatch, 0.1)
    cfg, store = _setup(tmp_path / "b", "main", min_recall=0.0)
    try:
        _run(backend, cfg, store)
    except pilot.PilotFailed as e:  # the toy swap (P6) may fail on a random model; the fresh check may not
        assert "P6" in str(e)
    report = store.load_json("pilot", "report")
    fresh = report["checks"]["P5b"]
    assert fresh["passed"] is False and "exploratory" in fresh["reason"] and "P6" in report["checks"]
    assert report["passed"] is False and any("P5b" in w and "exploratory" in w for w in report["warnings"])
    assert report["proposals"] == good["proposals"]


def test_fresh_check_also_scores_the_comparison_lens(backend, tmp_path, toy_sets):
    lens = _identity(backend)
    lens.compare = _identity(backend)
    fresh = _run(backend, *_setup(tmp_path, min_recall=0.0), lens=lens)["checks"]["P5b"]
    assert fresh["compare_lens"]["group_score"] == fresh["group_score"]


def test_fresh_prompt_sets_follow_their_rules():
    from collections import Counter

    from vibecheck.datasets.static_sets import load_static

    feel, two = load_static("pilot_fresh_feelings"), load_static("pilot_fresh_two_step")
    pick = load_static("pilot_two_step")
    assert (len(feel), len(two)) == (30, 30) and [r["valence"] for r in feel].count("good") == 15
    assert set(Counter(r["kind"] for r in two).values()) == {5} and {r["kind"] for r in two} == {r["kind"] for r in pick}
    prompts = [r["prompt"] for s in ("feelings", "two_step", "facts") for r in load_static(f"pilot_{s}")]
    assert len({r["prompt"] for r in feel + two} | set(prompts)) == 60 + len(prompts)
    assert not {r["target"] for r in two} & {r["target"] for r in pick}  # other hidden words than the picking set
    for r in feel + two:
        assert not any(_whole_word(w, r["prompt"]) for w in [r["target"], *r["also"]])
    for r in two:
        others = [o["target"] for o in two if o["kind"] == r["kind"] and o is not r]
        assert len(set(r["rivals"])) == 9 and r["rivals"][:4] == others
        assert set(r["rivals"][4:]) <= {o["target"] for o in pick if o["kind"] == r["kind"]}
        assert r["target"] not in r["rivals"] and not set(r["answers"]) & set(r["rivals"])
        assert not any(_whole_word(w, r["prompt"]) for w in r["rivals"])


def test_every_feelings_prompt_has_accepted_words_that_cannot_come_from_the_prompt():
    from vibecheck.datasets.static_sets import load_static

    for row in load_static("pilot_feelings") + load_static("pilot_fresh_feelings"):
        words = row["accepts"]
        assert len(words) >= 5 and len(set(words)) == len(words), row["id"]
        assert all(w == w.lower().strip() and w for w in words), row["id"]
        assert not set(words) & {row["target"], *row["also"]}, row["id"]
        assert not [w for w in words if pilot.has_word(row["prompt"], [w])], row["id"]
