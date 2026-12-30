"""T05 / spec 03: valence direction (emotions-paper method) and the held-out H1 test.

Pure functions are tested on toy tensors with a planted answer; one tiny-model stage run checks shapes and files.
"""

import pytest
import torch

from vibecheck import h1

SIGNS = [1, 1, 1, -1, -1, -1]


def planted(d_star: torch.Tensor, seed: int = 0, noise: float = 0.3):
    """6 emotion means: ±(2 or 1) along d* by valence sign (mixed intensity), plus small noise elsewhere."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.tensor([2.0, 1.0, 1.5, 2.0, 1.0, 1.5]) * torch.tensor(SIGNS, dtype=torch.float32)
    means = scale[:, None] * d_star[None, :] + noise * torch.randn(6, d_star.numel(), generator=g)
    return means + 5.0  # a shared offset the centring must remove


def unit(x):
    return x / x.norm()


# ---- emotion vectors, PC1, sign ------------------------------------------------------------

def test_planted_direction_is_recovered():
    d_star = unit(torch.randn(16, generator=torch.Generator().manual_seed(1)))
    result = h1.valence_direction(h1.emotion_vectors(planted(d_star)), SIGNS)
    assert abs(torch.dot(result.v, d_star)) > 0.95


def test_flipping_the_planted_direction_flips_v_so_positive_emotions_still_score_higher():
    d_star = unit(torch.randn(16, generator=torch.Generator().manual_seed(1)))
    v_up = h1.valence_direction(h1.emotion_vectors(planted(d_star)), SIGNS).v
    E_down = -h1.emotion_vectors(planted(d_star))  # the same toy, planted direction flipped
    v_down = h1.valence_direction(E_down, SIGNS).v
    assert torch.dot(v_up, d_star) > 0.95
    assert torch.dot(v_down, d_star) < -0.95
    scores = E_down @ v_down
    assert scores[:3].min() > scores[3:].max()


def test_the_sign_comes_from_valence_labels_not_from_the_svd():
    E = h1.emotion_vectors(planted(unit(torch.randn(16, generator=torch.Generator().manual_seed(1)))))
    v = h1.valence_direction(E, SIGNS).v
    v_relabelled = h1.valence_direction(E, [-s for s in SIGNS]).v  # same vectors, valence labels swapped
    assert torch.allclose(v_relabelled, -v)


def test_emotion_vectors_sum_to_zero():
    E = h1.emotion_vectors(planted(unit(torch.ones(16))))
    assert E.shape == (6, 16)
    assert torch.allclose(E.sum(0), torch.zeros(16), atol=1e-5)


def test_explained_variance_is_one_for_collinear_vectors_and_in_unit_range_otherwise():
    line = torch.tensor([3.0, -1.0, 2.0, -2.0, 1.0, -3.0])[:, None] * unit(torch.arange(1.0, 9.0))[None, :]
    assert h1.valence_direction(h1.emotion_vectors(line), SIGNS).explained_variance == pytest.approx(1.0, abs=1e-5)
    noisy = h1.valence_direction(h1.emotion_vectors(torch.randn(6, 8)), SIGNS).explained_variance
    assert 0.0 <= noisy <= 1.0


def test_sign_correlation_is_reported_as_an_absolute_value():
    d_star = unit(torch.randn(16, generator=torch.Generator().manual_seed(1)))
    up = h1.valence_direction(h1.emotion_vectors(planted(d_star)), SIGNS).sign_corr
    down = h1.valence_direction(-h1.emotion_vectors(planted(d_star)), SIGNS).sign_corr
    assert up == pytest.approx(down, abs=1e-5)
    assert 0.9 < up <= 1.0


# ---- story activation: only the story's own tokens, after skip_tokens --------------------------

def test_huge_values_at_template_and_skipped_positions_do_not_change_the_story_mean(backend):
    text = "The rain stopped and the dog came home."
    prompt = backend.build_prompt([{"role": "user", "content": text}], add_generation_prompt=False)
    # Char tokenizer: "<|im_start|>" + "user\n" = 6 template tokens, then one token per story char.
    n_tokens = len(backend.tokenizer(prompt, add_special_tokens=False)["input_ids"])
    first, skip = 6, 10
    span = h1.story_span(backend.tokenizer, prompt, text, skip)
    assert (span.start, span.end, span.short) == (first + skip, first + len(text), False)

    h = torch.randn(n_tokens, 8)
    expected = h[first + skip : first + len(text)].mean(0)
    h[:first + skip] = 1e6
    h[first + len(text):] = -1e6  # closing template tokens
    assert torch.allclose(h1.span_mean(h, span), expected)


def test_a_story_shorter_than_skip_tokens_uses_all_its_tokens_and_is_flagged(backend):
    text = "Sunny."
    prompt = backend.build_prompt([{"role": "user", "content": text}], add_generation_prompt=False)
    span = h1.story_span(backend.tokenizer, prompt, text, skip=10)
    assert (span.start, span.end, span.short) == (6, 6 + len(text), True)


def test_a_story_with_blank_lines_at_its_ends_is_found_in_a_template_that_trims_them(backend):
    """Qwen's chat template trims the message; two main-004 stories end in blank lines (h1 crashed, 2026-12-30)."""
    clean = "Sunny day at the beach."
    prompt = backend.build_prompt([{"role": "user", "content": clean}], add_generation_prompt=False)
    want = h1.story_span(backend.tokenizer, prompt, clean, skip=3)
    assert h1.story_span(backend.tokenizer, prompt, f" {clean}\n\n", skip=3) == want


def test_control_direction_is_the_unit_formal_minus_casual_mean():
    formal = torch.tensor([[3.0, 1.0, 0.0], [5.0, 1.0, 0.0]])
    casual = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    c = h1.control_direction(formal, casual)
    assert torch.allclose(c, torch.tensor([1.0, 0.0, 0.0]))


# ---- the held-out test: projection + threshold -------------------------------------------------

def test_threshold_is_the_midpoint_of_positive_and_negative_training_means():
    scores = torch.tensor([4.0, 6.0, -2.0, 0.0])
    assert h1.threshold(scores, [1, 1, -1, -1]) == pytest.approx(2.0)


def test_threshold_depends_only_on_training_stories():
    train, labels = torch.tensor([3.0, 1.0, -1.0, -3.0]), [1, 1, -1, -1]
    before = h1.held_out_test(train, labels, torch.tensor([5.0, -5.0]), [1, -1], n_bootstrap=50, seed=0)
    after = h1.held_out_test(train, labels, torch.tensor([9.0, 2.0, 0.5]), [-1, -1, 1], n_bootstrap=50, seed=0)
    assert before.threshold == after.threshold == pytest.approx(0.0)


def test_ties_at_the_threshold_predict_minus_one():
    assert h1.predict(torch.tensor([1.0, 2.0, 3.0]), theta=2.0).tolist() == [-1, -1, 1]


def test_separable_scores_give_accuracy_one_and_shuffled_labels_about_one_half():
    g = torch.Generator().manual_seed(0)
    labels = [1] * 500 + [-1] * 500
    scores = torch.tensor(labels, dtype=torch.float32) * (1 + torch.rand(1000, generator=g))
    assert h1.accuracy(h1.predict(scores, 0.0), labels) == 1.0
    shuffled = [labels[i] for i in torch.randperm(1000, generator=g).tolist()]
    assert h1.accuracy(h1.predict(scores, 0.0), shuffled) == pytest.approx(0.5, abs=0.06)


def test_bootstrap_ci_is_reproducible_with_a_seed_and_contains_the_point_estimate():
    correct = [True] * 30 + [False] * 10
    a = h1.bootstrap_ci(correct, n_bootstrap=500, seed=7)
    b = h1.bootstrap_ci(correct, n_bootstrap=500, seed=7)
    assert a == b
    assert a[0] <= 0.75 <= a[1]
    assert 0.0 <= a[0] < a[1] <= 1.0


@pytest.mark.parametrize(("acc", "lo", "corr", "ok"), [
    (0.80, 0.60, 0.70, True),    # every boundary exactly met
    (0.79, 0.60, 0.90, False),   # accuracy just below
    (0.90, 0.50, 0.90, False),   # CI lower bound must be strictly above 0.5
    (0.90, 0.51, 0.69, False),   # sign correlation below min_sign_corr
])
def test_pass_rule_boundaries(acc, lo, corr, ok):
    assert h1.passes(acc, lo, corr, min_accuracy=0.80, min_sign_corr=0.7) is ok


# ---- band layers and read layer come only from config -----------------------------------------

def test_band_layers_are_the_lens_layers_inside_the_band():
    cfg = {"lens": {"layers": [0, 4, 8, 12, 16]}, "band": {"start": 4, "end": 12}, "h1": {"read_layer": 8}}
    assert h1.band_layers(cfg) == [4, 8, 12]


@pytest.mark.parametrize("missing", ["lens.layers", "band.start", "band.end", "h1.read_layer"])
def test_a_missing_band_key_is_named_in_the_error(missing):
    cfg = {"lens": {"layers": [0, 4, 8]}, "band": {"start": 0, "end": 8}, "h1": {"read_layer": 4}}
    section, key = missing.split(".")
    del cfg[section][key]
    with pytest.raises(ValueError, match=missing):
        h1.band_layers(cfg)


def test_a_read_layer_outside_the_band_is_refused():
    cfg = {"lens": {"layers": [0, 4, 8, 12]}, "band": {"start": 4, "end": 8}, "h1": {"read_layer": 12}}
    with pytest.raises(ValueError, match="h1.read_layer"):
        h1.band_layers(cfg)


# ---- the stage on the tiny model (numbers are junk; shapes, files and the schema are not) -----

@pytest.fixture(scope="module")
def h1_run(tmp_path_factory):
    from conftest import make_tiny_model, make_tiny_tokenizer
    from test_runner import dev_config_frozen

    from vibecheck.backend import Backend
    from vibecheck.runner import run_stage

    backend = Backend(make_tiny_model(), make_tiny_tokenizer(), max_length=4096)
    cfg, store = dev_config_frozen(tmp_path_factory.mktemp("h1"))
    run_stage("data", cfg, store, backend=backend)
    run_stage("h1", cfg, store, backend=backend)
    return cfg, store, backend


def test_stage_saves_unit_float32_directions_per_band_layer(h1_run):
    cfg, store, backend = h1_run
    tensors = store.load_tensors("h1", "directions")
    assert set(tensors) == {f"{kind}/{layer}" for kind in ("valence", "valence_half1", "valence_half2", "control", "emotion_vectors")
                            for layer in (1, 2, 3)}
    for layer in (1, 2, 3):
        for kind in ("valence", "control"):
            t = tensors[f"{kind}/{layer}"]
            assert t.dtype == torch.float32 and t.shape == (backend.d_model,)
            assert abs(float(t.norm()) - 1.0) < 1e-5
        e = tensors[f"emotion_vectors/{layer}"]
        assert e.dtype == torch.float32 and e.shape == (cfg["h1"]["n_emotions"], backend.d_model)


def test_stage_writes_a_schema_valid_report(h1_run):
    cfg, store, _ = h1_run
    report = store.load_json("h1", "report")
    assert report["band_layers"] == [1, 2, 3] and report["read_layer"] == 2
    assert len(report["emotions"]) == cfg["h1"]["n_emotions"]
    assert set(report["n_short"]) == {"stories", "heldout", "formal_pairs"}
    assert set(report["layers"]) == {"1", "2", "3"}
    for row in report["layers"].values():
        assert 0.0 <= row["explained_variance"] <= 1.0
        assert 0.0 <= row["sign_corr"] <= 1.0
        assert -1.0 <= row["cos_valence_control"] <= 1.0
        assert isinstance(row["valence_control_parallel"], bool)
    test = report["test"]
    n_heldout = cfg["data"]["n_heldout_generated"] + cfg["data"]["n_heldout_ai_only"]
    assert test["layer"] == 2 and test["n"] <= n_heldout
    assert 0.0 <= test["accuracy"] <= 1.0
    assert test["ci95"][0] <= test["accuracy"] <= test["ci95"][1]
    assert {"heldout_generated", "heldout_ai_only"} <= set(test["subsets"])
    assert any(name.startswith("format:") for name in test["subsets"])
    assert test["rule"] == {"min_accuracy": 0.80, "ci_low_above": 0.5, "min_sign_corr": 0.7}
    assert isinstance(test["passed"], bool) and isinstance(test["threshold"], float)
    assert isinstance(report["warnings"], list)


def test_stage_follows_lens_hook_block_input_reads_the_block_before(h1_run, tmp_path):
    """Same convention as the pilot and h2: with block_input, lens layer l uses block l-1's output."""
    from vibecheck.config import load_config
    from vibecheck.runner import run_stage
    from vibecheck.store import Store

    cfg, store, backend = h1_run
    text = cfg.text
    assert 'hook = "block_output"' in text
    p = tmp_path / "config.block_input.toml"
    p.write_bytes(text.replace('hook = "block_output"', 'hook = "block_input"', 1).encode("utf-8"))
    cfg_in = load_config(p)
    store_in = Store(tmp_path / "results", cfg_in)
    run_stage("data", cfg_in, store_in, backend=backend)
    run_stage("h1", cfg_in, store_in, backend=backend)

    out = store.load_tensors("h1", "directions")
    inp = store_in.load_tensors("h1", "directions")
    for layer in (2, 3):  # lens layer l under block_input == block l-1's output == layer l-1 under block_output
        assert torch.allclose(inp[f"valence/{layer}"], out[f"valence/{layer - 1}"], atol=1e-5)
        assert torch.allclose(inp[f"control/{layer}"], out[f"control/{layer - 1}"], atol=1e-5)
    assert store_in.load_json("h1", "report")["hook"] == "block_input"
    assert store.load_json("h1", "report")["hook"] == "block_output"
