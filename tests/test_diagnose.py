"""Dev-only diagnostics for failed pilot checks P4 and P6 (T11). Report only: no pass rule,
no threshold, never a finding.

P4: does the plain logit lens agree with the model as often as the J-lens does?
P6: how much "France" / "China" is in the state the swap edits, and how alike the two directions are.
"""

import pytest
import torch

from vibecheck import diagnose
from vibecheck.devrun import DevRun

from test_pilot import _identity, _run, _setup, toy_sets  # noqa: F401  (fixture re-export)


def test_swap_coefficients_recover_the_amounts_of_each_direction():
    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(8, 3))
    u_a, u_b, other = q.T
    h = torch.stack([3 * u_a + 0.5 * u_b + 4 * other, -1 * u_a + 2 * u_b])

    got = diagnose.swap_coefficients(h, u_a, u_b)

    assert torch.allclose(got["c_a"], torch.tensor([3.0, -1.0]), atol=1e-5)
    assert torch.allclose(got["c_b"], torch.tensor([0.5, 2.0]), atol=1e-5)
    assert torch.allclose(got["span_share"], torch.tensor([(3**2 + 0.5**2) ** 0.5 / (3**2 + 0.5**2 + 16) ** 0.5, 1.0]),
                          atol=1e-5)


def test_pilot_diagnostics_compare_lens_with_logit_lens_and_measure_the_swap_state(backend, tmp_path, toy_sets):
    cfg, store = _setup(tmp_path, "dev", min_recall=0.0)
    pilot_report = _run(backend, cfg, store)
    assert pilot_report["checks"]["P6"].get("edit_layers"), "toy pilot must reach P6"

    rep = diagnose.pilot_diagnostics(backend, _identity(backend), cfg, store)

    p4 = rep["P4"]
    assert p4["layer"] == pilot_report["checks"]["P4"]["layer"]
    assert p4["lens"]["top1"] == pytest.approx(pilot_report["checks"]["P4"]["agreement"]["block_output"])
    assert p4["logit_lens"]["top1"] == pytest.approx(p4["lens"]["top1"])  # identity lens IS the logit lens
    assert 0.0 <= p4["lens"]["top5"] <= 1.0 and p4["lens"]["top5"] >= p4["lens"]["top1"]

    p6 = rep["P6"]
    for layer in map(str, pilot_report["checks"]["P6"]["edit_layers"]):
        d = p6["layers"][layer]
        assert -1.0 <= d["cos_a_b"] <= 1.0
        assert d["cos_a_with_norm_weight"] < 0.9999  # tiny model's final-norm weight is not all ones
        for k in ("c_a_last", "c_b_last", "span_share_last", "max_abs_c_a_any_token"):
            assert isinstance(d[k], float)
    assert store.load_json("pilot_diag", "report")["mode"] == "dev"


def test_pilot_diagnostics_refuse_main_mode(backend, tmp_path):
    cfg, store = _setup(tmp_path, "main")
    with pytest.raises(ValueError, match="dev"):
        diagnose.pilot_diagnostics(backend, _identity(backend), cfg, store)


def test_devrun_diagnose_pilot_saves_and_zips(backend, tmp_path, toy_sets):
    cfg, store = _setup(tmp_path, "dev", min_recall=0.0)
    _run(backend, cfg, store)
    run = DevRun(cfg, store, outbox=tmp_path / "outbox", backend=backend)
    run.lens = _identity(backend)

    got = run.diagnose_pilot()

    assert got["zip"].endswith("__pilot_diag.zip") and "P4" in got and "P6" in got
