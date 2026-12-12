import math

import numpy as np
import pytest
import torch

from pinn import models, report, train


@pytest.fixture(autouse=True)
def _runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)


def test_plain_keys_unchanged():
    # topic 2 and 3 weights stay valid: fix settings join the key only when a fix is set
    assert train.run_key(train.settings("pinn")) == "04c92bb3"
    assert train.run_key(train.settings("pinn", w0=40.0, n_phys=60)) == "5f96de4f"
    s = train.settings("pinn", fix="fourier")
    assert s["sigma"] == 10.0 and s["m"] == 256
    assert train.settings("pinn", fix="anneal")["alpha"] == 0.9
    assert train.settings("pinn", fix="causal")["eps"] == [1e-2, 1e-1, 1.0, 10.0, 100.0]
    with pytest.raises(ValueError):
        train.settings("pinn", fix="magic")
    with pytest.raises(ValueError):
        train.settings("pinn", sigma=3.0)  # a fix's setting without that fix


def test_fourier_features_formula():
    torch.manual_seed(0)
    net = models.FourierMLP(m=256, sigma=10.0).double()
    t = torch.linspace(0, 1, 7, dtype=torch.float64)[:, None]
    B = net.B
    want = torch.cat([torch.cos(2 * math.pi * t * B), torch.sin(2 * math.pi * t * B)], dim=1)
    assert torch.allclose(net.features(t), want)
    assert 7 < B.std().item() < 13  # N(0, 10^2), 256 draws
    assert net(t).shape == (7, 1)


def test_anneal_weight_by_hand():
    g_r = [torch.tensor([1.0, -4.0]), torch.tensor([2.0])]
    g_d = [torch.tensor([0.5, -0.5]), torch.tensor([2.0])]
    # max |g_r| = 4; mean |g_d| = (0.5 + 0.5 + 2) / 3 = 1
    assert train.anneal_weight(g_r, g_d) == pytest.approx(4.0)


def test_causal_weights_by_hand():
    r2 = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    w = train.causal_weights(r2, eps=0.5)
    want = torch.exp(-0.5 * torch.tensor([0.0, 1.0, 3.0, 6.0]))
    assert torch.allclose(w, want) and not w.requires_grad


@pytest.mark.parametrize("fix", ["fourier", "anneal", "causal"])
def test_fix_runs_and_caches(fix):
    a = train.get("pinn", 0, fix=fix, steps=40)
    b = train.get("pinn", 0, fix=fix, steps=40)
    t = np.linspace(0, 1, 9)
    assert np.array_equal(train.predict(a["net"], t), train.predict(b["net"], t))
    assert a["loss_curve"][-1][0] <= 40
    assert np.isfinite(a["loss_curve"][-1][1])


def test_causal_budget_and_stages():
    out = train.train(train.settings("pinn", fix="causal", steps=50), 0)
    assert out["steps_done"] <= 50
    assert out["eps_reached"] in [1e-2, 1e-1, 1.0, 10.0, 100.0]


def test_residual_of_fourier_net_matches_hand_for_plain():
    torch.manual_seed(0)
    net = models.mlp()
    t = np.linspace(0, 1, 11)
    from pinn import numpy_mlp

    a = report.residual(net, t, 2.0, 20.0)
    b = report.residual_np(numpy_mlp.params_from_torch(net), t, 2.0, 20.0)
    assert np.allclose(a, b, rtol=0, atol=1e-9)


def test_scaled_residual_is_post_hoc_option():
    # post-hoc check (README topic 4): annealing and causal weights see r / w0^2
    assert "scaled" not in train.settings("pinn", fix="anneal")
    assert train.settings("pinn", fix="anneal", scaled=True)["scaled"] is True
    with pytest.raises(ValueError):
        train.settings("pinn", scaled=True)  # only with annealing or causal
    with pytest.raises(ValueError):
        train.settings("pinn", fix="fourier", scaled=True)
    def last_extra(fix, steps, **kw):
        s = train.settings("pinn", fix=fix, steps=steps, **kw)
        return train.train(s, 0)["loss_curve"][-1][4]

    # r^2 shrinks by w0^4 = 1.6e5, so the annealed data weight falls with it
    assert last_extra("anneal", 20, scaled=True) < last_extra("anneal", 20) / 1e3
    assert last_extra("causal", 5, scaled=True) > last_extra("causal", 5)


def test_causal_weights_exact_prefix_in_float32():
    # cumsum(r2) - r2 cancels in float32 when one r^2 dwarfs the sum before it (review finding)
    r2 = torch.tensor([1e-3, 1e6, 1.0], dtype=torch.float32)
    w = train.causal_weights(r2, eps=100.0)
    assert w[0].item() == 1.0
    assert w[1].item() == pytest.approx(math.exp(-0.1), rel=1e-5)
    from pinn import numpy_mlp
    wn = numpy_mlp.causal_weights(r2.numpy(), eps=100.0)
    assert wn[1] == pytest.approx(math.exp(-0.1), rel=1e-5)


def test_anneal_terms_on_the_same_scale_as_plain():
    # anneal logs (data, mean r^2, lam_d); the loss / lam_d = data + mean r^2 / lam_d
    assert report.loss_terms((0, 9.0, 0.5, 4.0, 8.0), "anneal") == (0.5, 0.5)
    assert report.loss_terms((0, 9.0, 0.5, 4.0), None) == (0.5, 4.0)
    assert report.loss_terms((0, 9.0, 0.5, 4.0, 0.0), "causal") == (0.5, 4.0)


def test_saved_json_is_strict(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DATA", tmp_path)
    report._save("x", {"a": float("nan"), "b": [1.0, float("nan")], "c": {"d": float("nan")}})
    import json
    out = json.loads((tmp_path / "x.json").read_text(), parse_constant=lambda c: 1 / 0)
    assert out == {"a": None, "b": [1.0, None], "c": {"d": None}}
