import numpy as np
import pytest

from pinn import fits, spring


def test_inverse_data_layouts_and_noise():
    t, y = spring.inverse_data(10, "post", 0.0, seed=0)
    assert np.array_equal(t, spring.data(spring.grid())[0])  # the post's 10 times exactly
    assert np.allclose(y, spring.exact(t))
    t, y = spring.inverse_data(30, "full", 0.0, seed=0)
    assert len(t) == 30 and t[0] == 0 and t[-1] == 1
    _, a = spring.inverse_data(30, "full", 0.05, seed=3)
    _, b = spring.inverse_data(30, "full", 0.05, seed=3)
    _, c = spring.inverse_data(30, "full", 0.05, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert 0.02 < np.std(a - spring.exact(t)) < 0.08
    with pytest.raises(ValueError):
        spring.inverse_data(10, "half", 0.0, 0)


@pytest.mark.parametrize("method", ["closed_form", "ode"])
def test_fit_recovers_exact_constants(method):
    t, y = spring.inverse_data(30, "full", 0.0, seed=0)
    out = getattr(fits, method)(t, y, d0=3.0, w00=15.0)
    assert out["d"] == pytest.approx(2.0, abs=1e-5)
    assert out["w0"] == pytest.approx(20.0, abs=1e-5)
    assert out["seconds"] >= 0


def test_closed_form_start_values():
    t, y = spring.inverse_data(10, "post", 0.0, seed=0)
    p0 = fits.closed_form_start(y, 3.0, 15.0)
    assert p0 == pytest.approx([1.0, 3.0, np.sqrt(15**2 - 9), 0.0])


import math  # noqa: E402

import torch  # noqa: E402

from pinn import models, numpy_mlp, train  # noqa: E402


@pytest.fixture(autouse=True)
def _runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)


def _torch_inverse(steps):
    """Reference: float64 torch loop of the inverse loss, Adam on net weights and log d, log w0."""
    torch.manual_seed(0)
    net = models.mlp().double()
    t, y = spring.inverse_data(10, "post", 0.01, seed=0)
    t_, y_ = torch.tensor(t[:, None]), torch.tensor(y[:, None])
    tp = torch.linspace(0, 1, 30, dtype=torch.float64)[:, None].requires_grad_(True)
    a = torch.tensor(math.log(3.0), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(math.log(15.0), dtype=torch.float64, requires_grad=True)
    init = numpy_mlp.params_from_torch(net)
    opt = torch.optim.Adam([*net.parameters(), a, b], lr=1e-3)
    for _ in range(steps):
        r = train.residual(net, tp, a.exp(), b.exp())
        loss = ((net(t_) - y_) ** 2).mean() + 1e-4 * (r**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return init, t, y, numpy_mlp.params_from_torch(net), a.exp().item(), b.exp().item()


def test_constant_grads_match_autograd():
    torch.manual_seed(1)
    net = models.mlp().double()
    params = numpy_mlp.params_from_torch(net)
    t = np.linspace(0, 1, 30)[:, None]
    a = torch.tensor(math.log(3.0), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(math.log(15.0), dtype=torch.float64, requires_grad=True)
    tp = torch.tensor(t).requires_grad_(True)
    loss = (train.residual(net, tp, a.exp(), b.exp()) ** 2).mean()
    ga, gb = torch.autograd.grad(loss, [a, b])
    ours = numpy_mlp.constant_grads(params, t, 3.0, 15.0)
    assert ours[0] == pytest.approx(ga.item(), rel=1e-12)
    assert ours[1] == pytest.approx(gb.item(), rel=1e-12)


def test_numpy_inverse_fit_matches_torch():
    init, t, y, want, d_want, w_want = _torch_inverse(50)
    params, d, w0 = numpy_mlp.inverse_fit(init, t[:, None], y[:, None],
                                          np.linspace(0, 1, 30)[:, None], 3.0, 15.0, 1e-4, 1e-3, 50)
    assert d == pytest.approx(d_want, rel=1e-10) and w0 == pytest.approx(w_want, rel=1e-10)
    for (W, bb), (Wt, bt) in zip(params, want, strict=True):
        assert np.allclose(W, Wt, rtol=0, atol=1e-10) and np.allclose(bb, bt, rtol=0, atol=1e-10)


def test_inverse_settings_and_training():
    s = train.settings("inverse")
    assert (s["n_data"], s["span"], s["noise"], s["d0"], s["w00"]) == (10, "post", 0.0, 3.0, 15.0)
    assert s["lam"] == 1e-4 and s["n_phys"] == 30
    assert train.run_key(train.settings("pinn")) == "04c92bb3"  # earlier keys unchanged
    a = train.get("inverse", 0, steps=30, d0=1.0, w00=30.0, noise=0.05)
    b = train.get("inverse", 0, steps=30, d0=1.0, w00=30.0, noise=0.05)
    assert a["consts"] == b["consts"]
    step, *_, d_hat, w_hat = a["loss_curve"][-1]
    assert step == 30 and (d_hat, w_hat) == pytest.approx(a["consts"], rel=1e-6)
    assert d_hat != 1.0 and w_hat != 30.0  # they move


def test_ode_fit_curve_extrapolates_clean_data():
    t, y = spring.inverse_data(10, "post", 0.0, seed=0)
    f = fits.ode(t, y, d0=3.0, w00=15.0)
    tt = spring.grid()
    assert np.max(np.abs(fits.ode_curve(f, tt) - spring.exact(tt))) < 1e-6
