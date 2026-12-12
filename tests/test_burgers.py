import numpy as np
import pytest
import torch

from pinn import burgers, train


@pytest.fixture(autouse=True)
def _runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)


def test_eval_grid_is_the_papers():
    x, t = burgers.grid()
    assert np.allclose(x, np.linspace(-1, 1, 256)) and np.allclose(t, np.linspace(0, 0.99, 100))


def test_exact_solution_properties():
    x, t = burgers.grid()
    u = burgers.exact(x, t[:30])
    assert u.shape == (256, 30)
    assert np.allclose(u[:, 0], -np.sin(np.pi * x))
    assert np.allclose(u, -u[::-1], atol=1e-12)  # odd in x
    assert np.abs(u[[0, -1]]).max() < 1e-12  # boundaries


def test_fd_converges_to_exact_at_second_order():
    x, t = burgers.grid()
    t = t[::10]
    ref = burgers.exact(x, t)
    e1 = burgers.rel_l2(burgers.fd_solve(255, t)["u"], ref)
    e2 = burgers.rel_l2(burgers.fd_solve(510, t)["u"], ref)
    assert 3.5 < e1 / e2 < 4.5
    assert burgers.rel_l2(burgers.fd_solve(128, t)["u"], ref) > e1  # off-node grid still works


def test_points_follow_the_authors_code():
    p = burgers.points(0)
    assert p["xu"].shape == (100, 2) and p["xf"].shape == (10_456, 2)
    x, t = burgers.grid()
    assert np.all((p["xf"][:, 0] >= -1) & (p["xf"][:, 0] <= 1))
    assert np.all((p["xf"][:, 1] >= 0) & (p["xf"][:, 1] <= t[-1]))
    on_edge = (p["xu"][:, 1] == 0) | (np.abs(p["xu"][:, 0]) == 1)
    assert on_edge.all()
    assert np.allclose(p["u"][:, 0], burgers.exact_at(p["xu"]), atol=1e-12)
    assert not np.array_equal(p["xu"], burgers.points(1)["xu"])


def test_raissi_net_shape_and_init():
    torch.manual_seed(0)
    net = burgers.raissi_net()
    assert sum(q.numel() for q in net.parameters()) == 3021
    lin = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
    assert len(lin) == 9 and all((m.bias == 0).all() for m in lin)
    w = lin[1].weight
    assert w.abs().max() <= 2 * np.sqrt(2 / 40) + 1e-6  # truncated at 2 std


def test_residual_matches_finite_differences():
    torch.manual_seed(0)
    net = burgers.raissi_net().double()
    X = torch.tensor([[0.3, 0.4], [-0.7, 0.1]], dtype=torch.float64)
    r = burgers.residual(net, X.clone().requires_grad_(True))[:, 0].detach().numpy()

    def f(x, t):
        return net(burgers.scale(torch.tensor([[x, t]], dtype=torch.float64))).item()

    h = 1e-4
    for (x, t), ri in zip(X.numpy(), r, strict=True):
        u = f(x, t)
        ut = (f(x, t + h) - f(x, t - h)) / (2 * h)
        ux = (f(x + h, t) - f(x - h, t)) / (2 * h)
        uxx = (f(x + h, t) - 2 * u + f(x - h, t)) / h**2
        assert ri == pytest.approx(ut + u * ux - burgers.NU * uxx, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("method", ["lbfgs", "adam"])
def test_training_runs_and_caches(method):
    a = burgers.get(method, 0, budget=5)
    b = burgers.get(method, 0, budget=5)
    x, t = burgers.grid()
    ua, ub = burgers.predict(a["net"], x, t[:3]), burgers.predict(b["net"], x, t[:3])
    assert np.array_equal(ua, ub) and ua.shape == (256, 3)
    assert a["seconds"] > 0 and a["iterations"] >= 1


def test_lbfgs_records_why_it_stopped():
    a = burgers.get("lbfgs", 0, budget=3)
    b = burgers.get("lbfgs", 0, budget=3)  # cached copy keeps it
    assert isinstance(a["stop"], str) and a["stop"] and a["stop"] == b["stop"]
    assert burgers.get("adam", 0, budget=2)["stop"] == "step budget"


def test_fd_solve_says_when_the_solver_fails(monkeypatch):
    class Fail:
        success, message, y = False, "Required step size is less than spacing", np.zeros((254, 3))

    monkeypatch.setattr(burgers, "solve_ivp", lambda *a, **k: Fail())
    with pytest.raises(RuntimeError, match="Required step size"):
        burgers.fd_solve(255, burgers.grid()[1])
