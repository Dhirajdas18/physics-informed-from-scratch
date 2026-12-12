import numpy as np
import pytest
import torch

from pinn import report, train


@pytest.fixture(autouse=True)
def _runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)


def test_cache_key_changes_with_settings():
    base = train.run_key(train.settings("data"))
    assert train.run_key(train.settings("data")) == base
    assert train.run_key(train.settings("data", steps=200)) != base
    assert train.run_key(train.settings("data", lr=1e-2)) != base


def test_settings_rejects_unknown():
    with pytest.raises(ValueError):
        train.settings("data", stepz=10)


def test_get_uses_cache():
    a = train.get("data", 0, steps=200)
    b = train.get("data", 0, steps=200)
    assert len(list(train.RUNS.glob("*.pt"))) == 1
    for p, q in zip(a["net"].parameters(), b["net"].parameters(), strict=True):
        assert torch.equal(p, q)
    assert a["loss_curve"][0][0] == 0 and a["loss_curve"][-1][0] == 200
    assert a["loss_curve"][-1][1] < a["loss_curve"][0][1]


def test_errors_known_values():
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    true = np.array([1.0, 1.0, 1.0, 2.0])
    mask = np.array([False, True, True, True])
    e = report.errors(pred, true, mask)
    assert e["mean_abs"] == pytest.approx(5 / 3)
    assert e["max_abs"] == pytest.approx(2.0)
    assert e["rel_l2"] == pytest.approx(np.sqrt(1 + 4 + 4) / np.sqrt(1 + 1 + 4))


def test_data_key_unchanged():
    # topic 1's cached weights stay valid: PINN-only settings must not enter the data key
    assert train.run_key(train.settings("data")) == "f7923f94"
    with pytest.raises(ValueError):
        train.settings("data", lam=1e-3)


def test_pinn_settings():
    s = train.settings("pinn")
    assert s["lam"] == 1e-4 and s["n_phys"] == 30
    assert train.run_key(train.settings("pinn", lam=1e-3)) != train.run_key(s)


def test_pinn_loss_matches_numpy():
    from pinn import models, numpy_mlp, spring

    torch.manual_seed(1)
    net = models.mlp().double()
    t_data, _ = spring.data(spring.grid())
    t, x = t_data[:, None], spring.exact(t_data)[:, None]
    tp = np.linspace(0, 1, 30)[:, None]
    total, data, phys = train.pinn_loss(net, torch.from_numpy(t), torch.from_numpy(x),
                                        torch.from_numpy(tp), spring.D, spring.W0, 1e-4)
    ref, parts, _ = numpy_mlp.pinn_grads(numpy_mlp.params_from_torch(net), t, x, tp,
                                         spring.D, spring.W0, 1e-4)
    assert total.item() == pytest.approx(ref, rel=1e-12)
    assert data.item() == pytest.approx(parts["data"], rel=1e-12)
    assert phys.item() == pytest.approx(parts["physics"], rel=1e-12)


def test_pinn_get_caches():
    a = train.get("pinn", 0, steps=200)
    b = train.get("pinn", 0, steps=200)
    assert len(list(train.RUNS.glob("pinn-*.pt"))) == 1
    for p, q in zip(a["net"].parameters(), b["net"].parameters(), strict=True):
        assert torch.equal(p, q)
    assert all(len(c) == 4 for c in a["loss_curve"])
    step, total, data, phys = a["loss_curve"][-1]
    assert step == 200 and total == pytest.approx(data + phys, rel=1e-5)
    assert total < a["loss_curve"][0][1]


def test_physics_points_span_T():
    tp = train.physics_points(train.settings("pinn", T=4.0, n_phys=120))
    assert tp.shape == (120, 1) and tp[0, 0] == 0 and tp[-1, 0] == pytest.approx(4.0)
    assert train.settings("pinn")["T"] == 1.0
    with pytest.raises(ValueError):
        train.settings("data", T=2.0)
