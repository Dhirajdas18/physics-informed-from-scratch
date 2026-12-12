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
