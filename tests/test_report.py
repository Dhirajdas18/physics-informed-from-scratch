import json

from pinn import report, train


def test_t1_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    out = report.t1(steps=200)
    assert len(out["seeds"]) == 5
    for key in ("mean_abs", "max_abs", "rel_l2", "data_mse", "seconds", "first_step_below_1e-6",
                "late_loss_min", "late_loss_max"):
        assert set(out["summary"][key]) == {"mean", "min", "max"}
    assert out["exact_vs_ode_max_diff"] < 1e-8
    assert json.loads((tmp_path / "data" / "t1.json").read_text())["settings"]["steps"] == 200
    for name in ("t1_fit.png", "t1_loss.png"):
        assert (tmp_path / "figs" / name).exists()


def test_t1_scores_against_the_spring_it_trained_on(tmp_path, monkeypatch):
    import numpy as np

    from pinn import spring

    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path)
    monkeypatch.setattr(train, "get", lambda kind, seed, **o: {
        "net": None, "loss_curve": [(0, 1.0), (1, 0.5)], "seconds": 0.0})
    monkeypatch.setattr(train, "predict", lambda net, t: spring.exact(t, 4.0, 20.0))
    out = report.t1(d=4.0)
    assert out["summary"]["mean_abs"]["max"] < 1e-12
    assert out["summary"]["data_mse"]["max"] < 1e-12
    assert out["exact_vs_ode_max_diff"] < 1e-8
    assert np.isfinite(out["exact_vs_ode_max_diff"])
