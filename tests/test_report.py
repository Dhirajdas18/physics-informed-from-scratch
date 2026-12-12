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


def test_t2_shape(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    out = report.t2(steps=200)
    assert len(out["seeds"]) == 5 and len(out["data_only"]) == 5
    assert out["settings"]["lam"] == 1e-4
    assert out["ratio"]["of_means"] == (out["summary_data_only"]["mean_abs"]["mean"]
                                        / out["summary"]["mean_abs"]["mean"])
    per = [d["mean_abs"] / p["mean_abs"] for d, p in zip(out["data_only"], out["seeds"],
                                                         strict=True)]
    assert out["ratio"]["per_seed"]["min"] == min(per)
    assert out["ratio"]["seed0"] == per[0]
    for key in ("residual_rms_points", "residual_rms_grid", "data_term", "physics_term"):
        assert np.isfinite(out["summary"][key]["mean"])
    chk = out["numpy_check"]
    assert max(chk["x_max_abs"], chk["x1_max_abs"], chk["x2_max_abs"]) < 1e-12
    assert chk["grad_max_rel"] < 1e-10
    for name in ("t2_fit.png", "t2_loss.png", "t2_residual.png"):
        assert (tmp_path / "figs" / name).exists()


def test_residual_matches_hand_derivatives():
    import numpy as np

    from pinn import spring

    # one tanh unit, derivatives written out by hand
    W1, b1 = np.array([[0.7]]), np.array([0.1])
    W2, b2 = np.array([[1.5]]), np.array([-0.2])
    t = np.linspace(0, 1, 7)
    a = np.tanh(0.7 * t + 0.1)
    x = 1.5 * a - 0.2
    x1 = 1.5 * (1 - a**2) * 0.7
    x2 = 1.5 * (-2 * a * (1 - a**2)) * 0.49
    r = report.residual_np([(W1, b1), (W2, b2)], t, spring.D, spring.W0)
    assert np.allclose(r, x2 + 2 * spring.D * x1 + spring.W0**2 * x, rtol=0, atol=1e-12)
