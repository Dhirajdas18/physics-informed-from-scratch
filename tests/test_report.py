import json
from pathlib import Path

import numpy as np
import pytest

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


def _small_t3(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    monkeypatch.setattr(report, "LAMS", (1e-4, 1e-2))
    monkeypatch.setattr(report, "NPHYS", (10, 30))
    monkeypatch.setattr(report, "W0S", (20.0, 40.0))
    monkeypatch.setattr(report, "TS", (1.0, 2.0))
    monkeypatch.setattr(report, "SEEDS", range(2))


def test_t3_shape(tmp_path, monkeypatch):
    _small_t3(monkeypatch, tmp_path)
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    out = report.t3(steps=50)
    assert [r["value"] for r in out["sweeps"]["lam"]] == [1e-4, 1e-2]
    assert [r["value"] for r in out["sweeps"]["n_phys"]] == [10, 30]
    assert [(c["w0"], c["T"], c["n_phys"]) for c in out["cases"]] == [
        (20.0, 1.0, 30), (40.0, 1.0, 60), (20.0, 2.0, 60)]
    for c in out["cases"]:
        assert c["fails"] == (c["summary"]["rel_l2"]["mean"] > 0.3)
        assert set(c["summary"]) >= {"rel_l2", "amplitude_ratio", "residual_rel", "data_term",
                                     "physics_term"}
    for name in ("t3_sweeps.png", "t3_cases.png"):
        assert (tmp_path / "figs" / name).exists()


def test_t3_scores_each_case_against_its_own_spring(tmp_path, monkeypatch):
    import numpy as np

    from pinn import spring

    _small_t3(monkeypatch, tmp_path)
    seen = []

    def fake_get(kind, seed, **o):
        s = train.settings(kind, **o)
        seen.append(s)
        return {"net": s, "loss_curve": [(0, 1.0, 0.5, 0.5)], "seconds": 0.0}

    monkeypatch.setattr(train, "get", fake_get)
    monkeypatch.setattr(train, "predict", lambda s, t: spring.exact(t, s["d"], s["w0"]))
    monkeypatch.setattr(report, "residual", lambda s, t, d, w0: np.zeros_like(t))
    out = report.t3()
    for c in out["cases"]:
        assert c["summary"]["rel_l2"]["max"] < 1e-12
        assert abs(c["summary"]["amplitude_ratio"]["mean"] - 1) < 1e-12
        assert c["last_data_t"] < 0.361  # same 10 early times for every T
    assert {(s["w0"], s["T"], s["n_phys"]) for s in seen} >= {(40.0, 1.0, 60), (20.0, 2.0, 60)}


def test_t4_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    monkeypatch.setattr(report, "SEEDS", range(2))
    monkeypatch.setattr(report, "CASES4", ((20.0, 1.0), (40.0, 1.0)))
    monkeypatch.setattr(report, "SIGMAS", (1.0, 10.0))
    out = report.t4(steps=30)
    assert [(c["w0"], c["T"]) for c in out["cases"]] == [(20.0, 1.0), (40.0, 1.0)]
    for c in out["cases"]:
        assert set(c["methods"]) == {"none", "fourier", "anneal", "causal"}
        for m in c["methods"].values():
            assert m["fails"] == (m["summary"]["rel_l2"]["mean"] > 0.3)
        assert [r["sigma"] for r in c["sigma_sweep"]] == [1.0, 10.0]
    assert out["declared"]["fourier"]["sigma"] == 10.0
    for name in ("t4_results.png", "t4_sigma.png", "t4_fits.png"):
        assert (tmp_path / "figs" / name).exists()


def test_inverse_row_success_rule():
    assert report._inverse_row(2.09, 20.99, 0.0)["ok"]  # just inside 5% on both
    assert not report._inverse_row(2.11, 20.0, 0.0)["ok"]
    assert not report._inverse_row(2.0, 18.9, 0.0)["ok"]


def test_t5_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    monkeypatch.setattr(report, "SEEDS", range(1))
    monkeypatch.setattr(report, "LAYOUTS", ((10, "post"),))
    monkeypatch.setattr(report, "NOISES", (0.0, 0.01))
    monkeypatch.setattr(report, "STARTS", ((3.0, 15.0), (1.0, 30.0)))
    out = report.t5(steps=30)
    assert len(out["cells"]) == 2
    for c in out["cells"]:
        assert set(c["methods"]) == {"pinn", "closed_form", "ode"}
        for m in c["methods"].values():
            assert m["summary"]["runs"] == 2
            assert m["summary"]["success_share"] == np.mean([r["ok"] for r in m["runs"]])
    # clean data, ODE fit from a near start finds the truth
    assert out["cells"][0]["methods"]["ode"]["runs"][0]["ok"]
    assert len(out["pinn_paths_seed0_10_post_noise0.01"]) == 2
    assert out["check_10_full_noise0_n_phys10"]["summary"]["runs"] == 2
    json.loads((tmp_path / "data" / "t5.json").read_text())
    for name in ("t5_success.png", "t5_paths.png"):
        assert (tmp_path / "figs" / name).exists()


def test_t6_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    monkeypatch.setattr(report, "SEEDS", range(1))
    monkeypatch.setattr(report, "FD_CELLS", (128, 255, 510))
    monkeypatch.chdir(tmp_path)
    out = report.t6(budget=3)
    assert [r["cells"] for r in out["fd"]] == [128, 255, 510]
    assert out["fd"][2]["rel_l2"] < out["fd"][1]["rel_l2"] < out["fd"][0]["rel_l2"]
    assert set(out["nets"]) == {"lbfgs", "adam"}
    lab = json.loads((tmp_path / "site/data/burgers.json").read_text())
    assert len(lab["t"]) == 100 and len(lab["exact"][0]) == 256 and len(lab["pinn"]) == 100
    # per-time errors from full precision, not from the rounded arrays
    from pinn import burgers
    x, t = burgers.grid()
    fd = burgers.fd_solve(255, t)["u"]
    ref = burgers.exact(x, t)
    assert lab["err"]["fd255"][0] < 1e-12  # same start, rounding only
    assert lab["err"]["fd255"][1] == pytest.approx(burgers.rel_l2(fd[:, 1], ref[:, 1]), rel=1e-3)
    assert lab["err"]["fd255"][1] > 1e-6
    for name in ("t6_snapshots.png", "t6_cost.png"):
        assert (tmp_path / "figs" / name).exists()


def test_lab_json_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        report._write_json(tmp_path / "x.json", {"a": [1.0, float("nan")]}, null_nan=False)


def test_t7_wrap_up(tmp_path, monkeypatch):
    src = Path("docs/data").resolve()
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    out = report.t7(src=src)
    spring_rows = [r for r in out["spring"] if r["w0"] == 20.0 and r["T"] == 1.0]
    by = {r["method"]: r for r in spring_rows}
    assert set(by) == {"pinn", "best_fix", "ode_known", "ode_fit"}
    t4 = json.loads((src / "t4.json").read_text())
    assert by["pinn"]["rel_l2"] == t4["cases"][0]["methods"]["none"]["summary"]["rel_l2"]["mean"]
    assert by["ode_known"]["rel_l2"] < 1e-6  # same information as the PINN, solved exactly
    assert len(out["spring"]) == 4 * len(report.CASES4)
    assert all(isinstance(c["worth_it"], str) and c["worth_it"] for c in out["verdicts"])
    assert (tmp_path / "figs" / "t7_summary.png").exists()


def test_t7_burgers_when_no_grid_matches(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    for n in (4, 5):
        (src / f"t{n}.json").write_text(Path(f"docs/data/t{n}.json").read_text())
    t6 = json.loads(Path("docs/data/t6.json").read_text())
    t6["coarsest_fd_matching_lbfgs"] = None
    (src / "t6.json").write_text(json.dumps(t6))
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    out = report.t7(src=src)
    assert out["burgers"]["fd_cells"] is None
    assert out["verdicts"][-1] == {"case": "Burgers", "worth_it": "yes"}
