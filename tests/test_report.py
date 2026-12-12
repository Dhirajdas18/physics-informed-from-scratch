import json

from pinn import report, train


def test_t1_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(report, "DATA", tmp_path / "data")
    monkeypatch.setattr(report, "FIGS", tmp_path / "figs")
    out = report.t1(steps=200)
    assert len(out["seeds"]) == 5
    for key in ("mean_abs", "max_abs", "rel_l2", "data_mse", "seconds"):
        assert set(out["summary"][key]) == {"mean", "min", "max"}
    assert out["exact_vs_ode_max_diff"] < 1e-8
    assert json.loads((tmp_path / "data" / "t1.json").read_text())["settings"]["steps"] == 200
    assert (tmp_path / "figs" / "t1_fit.png").exists() and (tmp_path / "figs" / "t1_loss.png").exists()
