"""Report code: every number the README and notes quote is printed here and saved as JSON."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from pinn import plots, spring, train

DATA = Path("docs/data")
FIGS = Path("docs")
SEEDS = range(5)


def errors(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Error on the masked points: mean |e|, max |e|, and ||e|| / ||true||."""
    e = pred[mask] - true[mask]
    return {"mean_abs": float(np.mean(np.abs(e))), "max_abs": float(np.max(np.abs(e))),
            "rel_l2": float(np.linalg.norm(e) / np.linalg.norm(true[mask]))}


def summary(rows: list[dict], keys) -> dict:
    return {k: {"mean": float(np.mean([r[k] for r in rows])),
                "min": float(np.min([r[k] for r in rows])),
                "max": float(np.max([r[k] for r in rows]))} for k in keys}


def loss_stats(curve, below: float = 1e-6, late_from: int = 5000) -> dict:
    """First logged step with loss < `below` (None if never), and loss range from `late_from` on."""
    steps = np.array([c[0] for c in curve])
    loss = np.array([c[1] for c in curve])
    hit = steps[loss < below]
    late = loss[steps >= late_from] if (steps >= late_from).any() else loss[-1:]
    return {"first_step_below_1e-6": float(hit[0]) if hit.size else float("nan"),
            "late_loss_min": float(late.min()), "late_loss_max": float(late.max())}


def _save(name: str, out: dict) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def exact_vs_ode(d: float = spring.D, w0: float = spring.W0) -> float:
    t = spring.grid()
    sol = solve_ivp(lambda _, y: [y[1], -2 * d * y[1] - w0**2 * y[0]], (0, 1), [1.0, 0.0],
                    t_eval=t, method="RK45", rtol=1e-11, atol=1e-12)
    return float(np.max(np.abs(sol.y[0] - spring.exact(t, d, w0))))


def t1(**overrides) -> dict:
    """Data-only net on 5 seeds: error where there is no data."""
    s = train.settings("data", **overrides)
    t = spring.grid()
    x = spring.exact(t, s["d"], s["w0"])
    t_data, idx = spring.data(t)
    mask = spring.no_data_mask(t, t_data)
    rows, preds, curves = [], [], []
    FIGS.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        run = train.get("data", seed, **overrides)
        pred = train.predict(run["net"], t)
        rows.append({"seed": seed, **errors(pred, x, mask),
                     "data_mse": float(np.mean((pred[idx] - x[idx]) ** 2)),
                     "seconds": run["seconds"], **loss_stats(run["loss_curve"])})
        preds.append(pred)
        curves.append(run["loss_curve"])
    out = {"settings": s,
           "data_points": len(t_data), "last_data_t": float(t_data.max()),
           "no_data_points": int(mask.sum()),
           "exact_vs_ode_max_diff": exact_vs_ode(s["d"], s["w0"]),
           "seeds": rows,
           "summary": summary(rows, ("mean_abs", "max_abs", "rel_l2", "data_mse", "seconds",
                                   "first_step_below_1e-6", "late_loss_min", "late_loss_max"))}
    plots.fit(t, x, t_data, x[idx], [("data-only net", preds[0], plots.DATA_ONLY, "--")],
              "Trained on 10 early points only (seed 0)", FIGS / "t1_fit.png")
    plots.loss_curves(curves, plots.DATA_ONLY, "Data-only net: the loss on its 10 points",
                      FIGS / "t1_loss.png")
    return _save("t1", out)
