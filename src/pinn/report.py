"""Report code: every number the README and notes quote is printed here and saved as JSON."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

from pinn import models, numpy_mlp, plots, spring, train

DATA = Path("docs/data")
FIGS = Path("docs")
SEEDS = range(5)
# Topic 3 grids, fixed before any run (curves only: the defaults never change because of them).
LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
NPHYS = (5, 10, 15, 20, 30, 60, 120)
W0S = (20.0, 40.0, 60.0, 80.0)
TS = (1.0, 2.0, 4.0)
FAIL_REL_L2 = 0.3
# Topic 4: the topic-3 failures plus the post's case; Fourier scale sweep (curve only).
CASES4 = ((20.0, 1.0), (40.0, 1.0), (60.0, 1.0), (80.0, 1.0), (20.0, 4.0))
SIGMAS = (1.0, 3.0, 10.0, 30.0)
METHODS = ("none", "fourier", "anneal", "causal")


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


def _strict(v):
    """NaN to null, so the files stay valid JSON for the site and strict parsers."""
    if isinstance(v, dict):
        return {k: _strict(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_strict(x) for x in v]
    return None if isinstance(v, float) and math.isnan(v) else v


def _write_json(path: Path, obj, null_nan: bool = True, **kw) -> None:
    """Strict JSON: NaN becomes null (null_nan) or raises, never a bare NaN."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_strict(obj) if null_nan else obj, allow_nan=False, **kw) + "\n")


def _save(name: str, out: dict) -> dict:
    _write_json(DATA / f"{name}.json", out, indent=2)
    return out


def loss_terms(last: tuple, fix: str | None) -> tuple[float, float]:
    """(data, weighted physics) at the last log, with the data weight 1 for every method.

    Annealing logs (data, mean r^2, lam_d) for the loss mean r^2 + lam_d * data; divided by lam_d
    that is data + mean r^2 / lam_d. The others log (data, lam * physics).
    """
    if fix == "anneal":
        return last[2], last[3] / last[4]
    return last[2], last[3]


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
        last = run["loss_curve"][-1]
        rows.append({"seed": seed, **errors(pred, x, mask),
                     "steps_done": run.get("steps_done", s["steps"]),
                     "last_logged_extra": last[4] if len(last) > 4 else float("nan"),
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


def residual(net, t: np.ndarray, d: float, w0: float) -> np.ndarray:
    """Spring residual of any trained net at times t, by autograd on a float64 copy."""
    import copy

    n = copy.deepcopy(net).double()
    tt = torch.tensor(t[:, None], dtype=torch.float64, requires_grad=True)
    return train.residual(n, tt, d, w0).detach().numpy()[:, 0]


def residual_np(params, t: np.ndarray, d: float, w0: float) -> np.ndarray:
    """Spring residual x'' + 2d x' + w0^2 x of a net (NumPy float64 params) at times t."""
    x, x1, x2, _ = numpy_mlp.derivs(params, t[:, None])
    return (x2 + 2 * d * x1 + w0**2 * x)[:, 0]


def numpy_check(d: float = spring.D, w0: float = spring.W0, lam: float = 1e-4) -> dict:
    """Seed-0 init in float64: hand x, x', x'', loss and weight grads vs PyTorch autograd."""
    torch.manual_seed(0)
    net = models.mlp().double()
    params = numpy_mlp.params_from_torch(net)
    t_data, _ = spring.data(spring.grid())
    t, x = t_data[:, None], spring.exact(t_data, d, w0)[:, None]
    tp = np.linspace(0, 1, 30)[:, None]
    ours = numpy_mlp.derivs(params, tp)[:3]
    tt = torch.from_numpy(tp).requires_grad_(True)
    xp = net(tt)
    x1 = torch.autograd.grad(xp, tt, torch.ones_like(xp), create_graph=True)[0]
    x2 = torch.autograd.grad(x1, tt, torch.ones_like(x1), create_graph=True)[0]
    loss, _, grads = numpy_mlp.pinn_grads(params, t, x, tp, d, w0, lam)
    ref, _, _ = train.pinn_loss(net, torch.from_numpy(t), torch.from_numpy(x),
                                torch.from_numpy(tp), d, w0, lam)
    ref.backward()
    rel = [float(np.max(np.abs(g - p.grad.numpy())) / np.max(np.abs(p.grad.numpy())))
           for g, p in zip([g for pair in grads for g in pair], net.parameters(), strict=True)]
    diff = lambda a, b: float(np.max(np.abs(a - b.detach().numpy())))  # noqa: E731
    return {"x_max_abs": diff(ours[0], xp), "x1_max_abs": diff(ours[1], x1),
            "x2_max_abs": diff(ours[2], x2), "loss_rel": abs(loss - ref.item()) / ref.item(),
            "grad_max_rel": max(rel)}


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(v**2)))


def t2(**overrides) -> dict:
    """Physics-informed net vs the data-only net on 5 seeds, plus the NumPy rebuild check."""
    s = train.settings("pinn", **overrides)
    shared = {k: v for k, v in overrides.items() if k in train.DEFAULTS}
    t = spring.grid()
    x = spring.exact(t, s["d"], s["w0"])
    t_data, idx = spring.data(t)
    mask = spring.no_data_mask(t, t_data)
    tp = np.linspace(0, s["T"], s["n_phys"])
    FIGS.mkdir(parents=True, exist_ok=True)

    def score(run):
        pred = train.predict(run["net"], t)
        params = numpy_mlp.params_from_torch(run["net"])
        return pred, {**errors(pred, x, mask),
                      "data_mse": float(np.mean((pred[idx] - x[idx]) ** 2)),
                      "residual_rms_points": _rms(residual_np(params, tp, s["d"], s["w0"])),
                      "residual_rms_grid": _rms(residual_np(params, t, s["d"], s["w0"])),
                      "seconds": run["seconds"]}

    rows, data_rows, preds = [], [], {}
    for seed in SEEDS:
        run = train.get("pinn", seed, **overrides)
        pred, row = score(run)
        _, _, data, phys = run["loss_curve"][-1]
        late = {}  # each term's range from step 5000 on: Adam keeps spiking
        for name, i in (("data_term", 2), ("physics_term", 3)):
            st = loss_stats([(c[0], c[i]) for c in run["loss_curve"]])
            late[f"{name}_late_min"], late[f"{name}_late_max"] = (st["late_loss_min"],
                                                                st["late_loss_max"])
        rows.append({"seed": seed, **row, "data_term": data, "physics_term": phys, **late})
        dpred, drow = score(train.get("data", seed, **shared))
        data_rows.append({"seed": seed, **drow})
        if seed == 0:
            preds = {"pinn": pred, "data": dpred, "curve": run["loss_curve"],
                     "params": {"pinn": numpy_mlp.params_from_torch(run["net"]),
                                "data": numpy_mlp.params_from_torch(
                                    train.get("data", 0, **shared)["net"])}}
    keys = ("mean_abs", "max_abs", "rel_l2", "data_mse", "residual_rms_points",
            "residual_rms_grid", "seconds")
    summ = summary(rows, (*keys, "data_term", "physics_term", "data_term_late_min",
                          "data_term_late_max", "physics_term_late_min", "physics_term_late_max"))
    summ_d = summary(data_rows, keys)
    per = [{"r": d["mean_abs"] / p["mean_abs"]} for d, p in zip(data_rows, rows, strict=True)]
    out = {"settings": s, "physics_points": len(tp),
           "seeds": rows, "data_only": data_rows, "summary": summ, "summary_data_only": summ_d,
           "ratio": {"of_means": summ_d["mean_abs"]["mean"] / summ["mean_abs"]["mean"],
                     "per_seed": summary(per, ("r",))["r"], "seed0": per[0]["r"]},
           "pinn_better_seeds": sum(p["mean_abs"] < d["mean_abs"]
                                    for p, d in zip(rows, data_rows, strict=True)),
           "numpy_check": numpy_check(s["d"], s["w0"], s["lam"])}
    plots.fit(t, x, t_data, x[idx],
              [("data-only net", preds["data"], plots.DATA_ONLY, "--"),
               ("physics-informed net", preds["pinn"], plots.PINN, "-")],
              "Same 10 points, plus the spring's equation (seed 0)", FIGS / "t2_fit.png")
    plots.loss_terms(preds["curve"], "Physics-informed net: the two parts of its loss (seed 0)",
                     FIGS / "t2_loss.png")
    plots.residual(t, {name: np.abs(residual_np(p, t, s["d"], s["w0"]))
                       for name, p in preds["params"].items()},
                   tp, "How far each net is from obeying the equation (seed 0)",
                   FIGS / "t2_residual.png")
    return _save("t2", out)


def n_phys_for(T: float, w0: float) -> int:
    """Physics points at the default density per oscillation: 30 for T = 1, w0 = 20."""
    return round(30 * T * w0 / 20)


def pinn_case(**overrides) -> dict:
    """5-seed scores of one physics-informed setting on its own spring and time span."""
    s = train.settings("pinn", **overrides)
    t = spring.grid(s["T"])
    x = spring.exact(t, s["d"], s["w0"])
    t_data, _ = spring.data(spring.grid())  # the same 10 early times for every T
    mask = spring.no_data_mask(t, t_data)
    rows, pred0 = [], None
    for seed in SEEDS:
        run = train.get("pinn", seed, **overrides)
        pred = train.predict(run["net"], t)
        r = residual(run["net"], t, s["d"], s["w0"])
        data, phys = loss_terms(run["loss_curve"][-1], s.get("fix"))
        last = run["loss_curve"][-1]
        rows.append({"seed": seed, **errors(pred, x, mask),
                     "steps_done": run.get("steps_done", s["steps"]),
                     "last_logged_extra": last[4] if len(last) > 4 else float("nan"),
                     "amplitude_ratio": float(np.linalg.norm(pred[mask])
                                              / np.linalg.norm(x[mask])),
                     "residual_rel": _rms(r) / s["w0"] ** 2,
                     "data_term": data, "physics_term": phys, "seconds": run["seconds"]})
        if pred0 is None:
            pred0 = pred
    keys = ("mean_abs", "rel_l2", "amplitude_ratio", "residual_rel", "data_term",
            "physics_term", "seconds")
    return {"settings": s, "last_data_t": float(t_data.max()), "seeds": rows,
            "summary": summary(rows, keys), "_plot": (t, x, t_data, pred0)}


def t3(**overrides) -> dict:
    """Where the plain physics-informed net breaks: lam and point-count curves, w0 and T cases."""
    FIGS.mkdir(parents=True, exist_ok=True)
    sweeps = {"lam": [], "n_phys": []}
    for name, values in (("lam", LAMS), ("n_phys", NPHYS)):
        for v in values:
            c = pinn_case(**overrides, **{name: v})
            sweeps[name].append({"value": v, "summary": c["summary"]})
    cases, plots_in = [], []
    for w0, T in [(w, 1.0) for w in W0S] + [(20.0, T) for T in TS if T != 1.0]:
        n = n_phys_for(T, w0)
        c = pinn_case(**overrides, w0=w0, T=T, n_phys=n)
        fails = c["summary"]["rel_l2"]["mean"] > FAIL_REL_L2
        cases.append({"w0": w0, "T": T, "n_phys": n, "last_data_t": c["last_data_t"],
                      "fails": fails, "summary": c["summary"], "seeds": c["seeds"]})
        plots_in.append((f"ω0 = {w0:g}, T = {T:g}", fails, *c["_plot"]))
    out = {"settings": train.settings("pinn", **overrides), "failure_rule":
           f"relative L2 on the no-data stretch > {FAIL_REL_L2}, mean of {len(SEEDS)} seeds",
           "sweeps": sweeps, "cases": cases}
    plots.sweeps(sweeps, FAIL_REL_L2, FIGS / "t3_sweeps.png")
    plots.cases(plots_in, FIGS / "t3_cases.png")
    return _save("t3", out)


def t4(**overrides) -> dict:
    """Each published fix alone, same budget, on the topic-3 failures and the post's case."""
    FIGS.mkdir(parents=True, exist_ok=True)
    cases, fits = [], []
    for w0, T in CASES4:
        base = {**overrides, "w0": w0, "T": T, "n_phys": n_phys_for(T, w0)}
        methods = {}
        for m in METHODS:
            c = pinn_case(**base, **({} if m == "none" else {"fix": m}))
            methods[m] = {"fails": c["summary"]["rel_l2"]["mean"] > FAIL_REL_L2,
                          "summary": c["summary"], "seeds": c["seeds"]}
            if (w0, T) == CASES4[-2]:
                fits.append((plots.METHOD_STYLE[m][0], methods[m]["fails"], *c["_plot"]))
        sweep = [{"sigma": sg, "summary": pinn_case(**base, fix="fourier", sigma=sg)["summary"]}
                 for sg in SIGMAS]
        # Post-hoc check of the cause (training-side signals: lam_d ~1e8, min weight 0), not scored.
        scaled = {}
        for m in ("anneal", "causal"):
            c = pinn_case(**base, fix=m, scaled=True)
            scaled[m] = {"fails": c["summary"]["rel_l2"]["mean"] > FAIL_REL_L2,
                         "summary": c["summary"]}
        cases.append({"w0": w0, "T": T, "n_phys": base["n_phys"], "methods": methods,
                      "sigma_sweep": sweep, "post_hoc_scaled": scaled})
    out = {"settings": train.settings("pinn", **overrides), "declared": train.FIXES,
           "failure_rule": f"relative L2 on the no-data stretch > {FAIL_REL_L2}, "
                           f"mean of {len(SEEDS)} seeds",
           "cases": cases}
    plots.fixes(cases, METHODS, FAIL_REL_L2, FIGS / "t4_results.png")
    plots.sigma_sweep(cases, train.FIXES["fourier"]["sigma"], FAIL_REL_L2, FIGS / "t4_sigma.png")
    w0, T = CASES4[-2]
    plots.cases(fits, FIGS / "t4_fits.png",
                f"Each method on ω0 = {w0:g}, T = {T:g}: guess (blue) vs truth (grey), seed 0")
    return _save("t4", out)


LAYOUTS = ((10, "post"), (30, "post"), (10, "full"), (30, "full"))
NOISES = (0.0, 0.01, 0.05)
STARTS = ((1.0, 10.0), (1.0, 30.0), (4.0, 10.0), (4.0, 30.0), (3.0, 15.0))
INVERSE_METHODS = ("pinn", "closed_form", "ode")
WITHIN = 0.05  # success: both constants within 5% of the truth


def _inverse_row(d_hat: float, w_hat: float, seconds: float) -> dict:
    err_d, err_w = abs(d_hat - spring.D), abs(w_hat - spring.W0)
    return {"d": d_hat, "w0": w_hat, "err_d": err_d, "err_w0": err_w, "seconds": seconds,
            "ok": bool(err_d <= WITHIN * spring.D and err_w <= WITHIN * spring.W0)}


def _inverse_summary(rows: list[dict]) -> dict:
    out = {"success_share": float(np.mean([r["ok"] for r in rows])), "runs": len(rows)}
    for k in ("err_d", "err_w0", "seconds"):
        v = [r[k] for r in rows]
        out[k] = {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    return out


def t5(**overrides) -> dict:
    """d and w0 unknown: PINN vs closed-form fit vs ODE fit, same data, same 5 starts, 5 seeds."""
    from pinn import fits

    FIGS.mkdir(parents=True, exist_ok=True)
    cells, paths = [], None
    for n, span in LAYOUTS:
        for noise in NOISES:
            rows = {m: [] for m in INVERSE_METHODS}
            for seed in SEEDS:
                t, y = spring.inverse_data(n, span, noise, seed)
                for d0, w00 in STARTS:
                    run = train.get("inverse", seed, n_data=n, span=span, noise=noise,
                                    d0=d0, w00=w00, **overrides)
                    rows["pinn"].append({"seed": seed, "start": [d0, w00],
                                         **_inverse_row(*run["consts"], run["seconds"])})
                    for m in ("closed_form", "ode"):
                        f = getattr(fits, m)(t, y, d0, w00)
                        rows[m].append({"seed": seed, "start": [d0, w00],
                                        **_inverse_row(f["d"], f["w0"], f["seconds"])})
                    if (n, span, noise, seed) == (10, "post", 0.01, 0):
                        paths = paths or []
                        paths.append({"start": [d0, w00],
                                      "steps": [c[0] for c in run["loss_curve"]],
                                      "d": [c[-2] for c in run["loss_curve"]],
                                      "w0": [c[-1] for c in run["loss_curve"]]})
            cells.append({"n_data": n, "span": span, "noise": noise,
                          "methods": {m: {"summary": _inverse_summary(r), "runs": r}
                                      for m, r in rows.items()}})
    # Mechanism check (reported only): same sparse layout, physics points as sparse as the data.
    check = []
    for seed in SEEDS:
        for d0, w00 in STARTS:
            run = train.get("inverse", seed, n_data=10, span="full", noise=0.0, d0=d0, w00=w00,
                            **{"n_phys": 10, **overrides})
            check.append({"seed": seed, "start": [d0, w00],
                          **_inverse_row(*run["consts"], run["seconds"])})
    out = {"settings": train.settings("inverse", **overrides), "starts": STARTS,
           "check_10_full_noise0_n_phys10": {"summary": _inverse_summary(check), "runs": check},
           "success_rule": "both |d - 2| and |w0 - 20| within 5% of the truth",
           "cells": cells, "pinn_paths_seed0_10_post_noise0.01": paths}
    plots.inverse_success(cells, NOISES, LAYOUTS, INVERSE_METHODS, FIGS / "t5_success.png")
    plots.inverse_paths(paths, spring.D, spring.W0, FIGS / "t5_paths.png")
    return _save("t5", out)


FD_CELLS = (64, 128, 255, 510, 1020, 2040, 4080, 8160, 16320)
SNAP_T = (0.25, 0.50, 0.75)  # the paper's Fig. 1 snapshots


def t6(budget: int | None = None) -> dict:
    """Burgers vs exact: Raissi's PINN (L-BFGS), spring-default net (Adam), finite differences."""
    from pinn import burgers

    FIGS.mkdir(parents=True, exist_ok=True)
    x, t = burgers.grid()
    ref = burgers.exact(x, t)
    fd = []
    for n in FD_CELLS:
        runs = [burgers.fd_solve(n, t) for _ in range(3)]
        fd.append({"cells": n, "rel_l2": burgers.rel_l2(runs[0]["u"], ref),
                   "seconds": float(np.median([r["seconds"] for r in runs]))})
    nets, seed0 = {}, {}
    for method in ("lbfgs", "adam"):
        rows = []
        for seed in SEEDS:
            run = burgers.get(method, seed, budget)
            u = burgers.predict(run["net"], x, t)
            rows.append({"seed": seed, "rel_l2": burgers.rel_l2(u, ref),
                         "seconds": run["seconds"], "iterations": run["iterations"],
                         "stop": run["stop"]})
            if seed == 0:
                seed0[method] = u
        nets[method] = {"summary": summary(rows, ("rel_l2", "seconds", "iterations")), "runs": rows}
    target = nets["lbfgs"]["summary"]["rel_l2"]["mean"]
    match = next((r for r in fd if r["rel_l2"] <= target), None)
    fd255 = burgers.fd_solve(255, t)["u"]
    out = {"setup": {"nu": burgers.NU, "n_u": burgers.N_U, "n_f": burgers.N_F,
                     "layers": burgers.LAYERS, "lbfgs": burgers.LBFGS, "adam": burgers.ADAM,
                     "eval_grid": "x 256 on [-1, 1], t 100 on [0, 0.99]"},
           "paper_rel_l2": 6.7e-4, "fd": fd, "nets": nets, "coarsest_fd_matching_lbfgs": match}
    def rows(u):  # (t, x) rows for the lab, 3 decimals (drawing only)
        return np.round(u.T, 3).tolist()

    def errs(u):  # per-time error from full precision (rounding would swamp the small ones)
        return [float(f"{burgers.rel_l2(u[:, j], ref[:, j]):.3g}") for j in range(len(t))]

    # a NaN must fail here, not break the page after deploy
    _write_json(Path("site/data/burgers.json"),
                {"x": np.round(x, 5).tolist(), "t": np.round(t, 2).tolist(), "exact": rows(ref),
                 "pinn": rows(seed0["lbfgs"]), "fd255": rows(fd255),
                 "err": {"pinn": errs(seed0["lbfgs"]), "fd255": errs(fd255)}},
                null_nan=False, separators=(",", ":"))
    plots.burgers_snapshots(x, t, ref, {"PINN (Raissi's setup), seed 0": seed0["lbfgs"],
                                        "finite differences, 255 cells": fd255},
                            SNAP_T, FIGS / "t6_snapshots.png")
    plots.burgers_cost(fd, nets, FIGS / "t6_cost.png")
    return _save("t6", out)
