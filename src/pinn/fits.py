"""Classical baselines for the inverse problem: fit d and w0 with least squares (topic 5)."""

import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


def closed_form_start(y: np.ndarray, d0: float, w00: float) -> list[float]:
    """(A, d, w_d, phi) start: A = max|y|, phi = 0, w_d from the start's (d, w0)."""
    return [float(np.max(np.abs(y))), d0, float(np.sqrt(w00**2 - d0**2)), 0.0]


def closed_form(t: np.ndarray, y: np.ndarray, d0: float, w00: float) -> dict:
    """x = A e^(-dt) cos(w_d t + phi), 4 unknowns; returns d and w0 = sqrt(w_d^2 + d^2)."""
    start = time.perf_counter()

    def resid(p):
        a, d, wd, phi = p
        return a * np.exp(-d * t) * np.cos(wd * t + phi) - y

    r = least_squares(resid, closed_form_start(y, d0, w00),
                      bounds=([-np.inf, 0, 0, -np.inf], [np.inf] * 4))
    _, d, wd, _ = r.x
    return {"d": float(d), "w0": float(np.hypot(wd, d)), "cost": float(r.cost),
            "seconds": time.perf_counter() - start}


def ode(t: np.ndarray, y: np.ndarray, d0: float, w00: float) -> dict:
    """Integrate x'' + 2d x' + w0^2 x = 0 from (x0, v0) and fit all 4 by least squares."""
    start = time.perf_counter()
    order = np.argsort(t)
    ts, ys = t[order], y[order]

    def resid(p):
        x0, v0, d, w0 = p
        sol = solve_ivp(lambda _, z: [z[1], -2 * d * z[1] - w0**2 * z[0]], (0.0, ts[-1]),
                        [x0, v0], method="DOP853", t_eval=ts, rtol=1e-10, atol=1e-12)
        return sol.y[0] - ys

    r = least_squares(resid, [ys[0], 0.0, d0, w00],
                      bounds=([-np.inf, -np.inf, 0, 0], [np.inf] * 4))
    x0, v0, d, w0 = r.x
    return {"d": float(d), "w0": float(w0), "x0": float(x0), "v0": float(v0),
            "cost": float(r.cost), "seconds": time.perf_counter() - start}


def ode_curve(fit: dict, t: np.ndarray) -> np.ndarray:
    """The fitted spring's motion on t (t starts at 0)."""
    d, w0 = fit["d"], fit["w0"]
    sol = solve_ivp(lambda _, z: [z[1], -2 * d * z[1] - w0**2 * z[0]], (0.0, t[-1]),
                    [fit["x0"], fit["v0"]], method="DOP853", t_eval=t, rtol=1e-10, atol=1e-12)
    return sol.y[0]
