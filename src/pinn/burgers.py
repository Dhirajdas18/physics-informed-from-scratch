"""Viscous Burgers u_t + u u_x = nu u_xx on [-1, 1] x [0, 1] (Raissi et al. 2017, sec. 2.1):
exact solution, a finite-difference solver, and the physics-informed net in the paper's setup."""

import time

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.sparse import diags
from scipy.stats import qmc

from pinn import train

NU = 0.01 / np.pi
LB, UB = np.array([-1.0, 0.0]), np.array([1.0, 0.99])  # eval grid bounds, as the authors' code
N_U, N_F = 100, 10_000
LAYERS = [2] + [20] * 8 + [1]
# Authors' scipy L-BFGS-B options; budget = maxiter = maxfun.
LBFGS = {"maxiter": 50_000, "maxcor": 50, "maxls": 50, "ftol": float(np.finfo(float).eps)}
ADAM = {"width": 32, "depth": 3, "lr": 1e-3, "steps": 20_000}  # the spring's defaults


def grid() -> tuple[np.ndarray, np.ndarray]:
    """The authors' eval grid (burgers_shock.mat): 256 x, 100 t."""
    return np.linspace(-1.0, 1.0, 256), np.linspace(0.0, 0.99, 100)


def _hopf_cole(x: np.ndarray, t: float, n: int = 20_001) -> np.ndarray:
    """u(x, t) by the Hopf-Cole formula: a weighted average of -sin(pi y) over y = x - eta."""
    if t == 0:
        return -np.sin(np.pi * x)
    s = np.sqrt(4 * NU * t)
    eta = np.linspace(-10 * s, 10 * s, n)[None, :]
    y = x[:, None] - eta
    logw = -np.cos(np.pi * y) / (2 * np.pi * NU) - eta**2 / (4 * NU * t)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))  # shift so the largest weight is 1
    u = -(np.sin(np.pi * y) * w).sum(1) / w.sum(1)
    u[np.abs(np.abs(x) - 1) < 1e-15] = 0.0  # the boundary condition, exactly
    return u


def exact(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Exact u on the grid, shape (len(x), len(t))."""
    return np.stack([_hopf_cole(x, float(tj)) for tj in t], axis=1)


def exact_at(X: np.ndarray) -> np.ndarray:
    """Exact u at scattered (x, t) rows."""
    out = np.empty(len(X))
    for tj in np.unique(X[:, 1]):
        m = X[:, 1] == tj
        out[m] = _hopf_cole(X[m, 0], float(tj))
    return out


def rel_l2(u: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(u - ref) / np.linalg.norm(ref))


def fd_solve(n: int, t: np.ndarray, rtol: float = 1e-8) -> dict:
    """Method of lines on n cells (central differences, BDF); u interpolated to the eval x."""
    xs = np.linspace(-1.0, 1.0, n + 1)
    h = xs[1] - xs[0]

    def rhs(_, u):
        up = np.concatenate([[0.0], u, [0.0]])
        f = 0.5 * up**2
        return -(f[2:] - f[:-2]) / (2 * h) + NU * (up[2:] - 2 * up[1:-1] + up[:-2]) / h**2

    m = n - 1
    sparsity = diags([np.ones(m - 1), np.ones(m), np.ones(m - 1)], [-1, 0, 1])
    start = time.perf_counter()
    sol = solve_ivp(rhs, (0.0, float(t[-1])), -np.sin(np.pi * xs[1:-1]), method="BDF", t_eval=t,
                    rtol=rtol, atol=rtol * 1e-2, jac_sparsity=sparsity)
    seconds = time.perf_counter() - start
    if not sol.success:
        raise RuntimeError(f"finite-difference solve on {n} cells failed: {sol.message}")
    full = np.zeros((n + 1, len(t)))
    full[1:-1] = sol.y
    x_eval = grid()[0]
    u = np.stack([np.interp(x_eval, xs, full[:, j]) for j in range(len(t))], axis=1)
    return {"u": u, "seconds": seconds}


def points(seed: int) -> dict:
    """The authors' training points: 100 of the 456 initial/boundary grid points, and 10,000 LHS
    collocation points plus those 456."""
    x, t = grid()
    cand = np.vstack([np.column_stack([x, np.zeros_like(x)]),
                      np.column_stack([np.full_like(t, -1.0), t]),
                      np.column_stack([np.full_like(t, 1.0), t])])
    lhs = LB + (UB - LB) * qmc.LatinHypercube(d=2, seed=seed).random(N_F)
    idx = np.random.default_rng(seed).choice(len(cand), N_U, replace=False)
    xu = cand[idx]
    return {"xu": xu, "u": exact_at(xu)[:, None], "xf": np.vstack([lhs, cand])}


def scale(X: torch.Tensor) -> torch.Tensor:
    """Inputs to [-1, 1] with the eval grid's bounds, as the authors' code."""
    lb, ub = torch.as_tensor(LB, dtype=X.dtype), torch.as_tensor(UB, dtype=X.dtype)
    return 2 * (X - lb) / (ub - lb) - 1


def raissi_net() -> torch.nn.Sequential:
    """[2, 20 x 8, 1] tanh, Xavier truncated-normal weights (std sqrt(2/(in+out)), cut at 2 std)."""
    mods = []
    for i, (a, b) in enumerate(zip(LAYERS[:-1], LAYERS[1:], strict=True)):
        lin = torch.nn.Linear(a, b)
        std = float(np.sqrt(2 / (a + b)))
        torch.nn.init.trunc_normal_(lin.weight, std=std, a=-2 * std, b=2 * std)
        torch.nn.init.zeros_(lin.bias)
        mods += [lin] + ([torch.nn.Tanh()] if i < len(LAYERS) - 2 else [])
    return torch.nn.Sequential(*mods)


def adam_net() -> torch.nn.Sequential:
    """The spring's network shape (2 inputs here), PyTorch default init."""
    w, mods = ADAM["width"], []
    sizes = [2] + [w] * ADAM["depth"] + [1]
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        mods += [torch.nn.Linear(a, b)] + ([torch.nn.Tanh()] if i < len(sizes) - 2 else [])
    return torch.nn.Sequential(*mods)


def residual(net, X: torch.Tensor) -> torch.Tensor:
    """u_t + u u_x - nu u_xx at rows (x, t) of X; X must require grad."""
    u = net(scale(X))
    g = torch.autograd.grad(u, X, torch.ones_like(u), create_graph=True)[0]
    ux, ut = g[:, :1], g[:, 1:]
    uxx = torch.autograd.grad(ux, X, torch.ones_like(ux), create_graph=True)[0][:, :1]
    return ut + u * ux - NU * uxx


def _loss(net, xu, u, xf):
    return ((net(scale(xu)) - u) ** 2).mean() + (residual(net, xf) ** 2).mean()


def _train(method: str, seed: int, budget: int) -> dict:
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    p = points(seed)
    xu, u = torch.tensor(p["xu"], dtype=torch.float32), torch.tensor(p["u"], dtype=torch.float32)
    xf = torch.tensor(p["xf"], dtype=torch.float32, requires_grad=True)
    net = raissi_net() if method == "lbfgs" else adam_net()
    params = list(net.parameters())
    curve, start = [], time.perf_counter()
    if method == "adam":
        opt = torch.optim.Adam(params, lr=ADAM["lr"])
        for step in range(budget):
            loss = _loss(net, xu, u, xf)
            if step % 100 == 0:
                curve.append((step, loss.item()))
            opt.zero_grad()
            loss.backward()
            opt.step()
        iterations, stop = budget, "step budget"
    else:
        def fun(theta):
            torch.nn.utils.vector_to_parameters(torch.tensor(theta, dtype=torch.float32), params)
            loss = _loss(net, xu, u, xf)
            grads = torch.autograd.grad(loss, params)
            return loss.item(), torch.cat([g.reshape(-1) for g in grads]).double().numpy()

        its = [0]

        def callback(theta):
            its[0] += 1
            if its[0] % 100 == 0:
                curve.append((its[0], fun(theta)[0]))

        theta0 = torch.nn.utils.parameters_to_vector(params).detach().double().numpy()
        r = minimize(fun, theta0, jac=True, method="L-BFGS-B", callback=callback,
                     options={**LBFGS, "maxiter": budget, "maxfun": budget})
        torch.nn.utils.vector_to_parameters(torch.tensor(r.x, dtype=torch.float32), params)
        iterations, stop = its[0], str(r.message)
        curve.append((iterations, float(r.fun)))
    return {"net": net.eval(), "seconds": time.perf_counter() - start, "iterations": iterations,
            "loss_curve": curve, "stop": stop}


def get(method: str, seed: int, budget: int | None = None) -> dict:
    """Trained net for (method, seed, budget): from runs/ if cached, else trained and saved."""
    if method not in ("lbfgs", "adam"):
        raise ValueError(f"unknown method {method!r}")
    budget = budget or (LBFGS["maxiter"] if method == "lbfgs" else ADAM["steps"])
    s = {"pde": "burgers", "method": method, "budget": budget, "nu": NU, "n_u": N_U, "n_f": N_F,
         **(LBFGS if method == "lbfgs" else ADAM), "layers": LAYERS if method == "lbfgs" else None}
    path = train.RUNS / f"burgers-{method}-s{seed}-{train.run_key(s)}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        net = raissi_net() if method == "lbfgs" else adam_net()
        net.load_state_dict(saved["state"])
        return {"net": net.eval(), **{k: saved[k] for k in ("seconds", "iterations", "stop")},
                "loss_curve": [tuple(c) for c in saved["loss_curve"]]}
    out = _train(method, seed, budget)
    train.RUNS.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": out["net"].state_dict(), "seconds": out["seconds"],
                "iterations": out["iterations"], "loss_curve": out["loss_curve"],
                "stop": out["stop"]}, tmp)
    tmp.replace(path)
    return out


def predict(net, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Net's u on the grid, shape (len(x), len(t))."""
    X, T = np.meshgrid(x, t, indexing="ij")
    pts = torch.tensor(np.column_stack([X.ravel(), T.ravel()]), dtype=torch.float32)
    with torch.no_grad():
        return net(scale(pts)).numpy()[:, 0].astype(np.float64).reshape(len(x), len(t))
