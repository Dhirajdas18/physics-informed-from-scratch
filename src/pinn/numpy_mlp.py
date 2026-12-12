"""The same tanh network in NumPy: forward pass, x' and x'' w.r.t. the input, backpropagation
of the data and physics losses, and Adam.

Written out by hand so every gradient can be compared with PyTorch autograd.
"""

import numpy as np


def params_from_torch(net) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(W, b), ...] as float64 copies, W shaped (out, in) like torch."""
    linear = [m for m in net if hasattr(m, "weight")]
    return [
        (m.weight.detach().double().numpy().copy(), m.bias.detach().double().numpy().copy())
        for m in linear
    ]


def forward(params, t: np.ndarray):
    """x for inputs t (N, 1); cache holds each layer's input for backprop."""
    h = t
    inputs = []
    for i, (W, b) in enumerate(params):
        inputs.append(h)
        z = h @ W.T + b
        h = z if i == len(params) - 1 else np.tanh(z)
    return h, inputs


def grads(params, t: np.ndarray, x_true: np.ndarray):
    """Mean squared error on (t, x_true) and its gradient for every (W, b)."""
    x, inputs = forward(params, t)
    loss = float(np.mean((x - x_true) ** 2))
    g = 2.0 * (x - x_true) / x.size  # dL/dx
    out = []
    for i in range(len(params) - 1, -1, -1):
        W, _ = params[i]
        h_in = inputs[i]
        out.append((g.T @ h_in, g.sum(axis=0)))
        if i > 0:
            g = (g @ W) * (1.0 - h_in**2)  # h_in = tanh(z) of the layer below: tanh' = 1 - tanh^2
    return loss, out[::-1]


def derivs(params, t: np.ndarray):
    """x, dx/dt and d2x/dt2 for inputs t (N, 1), carried forward layer by layer.

    Linear layer: z = W h + b, so z' = W h' and z'' = W h''.
    tanh layer: a = tanh z, s = 1 - a^2, a' = s z', a'' = s z'' - 2 a s z'^2.
    """
    h, h1, h2 = t, np.ones_like(t), np.zeros_like(t)
    cache = []
    for i, (W, b) in enumerate(params):
        z, z1, z2 = h @ W.T + b, h1 @ W.T, h2 @ W.T
        last = i == len(params) - 1
        cache.append((h, h1, h2, None if last else (np.tanh(z), z1, z2)))
        if last:
            h, h1, h2 = z, z1, z2
        else:
            a = cache[-1][3][0]
            s = 1.0 - a**2
            h, h1, h2 = a, s * z1, s * z2 - 2.0 * a * s * z1**2
    return h, h1, h2, cache


def _backprop_derivs(params, cache, g, g1, g2):
    """Weight grads given dL/dx, dL/dx', dL/dx'' at the output (backprop through derivs)."""
    out = []
    for i in range(len(params) - 1, -1, -1):
        W, _ = params[i]
        h, h1, h2, act = cache[i]
        if act is not None:  # this layer's output went through tanh: undo it first
            a, z1, z2 = act
            s = 1.0 - a**2
            g, g1, g2 = (g * s - 2.0 * g1 * a * s * z1
                         + g2 * (-2.0 * a * s * z2 - 2.0 * s * (1.0 - 3.0 * a**2) * z1**2),
                         g1 * s - 4.0 * g2 * a * s * z1,
                         g2 * s)
        out.append((g.T @ h + g1.T @ h1 + g2.T @ h2, g.sum(axis=0)))
        g, g1, g2 = g @ W, g1 @ W, g2 @ W
    return out[::-1]


def physics_grads(params, t: np.ndarray, d: float, w0: float, weights=None):
    """Mean (weighted) squared spring residual r = x'' + 2d x' + w0^2 x at t, and its gradient.

    weights: optional per-point constants (causal training); treated as fixed numbers.
    """
    x, x1, x2, cache = derivs(params, t)
    r = x2 + 2.0 * d * x1 + w0**2 * x
    w = np.ones_like(r) if weights is None else np.asarray(weights).reshape(r.shape)
    gr = 2.0 * w * r / r.size  # dL/dr
    loss = float(np.mean(w * r**2))
    return loss, _backprop_derivs(params, cache, w0**2 * gr, 2.0 * d * gr, gr)


def anneal_weight(g_r, g_d) -> float:
    """Annealing weight (Wang, Teng, Perdikaris 2020, Eq. 40): max|grad L_r| / mean|grad L_d|."""
    r = np.concatenate([np.abs(g).ravel() for pair in g_r for g in pair])
    dd = np.concatenate([np.abs(g).ravel() for pair in g_d for g in pair])
    return float(r.max() / dd.mean())


def causal_weights(r2: np.ndarray, eps: float) -> np.ndarray:
    """Causal training (Wang, Sankaran, Perdikaris 2022, Eq. 3.5): exp(-eps * sum_{k<i} r_k^2)."""
    prefix = np.concatenate([[0.0], np.cumsum(r2)[:-1]])  # no cumsum - r2: cancels
    return np.exp(-eps * prefix)


def pinn_grads(params, t_data, x_data, t_phys, d: float, w0: float, lam: float):
    """The post's loss: data MSE + lam * mean residual^2, its two parts, and its gradient."""
    data, gd = grads(params, t_data, x_data)
    phys, gp = physics_grads(params, t_phys, d, w0)
    total = [(Wd + lam * Wp, bd + lam * bp) for (Wd, bd), (Wp, bp) in zip(gd, gp, strict=True)]
    return data + lam * phys, {"data": data, "physics": phys}, total


def adam_step(params, grads, state, lr: float = 1e-3, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step with torch's defaults and bias correction. state=None starts fresh."""
    if state is None:
        state = {"step": 0, "m": [(0 * W, 0 * b) for W, b in params],
                 "v": [(0 * W, 0 * b) for W, b in params]}
    k = state["step"] + 1
    new_params, new_m, new_v = [], [], []
    for p, g, m, v in zip(params, grads, state["m"], state["v"], strict=True):
        layer_p, layer_m, layer_v = [], [], []
        for pi, gi, mi, vi in zip(p, g, m, v, strict=True):
            mi = b1 * mi + (1 - b1) * gi
            vi = b2 * vi + (1 - b2) * gi * gi
            denom = np.sqrt(vi) / np.sqrt(1 - b2**k) + eps
            layer_p.append(pi - lr / (1 - b1**k) * mi / denom)
            layer_m.append(mi)
            layer_v.append(vi)
        new_params.append(tuple(layer_p))
        new_m.append(tuple(layer_m))
        new_v.append(tuple(layer_v))
    return new_params, {"step": k, "m": new_m, "v": new_v}


def _mix(ga, ka: float, gb, kb: float):
    return [(ka * a + kb * c, ka * b + kb * e) for (a, b), (c, e) in zip(ga, gb, strict=True)]


def fit(params, t, x, tp, s: dict, steps: int):
    """Adam on the physics-informed loss with s["fix"] in (None, "anneal", "causal"), mirroring
    pinn.train.train step for step (float64). Returns (params, info)."""
    fix = s.get("fix")
    state, lam_d, stage, stage_steps = None, 1.0, 0, 0
    per_stage = s["steps"] // len(s["eps"]) if fix == "causal" else 0
    step = 0
    while step < steps and not (fix == "causal" and stage == len(s["eps"])):
        data, gd = grads(params, t, x)
        if fix == "causal":
            xh, x1, x2, _ = derivs(params, tp)
            r2 = ((x2 + 2 * s["d"] * x1 + s["w0"] ** 2 * xh) ** 2)[:, 0]
            w = causal_weights(r2, s["eps"][stage])
            _, gp = physics_grads(params, tp, s["d"], s["w0"], weights=w)
            g = _mix(gd, 1.0, gp, s["lam"])
        else:
            _, gp = physics_grads(params, tp, s["d"], s["w0"])
            if fix == "anneal":
                if step % s["every"] == 0:
                    lam_d = (1 - s["alpha"]) * lam_d + s["alpha"] * anneal_weight(gp, gd)
                g = _mix(gd, lam_d, gp, 1.0)
            else:
                g = _mix(gd, 1.0, gp, s["lam"])
        params, state = adam_step(params, g, state, s["lr"])
        step += 1
        if fix == "causal":
            stage_steps += 1
            if w.min() > s["delta"] or stage_steps >= per_stage:
                stage, stage_steps = stage + 1, 0
    return params, {"steps": step, "lam_d": lam_d, "stage": stage}


def constant_grads(params, t: np.ndarray, d: float, w0: float) -> tuple[float, float]:
    """Gradient of mean r^2 w.r.t. a = log d and b = log w0 (topic 5: d, w0 learned).

    dr/dd = 2 x', dr/dw0 = 2 w0 x, and d/da = d * d/dd, d/db = w0 * d/dw0.
    """
    x, x1, x2, _ = derivs(params, t)
    r = x2 + 2.0 * d * x1 + w0**2 * x
    return float(np.mean(4.0 * d * r * x1)), float(np.mean(4.0 * w0**2 * r * x))


def inverse_fit(params, t_data, x_data, t_phys, d0: float, w00: float, lam: float, lr: float,
                steps: int):
    """Adam on data MSE + lam * mean r^2 over the net and (log d, log w0), as torch does."""
    a, b = np.log(d0), np.log(w00)
    state = None
    for _ in range(steps):
        d, w0 = float(np.exp(a)), float(np.exp(b))
        _, _, g = pinn_grads(params, t_data, x_data, t_phys, d, w0, lam)
        ga, gb = constant_grads(params, t_phys, d, w0)
        full, state = adam_step([*params, (np.array(a), np.array(b))],
                                [*g, (np.array(lam * ga), np.array(lam * gb))], state, lr)
        params, (a, b) = full[:-1], full[-1]
    return params, float(np.exp(a)), float(np.exp(b))
