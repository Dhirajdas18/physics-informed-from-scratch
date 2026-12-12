"""The same tanh network in NumPy: forward pass, backpropagation of the data loss, and Adam.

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
