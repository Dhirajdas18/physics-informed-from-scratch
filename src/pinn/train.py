"""Full-batch Adam training on CPU, and a weight cache in runs/ keyed by settings and seed."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from pinn import models, spring

DEFAULTS = {"width": 32, "depth": 3, "lr": 1e-3, "steps": 20_000, "d": spring.D, "w0": spring.W0,
            "loss": "data mse"}
RUNS = Path(os.environ.get("PINN_RUNS", "runs"))
# Only the physics-informed net has these, so the data-only cache key stays as it was.
PINN_EXTRA = {"lam": 1e-4, "n_phys": 30, "T": 1.0, "loss": "data mse + lam * mean residual^2"}
KINDS = ("data", "pinn")
LOG_EVERY = 100


def settings(kind: str, **overrides) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    base = {**DEFAULTS, **(PINN_EXTRA if kind == "pinn" else {})}
    unknown = set(overrides) - set(base)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    return {"kind": kind, **base, **overrides}


def run_key(s: dict) -> str:
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:8]


def _data(s: dict) -> tuple[torch.Tensor, torch.Tensor]:
    t_data, _ = spring.data(spring.grid())
    x = spring.exact(t_data, s["d"], s["w0"])
    return (torch.tensor(t_data[:, None], dtype=torch.float32),
            torch.tensor(x[:, None], dtype=torch.float32))


def physics_points(s: dict) -> torch.Tensor:
    """n_phys evenly spaced times on [0, T], shape (n, 1)."""
    return torch.linspace(0, s["T"], s["n_phys"], dtype=torch.float32)[:, None]


def pinn_loss(net, t, x, t_phys, d: float, w0: float, lam: float):
    """(data MSE + lam * mean residual^2, data MSE, mean residual^2); t_phys gets requires_grad."""
    data = ((net(t) - x) ** 2).mean()
    tp = t_phys.detach().requires_grad_(True)
    xp = net(tp)
    x1 = torch.autograd.grad(xp, tp, torch.ones_like(xp), create_graph=True)[0]
    x2 = torch.autograd.grad(x1, tp, torch.ones_like(x1), create_graph=True)[0]
    phys = ((x2 + 2 * d * x1 + w0**2 * xp) ** 2).mean()
    return data + lam * phys, data, phys


def train(s: dict, seed: int) -> dict:
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    net = models.mlp(s["width"], s["depth"])
    t, x = _data(s)
    if s["kind"] == "pinn":
        tp = physics_points(s)
    opt = torch.optim.Adam(net.parameters(), lr=s["lr"])
    curve = []
    start = time.perf_counter()
    for step in range(s["steps"] + 1):
        if s["kind"] == "pinn":
            loss, data, phys = pinn_loss(net, t, x, tp, s["d"], s["w0"], s["lam"])
            parts = (data, s["lam"] * phys)
        else:
            loss, parts = ((net(t) - x) ** 2).mean(), ()
        if step % LOG_EVERY == 0 or step == s["steps"]:
            curve.append((step, loss.item(), *(p.item() for p in parts)))
        if step == s["steps"]:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"net": net.eval(), "loss_curve": curve, "seconds": time.perf_counter() - start}


def get(kind: str, seed: int, **overrides) -> dict:
    """Trained net for (settings, seed): from runs/ if cached, else trained and saved."""
    s = settings(kind, **overrides)
    path = RUNS / f"{kind}-s{seed}-{run_key(s)}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        net = models.mlp(s["width"], s["depth"])
        net.load_state_dict(saved["state"])
        return {"net": net.eval(), "loss_curve": [tuple(p) for p in saved["loss_curve"]],
                "seconds": saved["seconds"]}
    out = train(s, seed)
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": out["net"].state_dict(), "loss_curve": out["loss_curve"],
                "seconds": out["seconds"]}, tmp)
    tmp.replace(path)
    return out


def predict(net: torch.nn.Module, t: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(t[:, None], dtype=torch.float32)).numpy()[:, 0].astype(np.float64)
