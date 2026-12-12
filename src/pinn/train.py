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
KINDS = ("data",)
LOG_EVERY = 100


def settings(kind: str, **overrides) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    return {"kind": kind, **DEFAULTS, **overrides}


def run_key(s: dict) -> str:
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:8]


def _data(s: dict) -> tuple[torch.Tensor, torch.Tensor]:
    t_data, _ = spring.data(spring.grid())
    x = spring.exact(t_data, s["d"], s["w0"])
    return (torch.tensor(t_data[:, None], dtype=torch.float32),
            torch.tensor(x[:, None], dtype=torch.float32))


def train(s: dict, seed: int) -> dict:
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    net = models.mlp(s["width"], s["depth"])
    t, x = _data(s)
    opt = torch.optim.Adam(net.parameters(), lr=s["lr"])
    curve = []
    start = time.perf_counter()
    for step in range(s["steps"] + 1):
        loss = ((net(t) - x) ** 2).mean()
        if step % LOG_EVERY == 0 or step == s["steps"]:
            curve.append((step, loss.item()))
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
