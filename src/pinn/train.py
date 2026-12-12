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
# Published fixes, settings from their papers (README); in the key only when used.
FIXES = {"fourier": {"sigma": 10.0, "m": 256},
         "anneal": {"alpha": 0.9, "every": 10},
         "causal": {"eps": [1e-2, 1e-1, 1.0, 10.0, 100.0], "delta": 0.99}}
# Topic 5: d and w0 unknown (d, w0 above stay the truth that makes the data), learned from d0, w00.
INVERSE_EXTRA = {"n_data": 10, "span": "post", "noise": 0.0, "d0": 3.0, "w00": 15.0}
KINDS = ("data", "pinn", "inverse")
LOG_EVERY = 100


def settings(kind: str, **overrides) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    base = {**DEFAULTS, **(PINN_EXTRA if kind != "data" else {}),
            **(INVERSE_EXTRA if kind == "inverse" else {})}
    fix = overrides.pop("fix", None)
    if fix is not None:
        if kind != "pinn" or fix not in FIXES:
            raise ValueError(f"unknown fix {fix!r} for kind {kind!r}")
        base.update({"fix": fix, **FIXES[fix]})
        overrides["fix"] = fix
        # Post-hoc check, not a scored setting: annealing and causal weights see r / w0^2 (README).
        if overrides.pop("scaled", False):
            if fix not in ("anneal", "causal"):
                raise ValueError("scaled needs fix 'anneal' or 'causal'")
            base["scaled"] = True
    unknown = set(overrides) - set(base)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    return {"kind": kind, **base, **overrides}


def run_key(s: dict) -> str:
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:8]


def _data(s: dict, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if s["kind"] == "inverse":  # noise drawn with the training seed; the truth is spring.D, W0
        t_data, x = spring.inverse_data(s["n_data"], s["span"], s["noise"], seed)
    else:
        t_data, _ = spring.data(spring.grid())
        x = spring.exact(t_data, s["d"], s["w0"])
    return (torch.tensor(t_data[:, None], dtype=torch.float32),
            torch.tensor(x[:, None], dtype=torch.float32))


def physics_points(s: dict) -> torch.Tensor:
    """n_phys evenly spaced times on [0, T], shape (n, 1)."""
    return torch.linspace(0, s["T"], s["n_phys"], dtype=torch.float32)[:, None]


def residual(net, tp: torch.Tensor, d: float, w0: float) -> torch.Tensor:
    """x'' + 2d x' + w0^2 x at tp (autograd w.r.t. the input); tp must require grad."""
    xp = net(tp)
    x1 = torch.autograd.grad(xp, tp, torch.ones_like(xp), create_graph=True)[0]
    x2 = torch.autograd.grad(x1, tp, torch.ones_like(x1), create_graph=True)[0]
    return x2 + 2 * d * x1 + w0**2 * xp


def pinn_loss(net, t, x, t_phys, d: float, w0: float, lam: float):
    """(data MSE + lam * mean residual^2, data MSE, mean residual^2); t_phys gets requires_grad."""
    data = ((net(t) - x) ** 2).mean()
    phys = (residual(net, t_phys.detach().requires_grad_(True), d, w0) ** 2).mean()
    return data + lam * phys, data, phys


def anneal_weight(g_r, g_d) -> float:
    """lambda-hat of Wang, Teng, Perdikaris (2020), Eq. 40: max |grad L_r| / mean |grad L_d|."""
    r = torch.cat([g.abs().flatten() for g in g_r])
    dd = torch.cat([g.abs().flatten() for g in g_d])
    return (r.max() / dd.mean()).item()


def causal_weights(r2: torch.Tensor, eps: float) -> torch.Tensor:
    """w_i = exp(-eps * sum_{k<i} r_k^2) (Wang, Sankaran, Perdikaris 2022, Eq. 3.5), no gradient."""
    r2 = r2.detach()
    prefix = torch.cat([r2.new_zeros(1), torch.cumsum(r2, 0)[:-1]])  # no cumsum - r2: cancels
    return torch.exp(-eps * prefix)


def build_net(s: dict) -> torch.nn.Module:
    if s.get("fix") == "fourier":
        return models.FourierMLP(s["width"], s["depth"], s["m"], s["sigma"])
    return models.mlp(s["width"], s["depth"])


def train(s: dict, seed: int) -> dict:
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    net = build_net(s)
    t, x = _data(s, seed)
    fix = s.get("fix")
    if s["kind"] != "data":
        tp = physics_points(s).requires_grad_(True)
    consts = []  # log d, log w0 when they are learned
    if s["kind"] == "inverse":
        consts = [torch.nn.Parameter(torch.tensor(float(np.log(v)))) for v in (s["d0"], s["w00"])]
    opt = torch.optim.Adam([*net.parameters(), *consts], lr=s["lr"])
    params = list(net.parameters())
    lam_d, stage, stage_steps = 1.0, 0, 0  # annealing weight; causal epsilon stage
    per_stage = s["steps"] // len(s["eps"]) if fix == "causal" else 0
    curve, step = [], 0
    start = time.perf_counter()
    while True:
        if s["kind"] == "data":
            loss = ((net(t) - x) ** 2).mean()
            parts, w = (), None
        else:
            data = ((net(t) - x) ** 2).mean()
            d, w0 = (consts[0].exp(), consts[1].exp()) if consts else (s["d"], s["w0"])
            r2 = residual(net, tp, d, w0)[:, 0] ** 2
            rs = r2 / s["w0"] ** 4 if s.get("scaled") else r2
            if fix == "anneal":
                phys = rs.mean()
                if step % s["every"] == 0:
                    g_r = torch.autograd.grad(phys, params, retain_graph=True)
                    g_d = torch.autograd.grad(data, params, retain_graph=True)
                    lam_d = (1 - s["alpha"]) * lam_d + s["alpha"] * anneal_weight(g_r, g_d)
                loss = phys + lam_d * data
                parts = (data, phys, torch.tensor(lam_d))
            elif fix == "causal":
                w = causal_weights(rs, s["eps"][min(stage, len(s["eps"]) - 1)])
                phys = (w * r2).mean()
                loss = data + s["lam"] * phys
                parts = (data, s["lam"] * phys, w.min())
            else:
                phys = r2.mean()
                loss = data + s["lam"] * phys
                parts = (data, s["lam"] * phys, *(c.exp() for c in consts))
        done = step == s["steps"] or (fix == "causal" and stage == len(s["eps"]))
        if step % LOG_EVERY == 0 or done:
            curve.append((step, loss.item(), *(p.item() for p in parts)))
        if done:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if fix == "causal":
            stage_steps += 1
            if parts[2].item() > s["delta"] or stage_steps >= per_stage:
                stage, stage_steps = stage + 1, 0
    return {"net": net.eval(), "loss_curve": curve, "seconds": time.perf_counter() - start,
            "steps_done": step,
            "eps_reached": s["eps"][min(stage, len(s["eps"]) - 1)] if fix == "causal" else None,
            "consts": tuple(c.exp().item() for c in consts) or None}


def get(kind: str, seed: int, **overrides) -> dict:
    """Trained net for (settings, seed): from runs/ if cached, else trained and saved."""
    s = settings(kind, **overrides)
    path = RUNS / f"{kind}-s{seed}-{run_key(s)}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        net = build_net(s)
        net.load_state_dict(saved["state"])
        return {"net": net.eval(), "loss_curve": [tuple(p) for p in saved["loss_curve"]],
                "seconds": saved["seconds"], "steps_done": saved.get("steps_done", s["steps"]),
                "eps_reached": saved.get("eps_reached"),
                "consts": tuple(saved["consts"]) if saved.get("consts") else None}
    out = train(s, seed)
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": out["net"].state_dict(), "loss_curve": out["loss_curve"],
                "seconds": out["seconds"], "steps_done": out["steps_done"],
                "eps_reached": out["eps_reached"], "consts": out["consts"]}, tmp)
    tmp.replace(path)
    return out


def predict(net: torch.nn.Module, t: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(t[:, None], dtype=torch.float32)).numpy()[:, 0].astype(np.float64)
