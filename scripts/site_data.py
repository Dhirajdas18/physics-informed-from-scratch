"""Write the lab's data (site/data/spring.json) and the JS test fixture (NumPy Adam steps)."""

import json
from pathlib import Path

import numpy as np
import torch

from pinn import models, numpy_mlp, spring

root = Path(__file__).resolve().parents[1]


def spring_json() -> dict:
    t = spring.grid()
    t_data, idx = spring.data(t)
    return {"d": spring.D, "w0": spring.W0, "t": t.round(6).tolist(),
            "x": spring.exact(t).round(6).tolist(), "default_idx": idx.tolist()}


def fixture(steps: int = 50) -> dict:
    """Seed-0 init in float64, then `steps` NumPy Adam steps on the 10 default points."""
    torch.manual_seed(0)
    params = numpy_mlp.params_from_torch(models.mlp().double())
    t_data, _ = spring.data(spring.grid())
    t, x = t_data[:, None], spring.exact(t_data)[:, None]
    init = params
    state = None
    for _ in range(steps):
        _, g = numpy_mlp.grads(params, t, x)
        params, state = numpy_mlp.adam_step(params, g, state)
    as_list = lambda ps: [{"W": W.tolist(), "b": b.tolist()} for W, b in ps]  # noqa: E731
    loss0, _ = numpy_mlp.grads(init, t, x)
    return {"t": t[:, 0].tolist(), "x": x[:, 0].tolist(), "steps": steps, "lr": 1e-3,
            "init": as_list(init), "final": as_list(params), "loss0": loss0}


def pinn_fixture(steps: int = 50, lam: float = 1e-4) -> dict:
    """Seed-0 init in float64, then `steps` NumPy Adam steps on the physics-informed loss."""
    torch.manual_seed(0)
    params = numpy_mlp.params_from_torch(models.mlp().double())
    t_data, _ = spring.data(spring.grid())
    t, x = t_data[:, None], spring.exact(t_data)[:, None]
    tp = np.linspace(0, 1, 30)[:, None]
    init = params
    state = None
    for _ in range(steps):
        _, _, g = numpy_mlp.pinn_grads(params, t, x, tp, spring.D, spring.W0, lam)
        params, state = numpy_mlp.adam_step(params, g, state)
    loss0, parts0, _ = numpy_mlp.pinn_grads(init, t, x, tp, spring.D, spring.W0, lam)
    return {"t": t[:, 0].tolist(), "x": x[:, 0].tolist(), "t_phys": tp[:, 0].tolist(),
            "d": spring.D, "w0": spring.W0, "lam": lam, "steps": steps, "lr": 1e-3,
            "init": _as_list(init), "final": _as_list(params), "loss0": loss0,
            "physics0": parts0["physics"]}


def fix_fixture(steps: int = 50) -> dict:
    """Seed-0 init, then `steps` NumPy steps with each JS-ported fix (annealing, causal)."""
    from pinn import train

    torch.manual_seed(0)
    init = numpy_mlp.params_from_torch(models.mlp().double())
    t_data, _ = spring.data(spring.grid())
    t, x = t_data[:, None], spring.exact(t_data)[:, None]
    tp = np.linspace(0, 1, 30)[:, None]
    out = {"t": t[:, 0].tolist(), "x": x[:, 0].tolist(), "t_phys": tp[:, 0].tolist(),
           "steps": steps, "init": _as_list(init)}
    for fix in ("anneal", "causal"):
        s = {**train.settings("pinn", fix=fix), "steps": steps}  # causal: steps/5 per epsilon
        params, info = numpy_mlp.fit(init, t, x, tp, s, steps)
        out[fix] = {"settings": {k: s[k] for k in ("d", "w0", "lam", "lr", *train.FIXES[fix])},
                    "budget": steps, "final": _as_list(params), "info": info}
    return out


def inverse_fixture(steps: int = 50) -> dict:
    """Seed-0 init, then `steps` NumPy steps learning d and w0 from (3, 15) on noisy post data."""
    torch.manual_seed(0)
    init = numpy_mlp.params_from_torch(models.mlp().double())
    t, y = spring.inverse_data(10, "post", 0.01, seed=0)
    tp = np.linspace(0, 1, 30)[:, None]
    params, d, w0 = numpy_mlp.inverse_fit(init, t[:, None], y[:, None], tp, 3.0, 15.0, 1e-4, 1e-3,
                                          steps)
    return {"t": t.tolist(), "x": y.tolist(), "t_phys": tp[:, 0].tolist(), "steps": steps,
            "d0": 3.0, "w00": 15.0, "lam": 1e-4, "init": _as_list(init),
            "final": _as_list(params), "d": d, "w0": w0}


def _as_list(ps):
    return [{"W": W.tolist(), "b": b.tolist()} for W, b in ps]


if __name__ == "__main__":
    (root / "site/data/spring.json").write_text(json.dumps(spring_json()) + "\n")
    (root / "tests/fixtures/mlp_adam50.json").write_text(json.dumps(fixture()) + "\n")
    (root / "tests/fixtures/pinn_adam50.json").write_text(json.dumps(pinn_fixture()) + "\n")
    (root / "tests/fixtures/fix_adam50.json").write_text(json.dumps(fix_fixture()) + "\n")
    (root / "tests/fixtures/inverse_adam50.json").write_text(json.dumps(inverse_fixture()) + "\n")
    print("wrote site/data/spring.json and tests/fixtures/{mlp,pinn,fix,inverse}_adam50.json")
