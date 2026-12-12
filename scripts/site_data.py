"""Write the lab's data (site/data/spring.json) and the JS test fixture (NumPy Adam steps)."""

import json
from pathlib import Path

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


if __name__ == "__main__":
    (root / "site/data/spring.json").write_text(json.dumps(spring_json()) + "\n")
    (root / "tests/fixtures/mlp_adam50.json").write_text(json.dumps(fixture()) + "\n")
    print("wrote site/data/spring.json and tests/fixtures/mlp_adam50.json")
