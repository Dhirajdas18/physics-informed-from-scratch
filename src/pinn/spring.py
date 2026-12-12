"""The damped spring x'' + 2d x' + w0^2 x = 0 with x(0) = 1, x'(0) = 0, and its exact solution."""

import numpy as np

D = 2.0
W0 = 20.0


def exact(t: np.ndarray, d: float = D, w0: float = W0) -> np.ndarray:
    """Underdamped solution e^(-dt) (cos wt + (d/w) sin wt), w = sqrt(w0^2 - d^2)."""
    if d >= w0:
        raise ValueError(f"only the underdamped case is supported (d={d} must be < w0={w0})")
    w = np.sqrt(w0**2 - d**2)
    return np.exp(-d * t) * (np.cos(w * t) + d / w * np.sin(w * t))


def grid(T: float = 1.0, per_unit: int = 500) -> np.ndarray:
    """Evaluation grid on [0, T]: per_unit points per time unit."""
    return np.linspace(0.0, T, round(per_unit * T))


def data(t_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 10 measurement times: every 20th grid point among the first 200."""
    idx = np.arange(0, 200, 20)
    return t_grid[idx], idx


def no_data_mask(t_grid: np.ndarray, t_data: np.ndarray) -> np.ndarray:
    """Grid points after the last measurement."""
    return t_grid > t_data.max()


SPANS = {"full": 1.0, "post": 180 / 499}  # post: up to the post's last measurement time


def inverse_data(n: int, span: str, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """n evenly spaced times on [0, span] and the exact motion plus Gaussian noise (rng = seed)."""
    if span not in SPANS:
        raise ValueError(f"unknown span {span!r}")
    t = np.linspace(0.0, SPANS[span], n)
    if span == "post" and n == 10:
        t = data(grid())[0]  # bit-identical to the post's times
    return t, exact(t) + noise * np.random.default_rng(seed).standard_normal(n)
