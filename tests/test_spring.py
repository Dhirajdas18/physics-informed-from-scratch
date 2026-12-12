import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pinn import spring


def test_exact_initial_conditions():
    assert spring.exact(np.array([0.0]))[0] == pytest.approx(1.0, abs=1e-15)
    h = 1e-6
    slope = (spring.exact(np.array([h])) - spring.exact(np.array([-h])))[0] / (2 * h)
    assert abs(slope) < 1e-6


def test_exact_matches_solve_ivp():
    t = spring.grid()
    d, w0 = spring.D, spring.W0
    sol = solve_ivp(lambda _, y: [y[1], -2 * d * y[1] - w0**2 * y[0]], (0, 1), [1.0, 0.0],
                    t_eval=t, method="RK45", rtol=1e-11, atol=1e-12)
    assert np.max(np.abs(sol.y[0] - spring.exact(t))) < 1e-8


def test_grid_default():
    t = spring.grid()
    assert t.shape == (500,) and t[0] == 0 and t[-1] == 1


def test_data_slice():
    t = spring.grid()
    t_data, idx = spring.data(t)
    assert len(t_data) == 10
    assert list(idx) == list(range(0, 200, 20))
    assert t_data[-1] == pytest.approx(180 / 499)


def test_no_data_mask():
    t = spring.grid()
    t_data, _ = spring.data(t)
    mask = spring.no_data_mask(t, t_data)
    assert mask.sum() == 319 and not mask[180] and mask[181]


def test_overdamped_raises():
    with pytest.raises(ValueError):
        spring.exact(np.array([0.0]), d=20.0, w0=20.0)
