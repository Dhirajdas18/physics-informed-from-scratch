# Teach a net physics

A small neural network learns the motion of a damped spring from 10 early measurements. Trained on
data alone, it has no idea what happens next. Put the spring's equation into the loss and it can
predict where it has never seen data. This repo builds that up from scratch, then looks for where
the trick breaks, whether published fixes repair it, and when an ordinary solver is simply better.

**Live lab:** [dhirajdas18.github.io/physics-informed-from-scratch](https://dhirajdas18.github.io/physics-informed-from-scratch/).
Place measurements on the spring and train a network on them, right in your browser.

## Features

- [x] 1. The spring, its exact solution, and a data-only net
- [ ] 2. Physics in the loss
- [ ] 3. Where it breaks
- [ ] 4. Published fixes
- [ ] 5. Learning unknown constants
- [ ] 6. A PDE: Burgers' equation
- [ ] 7. When it is worth it

## 1. The spring and a net that only sees data

The spring obeys

  x″ + 2d·x′ + ω0²·x = 0,  with d = 2, ω0 = 20, x(0) = 1, x′(0) = 0.

The first term is acceleration. The 2d·x′ term is friction, which slows it in proportion to its
speed. The ω0²·x term is the spring pulling it back toward 0. Because d is much smaller than ω0, it
swings back and forth while the swings shrink. The exact answer is

  x(t) = e^(−dt)·(cos ωt + (d/ω)·sin ωt),  ω = √(ω0² − d²).

(`src/pinn/spring.py`). It agrees with SciPy's ODE solver on 500 points in [0, 1] to within
5.8e-12.

The network takes t and returns x: 1 → 32 → 32 → 32 → 1 with tanh between layers, 2,209 weights.
It is trained with Adam (learning rate 1e-3) for 20,000 steps on the mean squared error at 10
measurements, which are every 20th grid point up to t = 0.361. That leaves 319 grid points after
the last measurement with no data at all. PyTorch does the training. `src/pinn/numpy_mlp.py`
rebuilds the forward pass, the backpropagation and Adam by hand in NumPy, and the tests check them
against PyTorch: gradients agree to a relative 1e-10, and the weights after 50 Adam steps to 1e-10.

![The data-only net fits the 10 points and then drifts away from the true motion](docs/t1_fit.png)

Measured on 5 seeds after the last measurement, as mean (lowest to highest) (`docs/data/t1.json`):

| | data-only net |
|---|---|
| mean \|error\| | 0.540 (0.411 to 0.633) |
| max \|error\| | 0.900 (0.763 to 1.016) |
| error size ÷ motion size (relative L2) | 3.14 (2.43 to 3.68) |
| mean squared error on its 10 points | at most 6.8e-5 |
| training time, CPU | 1.9 s |

The net fits its 10 points almost exactly and still gets the future wrong on every seed. Nothing in
its training says the motion should keep swinging, so it carries on along whatever smooth curve
fits best, here a slow slide down. Its error is about three times the size of the motion it should be following.
The post that gave me the idea reports 0.593 for this net; seed 0 here gives 0.602. The post doesn't
say how it measures error. Here it is the mean |error| after the last measurement.

![Loss on the 10 points per step, 5 seeds](docs/t1_loss.png)

The loss drops below 1e-6 by step 1,500 to 2,800, depending on the seed. From step 5,000 on, Adam
keeps bouncing it between about 1e-10 and 1e-4 (the extremes over all seeds are 2.6e-14 and
6.5e-4) without settling. More steps would not help: the points are already fitted.

**In the lab** the same network runs in JavaScript (`site/mlp.js`, checked against the NumPy
version in `tests/mlp.test.mjs`). It trains in a Web Worker from the dots you place.

Run it: `uv sync`, `uv run pytest`, `uv run pinn report 1`.

## Credits

The idea comes from a Neuron post. The setup (d = 2, ω0 = 20, 10 early points) follows Ben Moseley's
[harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn) (MIT).

## License

MIT
