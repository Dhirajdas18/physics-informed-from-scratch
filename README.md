# Teach a net physics

A small neural network learns the motion of a damped spring from 10 early measurements. Trained on
data alone, it has no idea what happens next. Put the spring's equation into the loss and it can
predict where it has never seen data. This repo builds that up from scratch, then looks for where
the trick breaks, whether published fixes repair it, and when an ordinary solver is simply better.

**Live lab:** [dhirajdas18.github.io/physics-informed-from-scratch](https://dhirajdas18.github.io/physics-informed-from-scratch/).
Place measurements on the spring and train two networks on them, right in your browser: one sees
only the data, the other is also told the spring's equation.

## Features

- [x] 1. The spring, its exact solution, and a data-only net
- [x] 2. Physics in the loss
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

## 2. Physics in the loss

The second net is the same size, starts from the same random weights and sees the same 10 points.
Its loss gets one extra term:

  L = mean over the 10 points of (x_θ − x)² + λ · mean over 30 physics points of r²,
  r = x_θ″ + 2d·x_θ′ + ω0²·x_θ,  λ = 1e-4.

r is how far the net's curve is from obeying the spring's equation. The physics points are 30
evenly spaced times on [0, 1], and 19 of them fall after the last measurement. They need no
measurements, only the net's own output and its first and second derivatives with respect to t.
PyTorch gets those derivatives from autograd. `src/pinn/numpy_mlp.py` works them out by hand,
layer by layer: a linear layer passes derivatives straight through the weights, and a tanh layer
turns z′ into (1 − a²)·z′ and z″ into (1 − a²)·z″ − 2a(1 − a²)·z′², where a = tanh z. The weight
gradient then runs backwards through all three quantities at once. From the same seed-0 weights in
float64, the hand version and autograd agree on x, x′ and x″ to 8e-17, on the loss to a relative
1.2e-16, and on every weight gradient to a relative 6.0e-16. Over 50 Adam steps the weights stay
within 1e-10.

![With the equation in its loss, the net follows the true motion past its last measurement](docs/t2_fit.png)

On the same 5 seeds, after the last measurement (`docs/data/t2.json`):

| | data-only net | physics-informed net |
|---|---|---|
| mean \|error\| | 0.540 (0.411 to 0.633) | 0.0070 (0.0038 to 0.0121) |
| max \|error\| | 0.900 (0.763 to 1.016) | 0.0143 (0.0089 to 0.0187) |
| relative L2 | 3.14 (2.43 to 3.68) | 0.040 (0.023 to 0.064) |
| mean squared error on its 10 points | 1.8e-5 | 5.2e-5 |
| training time, CPU | 1.9 s | 5.5 s |

The physics-informed net is better on all 5 seeds. Its mean error is 78 times smaller than the
data-only net's (seed by seed, between 50 and 130 times). The post reports 0.0032 and "186×".
Seed 0 here gives 0.0121, so 50 times. I haven't tested why, but two things differ. The post
doesn't say how it measures error, so mine may not be the same measure. And Adam doesn't settle: the loss
keeps spiking (chart below), and seeds 0 and 1 happen to stop on a spike, with their data term 83
and 13 times above its lowest value after step 5,000. Those two seeds have the largest errors. I
kept the fixed rule (use the weights at step 20,000) rather than pick a better-looking checkpoint.

![The data term and the weighted physics term of the loss, seed 0](docs/t2_loss.png)

For the first 1,000 steps the net sits near zero, which makes r small and the data term large.
Then it starts fitting the points, the physics term jumps up, and both fall together. The physics
term, multiplied by λ, ends up larger than the data term.

![How far each net is from obeying the equation, along t](docs/t2_residual.png)

The equation is only enforced at the 30 ticks, so it's worth checking what happens between them.
The physics-informed net's residual has an RMS of 2.8 at the physics points and 9.8 over all 500
grid points (mean of 5 seeds), so the net obeys the equation less well between the ticks than on
them. The worst stretch is the first gap, from t = 0 to 0.034, where seed 0 reaches about 100;
leaving that gap out, the RMS is still 2.2 to 9.8 depending on the seed. For scale, each term of the equation is up to about 400 here
(ω0² = 400). The data-only net is at about 190 everywhere.

**In the lab** both nets train side by side in two Web Workers. The JavaScript physics gradient
(`pinnGrads` in `site/mlp.js`) is checked against the NumPy version over 50 Adam steps to 1e-12.
20,000 physics-informed steps take about 7.4 s in Node on an M-series Mac.

Run it: `uv run pinn report 2`.

## Credits

The idea comes from a Neuron post. The setup (d = 2, ω0 = 20, 10 early points) follows Ben Moseley's
[harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn) (MIT).

## License

MIT
