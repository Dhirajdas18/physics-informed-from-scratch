# Physics-informed networks from scratch

A small neural network that has seen only the first third of a spring's motion has no idea what
comes next. Tell it the spring's equation, inside its loss, and it predicts the rest. This repo
builds that from scratch: the network is trained in PyTorch, and its derivatives with respect to
time, the physics loss and every weight gradient are rebuilt by hand in NumPy and checked against
PyTorch. Then it looks for where the trick breaks.

**Live lab:** [dhirajdas18.github.io/physics-informed-from-scratch](https://dhirajdas18.github.io/physics-informed-from-scratch/):
place up to 10 measurements on the spring and train two networks on them in your browser, one that
sees only your dots and one that is also told the spring's equation, and compare their guesses
where there is no data.

**Result so far:** after the last measurement, the data-only network is off by 0.540 on average;
the physics-informed one by 0.0070, 78 times less, on all 5 seeds. Make the spring twice as stiff
and the physics-informed network gives up: it outputs a flat line, on every seed.

## Features

- [x] The spring and a data-only network: exact solution checked against SciPy's ODE solver; a tanh network with backpropagation and Adam by hand, same as PyTorch to 1e-10
- [x] Physics in the loss: the network's first and second derivatives with respect to time, worked out by hand through every tanh layer, and the gradient of the equation's error; same as PyTorch autograd to 1e-15
- [x] Where it breaks: a stiffer spring, a longer time span, the weight of the physics term and the number of points where it is checked, against a failure rule fixed in advance
- [ ] Published fixes: Fourier features, loss balancing by learning-rate annealing, causal training
- [ ] Learning unknown constants from noisy measurements, against an ordinary curve fit
- [ ] A PDE, Burgers' equation, against a finite-difference solver
- [ ] When it is worth it: every method side by side, with accuracy and time

## Findings

### The setup: a spring, 10 early measurements

A weight on a spring, pulled out to 1 and let go, swings back and forth while friction slowly
stops it:

$$x'' + 2d\,x' + \omega_0^2\,x = 0, \qquad d = 2,\ \omega_0 = 20,\ x(0) = 1,\ x'(0) = 0$$

$x''$ is the acceleration, $2d\,x'$ the friction (stronger the faster it moves), and
$\omega_0^2 x$ the spring pulling it back toward 0. The exact answer is

$$x(t) = e^{-dt}\left(\cos \omega t + \frac{d}{\omega}\sin \omega t\right), \qquad \omega = \sqrt{\omega_0^2 - d^2}$$

and it agrees with SciPy's ODE solver on 500 points in [0, 1] to within 5.8e-12.

The network gets 10 exact measurements, every 20th of the 500 points, all before t = 0.361. That
leaves 319 points after the last measurement with no data. Every score below is measured there.

```
t → dense 32 → tanh → dense 32 → tanh → dense 32 → tanh → dense 1 → x
```

2,209 weights, PyTorch's default starting values, Adam (learning rate 0.001) for 20,000
full-batch steps, 5 seeds. These settings were fixed before any score was read.

### Trained on data alone, it fits the 10 points and gets the future wrong

![The data-only network fits the 10 points and then drifts away from the true motion](docs/t1_fit.png)

The loss is the mean squared error at the 10 measurements.

| After the last measurement (5 seeds: mean, min to max) | data-only network |
|---|---|
| mean \|error\| | 0.540 (0.411 to 0.633) |
| max \|error\| | 0.900 (0.763 to 1.016) |
| error size ÷ motion size (relative L2) | 3.14 (2.43 to 3.68) |
| mean squared error on its 10 points | at most 6.8e-5 |
| training time, CPU | 1.9 s |

- **It fits its points almost exactly and is wrong on every seed.** Nothing in "fit these dots"
  says the spring keeps swinging, so it carries on along whatever smooth curve fits best, here a
  slow slide down. Its error is about three times the size of the motion.
- The post that inspired this project reports 0.593; seed 0 here gives 0.602. The post doesn't say
  how it measures error; here it is the mean |error| after the last measurement.
- **More training would not help.** The loss drops below 1e-6 by step 1,500 to 2,800, then Adam
  keeps bouncing it between about 1e-10 and 1e-4 (extremes over all seeds 2.6e-14 and 6.5e-4)
  without settling.

![Loss on the 10 points per step, 5 seeds](docs/t1_loss.png)

### Physics in the loss: 78 times smaller error where there is no data

The second network is the same size, starts from the same weights and sees the same 10 points. Its
loss adds the error in the spring's equation, the *residual*, at 30 evenly spaced times on [0, 1]
(19 of them after the last measurement):

$$L = \frac{1}{10}\sum_{i=1}^{10}\big(\hat x(t_i) - x_i\big)^2 + \lambda\,\frac{1}{30}\sum_{j=1}^{30} r(\tau_j)^2, \qquad r = \hat x'' + 2d\,\hat x' + \omega_0^2\,\hat x, \quad \lambda = 10^{-4}$$

The residual needs no measurements, only the network's own output and its first and second
derivatives with respect to t. A tanh layer $a = \tanh z$ passes them on as

$$a' = (1 - a^2)\,z', \qquad a'' = (1 - a^2)\,z'' - 2a(1 - a^2)\,z'^2$$

and a dense layer multiplies all three ($z$, $z'$, $z''$) by the same weights.

![With the equation in its loss, the network follows the true motion past its last measurement](docs/t2_fit.png)

| After the last measurement (5 seeds: mean, min to max) | data-only | physics-informed |
|---|---|---|
| mean \|error\| | 0.540 (0.411 to 0.633) | **0.0070** (0.0038 to 0.0121) |
| max \|error\| | 0.900 (0.763 to 1.016) | 0.0143 (0.0089 to 0.0187) |
| relative L2 | 3.14 (2.43 to 3.68) | 0.040 (0.023 to 0.064) |
| mean squared error on its 10 points | 1.8e-5 | 5.2e-5 |
| training time, CPU | 1.9 s | 5.5 s |

- **Better on all 5 seeds, 78 times on average** (50 to 130 times seed by seed). It gives up a
  little on the 10 points (5.2e-5 against 1.8e-5) to obey the equation everywhere else.
- **The post says 186 times; seed 0 here gives 50.** I haven't tested why. The post doesn't define
  its error, and Adam never settles: seeds 0 and 1 stop on a spike, with the data term 83 and 13
  times above its lowest value after step 5,000, and they are the two worst seeds. The rule stays
  "weights at step 20,000"; no better-looking checkpoint is picked.
- **It obeys the equation less well between the 30 points.** The residual's RMS is 2.8 at the
  points and 9.8 over all 500 (mean of 5 seeds), worst in the first gap, t = 0 to 0.034, where
  seed 0 reaches about 100. Leaving that gap out, it is still 2.2 to 9.8 by seed. For scale, each
  term of the equation is up to about 400 here; the data-only network's residual is about 190.

![The data term and the weighted physics term of the loss, seed 0](docs/t2_loss.png)

For the first 1,000 steps the network stays nearly flat, which keeps the residual small and the
data term large. Then it starts fitting the points, the physics term jumps, and both fall together;
at step 20,000 the weighted physics term is the larger of the two on every seed.

![How far each network is from obeying the equation, along t](docs/t2_residual.png)

### Where it breaks: a stiffer spring makes it give up

The rule, fixed before any of these runs: a setting **fails** if the error after the last
measurement is more than 0.3 times the size of the motion there (relative L2), averaged over 5
seeds. The 10 measurements stay the same early times (up to t = 0.361) in every case, and λ stays
10⁻⁴. The physics points keep the same density per swing: 30 · T · ω0 / 20 of them, evenly spaced
on [0, T].

![Each case's seed-0 guess against the true motion](docs/t3_cases.png)

| Case (5 seeds: mean, min to max) | physics points | relative L2 | size of its guess ÷ true size | verdict |
|---|---|---|---|---|
| ω0 = 20, T = 1 (the post's) | 30 | 0.040 (0.023 to 0.064) | 0.99 | passes |
| ω0 = 40, T = 1 | 60 | 1.00 (1.00 to 1.00) | 0.00 | **fails** |
| ω0 = 60, T = 1 | 90 | 1.00 (1.00 to 1.00) | 0.00 | **fails** |
| ω0 = 80, T = 1 | 120 | 1.00 (1.00 to 1.00) | 0.00 | **fails** |
| ω0 = 20, T = 2 | 60 | 0.276 (0.267 to 0.288) | 0.88 | passes, just |
| ω0 = 20, T = 4 | 120 | 0.315 (0.265 to 0.374) | 0.85 | **fails** |

- **A stiffer spring makes it collapse to a flat line, on every seed.** From ω0 = 40 the network
  outputs about 0 everywhere, even at its 10 measurements: its data term at the end equals the
  mean square of the 10 measured positions (0.305 against 0.305 at ω0 = 60, 0.508 against 0.508 at
  ω0 = 80). A flat line x = 0 obeys the spring's equation exactly, so it costs nothing in the
  physics term. Any curve that tries to swing through the dots but is slightly off pays
  λ · (error × ω0²)², and ω0² is 4 times larger at ω0 = 40 than at 20, 16 times at 80. The
  equation's own trivial answer wins.
- **A longer time span lets it drift.** With T = 2 and 4 it follows the swings at first, then lets
  them die out too early (its guess is 0.88 and 0.85 of the true size). T = 4 fails on 3 of 5
  seeds; T = 2 stays just under the line on all 5.

![Changing the weight of the physics term and the number of points](docs/t3_sweeps.png)

These two curves change one setting at a time on the post's case. They are only reported, and the
default settings stay as they were:

- **Too much physics weight gives the same flat line.** From λ = 0.01 the error is 1.00 on every
  seed. At λ = 10⁻⁶ the physics barely counts and the error rises to 0.175. λ = 10⁻⁵ gives the
  lowest error here, 0.010 (0.002 to 0.029), four times below the default's 0.040. Choosing it
  from this chart would mean tuning on the stretch the network is scored on, so the default stays
  10⁻⁴.
- **Too few physics points and it fails.** With 15 or fewer on [0, 1] (under 5 per swing;
  one swing lasts 0.32) the error is about 1 on every seed. 20 points is a coin toss (0.02 to 0.96 by seed).
  From 30 on it passes, and more points mostly help the best seeds (60 points: 0.002 to 0.25).

So the post's case sits in a narrow window: λ near 10⁻⁴, enough points per swing, a soft spring and
a short span. The next topic tries the published fixes on the failing cases.

**In the lab** you can pick ω0 (20, 40, 60, 80) and λ (10⁻⁵, 10⁻⁴, 10⁻³) and see the same
collapse in your browser; the readout says when the physics-informed network fails by this rule.

### The NumPy network and PyTorch agree

- **Data loss:** the forward pass, backpropagation and Adam by hand (`pinn/numpy_mlp.py`) match
  PyTorch in float64: gradients to a relative 1e-10, weights after 50 Adam steps to 1e-10.
- **Physics loss:** from the seed-0 weights, x, x′ and x″ by hand match autograd to 8e-17, the loss
  to a relative 1.2e-16 and every weight gradient to a relative 6.0e-16; 50 Adam steps stay within
  1e-10. The tests also flip one sign or one factor in the hand formulas and check that the match
  fails.
- **Browser:** `site/mlp.js` is tested against NumPy through Node, data-only and physics-informed,
  over 50 Adam steps to 1e-12. 20,000 physics-informed steps take about 7.4 s in Node on an
  M-series Mac.
- **Reproducible:** retraining the 5 physics-informed networks from scratch gives the same numbers
  to the last digit.

## Quick start

```bash
uv sync
uv run pytest -q          # includes the JavaScript tests when Node is installed
uv run pinn report 1      # 5 data-only networks if not cached (about 2 s each), rebuilds docs/
uv run pinn report 2      # 5 physics-informed networks if not cached (about 6 s each)
uv run pinn report 3      # 85 more networks (17 settings × 5 seeds) if not cached, about 10 minutes
```

```python
from pinn import report, spring, train

t = spring.grid()                                   # 500 times on [0, 1]
run = train.get("pinn", 0)                          # seed 0: cached in runs/, or trained
x_hat = train.predict(run["net"], t)
mask = spring.no_data_mask(t, spring.data(t)[0])    # after the last measurement
report.errors(x_hat, spring.exact(t), mask)         # mean |error|, max |error|, relative L2
```

## Design

| Module | What it does |
|---|---|
| `pinn/spring.py` | The spring: exact solution, evaluation grid, the 10 measurement times |
| `pinn/models.py` | The network in PyTorch (1 → 32 → 32 → 32 → 1, tanh) |
| `pinn/numpy_mlp.py` | The same network by hand in NumPy: forward pass, x′ and x″ with respect to t, backpropagation of the data and physics losses, PyTorch's Adam step |
| `pinn/train.py` | Full-batch Adam on CPU, data-only or physics-informed; weights cached per settings and seed in `runs/` |
| `pinn/report.py`, `pinn/cli.py` | `pinn report <topic>`: charts and the numbers behind them in `docs/` |
| `site/mlp.js`, `site/worker.js` | Both losses and their gradients in JavaScript, training in a Web Worker for the live lab, tested against NumPy through Node |

- **No-data points are only scored.** Every setting is fixed in advance; nothing is tuned on the
  stretch after the last measurement.
- **No lucky seed.** Every number is over 5 seeds, with the range; the lab and charts show seed 0.
- Idea from a Neuron post ("Teach a net physics"). The setup (d = 2, ω0 = 20, 10 early points)
  follows Ben Moseley's [harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn)
  (MIT). Code and numbers here are our own.

MIT licence.
