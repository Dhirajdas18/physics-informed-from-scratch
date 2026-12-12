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
and the physics-informed network gives up: it outputs a flat line, on every seed. Three published
fixes, each with its paper's settings, rescue none of the failing cases and break the case that
worked. Told nothing about the spring's constants, it learns them less precisely than an
ordinary curve fit, except when the measurements are too sparse for the fit to find the right
frequency. On Burgers' equation, the paper's PINN reaches 5.7·10⁻³ in a minute;
finite differences reach the same error in 0.02 s. Of 18 cases across the project, a PINN beat the
classical tool in 2.

## Features

- [x] The spring and a data-only network: exact solution checked against SciPy's ODE solver; a tanh network with backpropagation and Adam by hand, same as PyTorch to 1e-10
- [x] Physics in the loss: the network's first and second derivatives with respect to time, worked out by hand through every tanh layer, and the gradient of the equation's error; same as PyTorch autograd to 1e-15
- [x] Where it breaks: a stiffer spring, a longer time span, the weight of the physics term and the number of points where it is checked, against a failure rule fixed in advance
- [x] Published fixes: Fourier features, loss balancing by learning-rate annealing, causal training, each with its paper's settings, on the failing cases
- [x] Learning unknown constants from noisy measurements, against a closed-form curve fit and an ODE-solver fit, from the same 5 starting guesses
- [x] A PDE, Burgers' equation: the paper's PINN setup against a finite-difference solver and the exact Hopf–Cole solution, accuracy and time
- [x] When it is worth it: every case next to the classical tool for the same job, with accuracy and time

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

### Published fixes, with their papers' settings: none rescues a failing case

Three fixes from the literature, each tried alone on the four failing cases from above and on the
post's case, which must not get worse. Same network, same 20,000 Adam steps, same 5 seeds, same
failure rule. Every setting was taken from the paper's own text and written down before the first
run:

- **Fourier features** (Tancik et al. 2020, Eq. 5): the network sees
  $\gamma(t) = [\cos 2\pi B t,\ \sin 2\pi B t]$ instead of $t$, with 256 fixed frequencies
  $B \sim \mathcal{N}(0, \sigma^2)$. The paper gives no σ for a 1-D input and treats it as a
  setting to tune, so σ = 10 (its image value) was declared for every case.
- **Loss balancing by learning-rate annealing** (Wang, Teng, Perdikaris 2021, Algorithm 1): the
  loss becomes $L_r + \lambda_d L_d$, and every 10 steps the data weight moves 90% of the way to
  $\hat\lambda = \max|\nabla_\theta L_r| \,/\, \overline{|\nabla_\theta L_d|}$. It replaces λ.
- **Causal training** (Wang, Sankaran, Perdikaris 2022, Algorithm 1): the residual at the i-th
  physics point counts with weight $w_i = \exp(-\varepsilon \sum_{k<i} r_k^2)$, so later times
  only count once earlier ones obey the equation. ε steps through 10⁻², 10⁻¹, 1, 10, 100, moving
  on when every weight passes 0.99 or after 4,000 steps. The paper also weights the starting
  condition by 10³; that is not copied here, so only the weighting changes and the data term and
  λ stay as the post's.

![Relative L2 after the last measurement, each fix on each case](docs/t4_results.png)

| Case (5 seeds: mean, min to max) | plain | Fourier features | loss balancing | causal |
|---|---|---|---|---|
| ω0 = 20, T = 1 (the post's) | 0.040 (0.023 to 0.064) | 1.43 (1.02 to 1.74) | 3.27 (2.30 to 3.86) | 1.71 (1.04 to 2.12) |
| ω0 = 40, T = 1 | 1.00 (1.00 to 1.00) | 0.74 (0.51 to 0.88) | 4.42 (1.89 to 7.01) | 5.44 (4.01 to 7.74) |
| ω0 = 60, T = 1 | 1.00 (1.00 to 1.00) | 0.44 (0.18 to 0.66) | 7.42 (3.04 to 9.50) | 3.12 (1.51 to 4.98) |
| ω0 = 80, T = 1 | 1.00 (1.00 to 1.00) | 0.49 (0.37 to 0.63) | 5.04 (2.68 to 8.30) | 3.83 (2.30 to 6.64) |
| ω0 = 20, T = 4 | 0.315 (0.265 to 0.374) | 2.20 (1.32 to 3.01) | 6.95 (5.17 to 9.42) | 5.96 (2.48 to 12.1) |

Every fix fails every case, and all three make the post's case fail, which passed without them.

![Each method's seed-0 guess at ω0 = 80](docs/t4_fits.png)

- **Fourier features stop the flat line but do not pass.** At ω0 = 40 to 80 the guess swings
  again, at 0.52 to 0.77 of the true size where plain gave 0.00, and the error drops from 1.00 to
  0.44 to 0.74. On the post's case it fits the 10 dots about 40 times more closely than plain (data term
  1.4·10⁻⁶ against 5.2·10⁻⁵) while breaking the equation between the physics points: the residual's
  RMS on the 500-point grid is 5.2·ω0², against 0.024·ω0² for plain.
- **Loss balancing turns the physics off.** The rule sets the *mean* data gradient equal to the
  *largest* physics gradient, so the data weight λ_d ends between 1.5·10⁷ and 2.9·10¹¹. Against
  the dots the equation then weighs at most 7·10⁻⁸, where the post uses 10⁻⁴ (and topic 3 already
  failed at 10⁻⁶). After the last dot the guess swings 3 to 7 times too wide.
- **Causal weights never open.** In every run the smallest weight ends at 0.0, so no stage ever
  reached 0.99 and each ε got its full 4,000 steps. The equation never counts at the late physics
  points, and the guess there swings 1.7 to 6 times too wide.

![Fourier features: error against the scale σ](docs/t4_sigma.png)

These two checks are only reported; the scored results above stay as declared:

- **σ decides whether Fourier features help.** With σ = 1, four of the five cases pass (0.053 at
  ω0 = 40, 0.18 at 60, 0.167 at T = 4, 0.242 on the post's case); ω0 = 80 misses at 0.319. Picking
  σ from this chart would mean tuning on the stretch the network is scored on, which the Fourier
  paper avoids by tuning on held-out data that this setup does not have.
- **Dividing the residual by ω0² does not rescue the other two.** Raw residuals here are of size
  ω0²·x, hundreds to thousands, so this run fed $r/\omega_0^2$ to the annealing rule and to the
  causal weights. Loss balancing does not change (3.14 against 3.27 on the post's case): rescaling
  the equation rescales λ_d by the same factor, so the loss only changes by a constant, which Adam
  ignores. Causal training improves on the post's case (0.66) and at T = 4 (0.39), still fails
  both, and at ω0 = 40 to 80 falls back to the flat line (1.00).

**In the lab** you can switch on loss balancing or causal training, both ported to JavaScript and
checked against NumPy, and watch them fail on the post's spring too. Fourier features are left
out: each training step took 3 times as long in the Python version.

### Learning the spring's constants: a curve fit is better, except when the data are sparse

Now nobody is told d or ω0. The physics-informed network carries them as two extra trained
numbers ($d = e^a$, $\omega_0 = e^b$, so both stay positive) and learns them with its weights,
from the same loss. It competes with two classical fits that also need no starting position or
speed:

- **Closed-form fit:** $x = A e^{-dt}\cos(\omega_d t + \varphi)$, 4 unknowns, SciPy's
  `least_squares`; then $\omega_0 = \sqrt{\omega_d^2 + d^2}$.
- **ODE-solver fit:** integrate the spring's equation with `solve_ivp` inside `least_squares`,
  unknowns $(x_0, v_0, d, \omega_0)$. It needs no closed form either, which matters for the
  question of when a PINN is the right tool.

All three get the same measurements (10 or 30, spread over the post's first 36% or over all of
[0, 1], with Gaussian noise σ = 0, 0.01 or 0.05) and the same 5 starting guesses for (d, ω0):
(1, 10), (1, 30), (4, 10), (4, 30), (3, 15). A run **succeeds** if both constants end within 5%
of the truth (d = 2, ω0 = 20). Each cell is 25 runs: 5 seeds (network start and noise) × 5 starts.

![Share of runs within 5% on both constants](docs/t5_success.png)

| Measurements | noise σ | physics-informed | closed-form fit | ODE-solver fit |
|---|---|---|---|---|
| 10 in the first 36% (the post's) | 0 | 0.36 | 1.00 | 1.00 |
| | 0.01 | 0.28 | 1.00 | 1.00 |
| | 0.05 | 0.12 | 0.80 | 0.80 |
| 30 in the first 36% | 0 | 0.40 | 1.00 | 1.00 |
| | 0.01 | 0.40 | 1.00 | 1.00 |
| | 0.05 | 0.08 | 0.40 | 0.40 |
| 10 over [0, 1] | 0 | **0.72** | 0.60 | 0.60 |
| | 0.01 | 0.64 | 0.60 | **0.72** |
| | 0.05 | **0.40** | 0.12 | 0.12 |
| 30 over [0, 1] | 0 | 0.72 | 1.00 | 1.00 |
| | 0.01 | 0.76 | 1.00 | 1.00 |
| | 0.05 | 0.68 | 1.00 | 1.00 |

- **Where the data cover enough swings, the fits win easily.** On clean data both fits find d and
  ω0 to about 10⁻⁹ from every start, in under 0.1 s (median 0.0008 s closed-form, 0.07 s
  ODE-solver). The network takes 5.8 s and, on the post's 10 clean points, ends with d between
  2.02 and 3.33: above the truth in all 25 runs. Its median errors there are 0.145 on d and 0.094
  on ω0.
- **The network's d is still settling after 20,000 steps.** ω0 locks on early from every start
  (below, seed 0 with σ = 0.01); d drifts down towards 2 for the whole run. The two starts at
  ω0 = 30 first overshoot d to about 70.

![Seed 0: learned d and ω0 over training from each start](docs/t5_paths.png)

- **With 10 measurements over [0, 1] the fits fall into a false frequency.** The points are 1/9
  apart, so a swing at $2\pi \cdot 9 - 19.9 = 36.65$ rad/s passes through the same 10 points as the
  true 19.9. On clean data the closed-form fit lands on ω0 = 36.7 from both starts at ω0 = 30, on
  every seed, and the ODE-solver fit does the same from (4, 10) and (4, 30): 10 of 25 runs each. The network's ω0 ends between 19.5
  and 20.0 on average from every start, never near 36.7. With noise σ = 0.05 it succeeds in 40% of
  runs against 12% for either fit.
- **The 30 physics points are what keep it off the false frequency.** Same sparse case, no noise,
  but only 10 physics points (as sparse as the data): 0 of 25 runs succeed, and ω0 ends anywhere
  from 8.6 to 20.2. With the default 30 it was 18 of 25. This check is only reported.
- **More noisy points can hurt the fits in a short window.** At σ = 0.05, 30 points in the first
  36% succeed less often than 10 (0.40 against 0.80), for both fits.

So for this spring, where the closed form is known and the measurements cover the motion, use the
curve fit: it is more accurate, and the ODE-solver version needs no closed form. The network earns
its place when the measurements are too sparse to pin down the frequency and the equation, checked
at many more times than there are measurements, fills the gaps.

**In the lab** you can choose "learned from your dots": the physics-informed network starts from
d = 3, ω0 = 15 and the readout shows what it learned. On the 10 default dots, seed 0 gives
d = 2.16 and ω0 = 19.86.

### A PDE, Burgers' equation: finite differences reach the same error about 3,000 times faster

The example that made PINNs famous (Raissi, Perdikaris, Karniadakis 2017, sec. 2.1): a wave that
steepens into a near-shock at x = 0.

$$u_t + u\,u_x - \frac{0.01}{\pi}\,u_{xx} = 0, \quad x \in [-1, 1],\ t \in [0, 1], \quad u(0, x) = -\sin \pi x, \quad u(t, \pm 1) = 0$$

The network runs in the paper's setup, checked against both the paper's text and the authors'
code: 9 layers of 20 tanh units (3,021 weights); 100 training points drawn from the initial and
boundary values; 10,000 Latin-hypercube points where the equation is checked; loss = data MSE +
mean residual²; SciPy's L-BFGS-B with the authors' options. The paper reports a relative L2 error
of 6.7·10⁻⁴ after about 60 s on a GPU.

- **Reference:** the exact solution by the Hopf–Cole formula, computed here by quadrature on the
  authors' grid (256 x × 100 t). On a one-off check it matched the authors' own data file to
  4·10⁻¹¹.
- **Finite differences:** method of lines, second-order central differences, SciPy's BDF
  integrator. Its error falls by 4 each time the grid doubles, the second-order rate.
- **Second network row:** the spring's network and optimiser (2-32-32-32-1, Adam 1e-3, 20,000
  steps) on the same points, to show how much the paper's choices matter.

![Error against wall time](docs/t6_cost.png)

| Method (5 seeds: mean, min to max) | relative L2 vs exact | wall time |
|---|---|---|
| PINN, Raissi's setup (L-BFGS) | 5.7·10⁻³ (7.7·10⁻⁴ to 1.0·10⁻²) | 62 s (40 to 89) |
| PINN, spring defaults (Adam) | 0.23 (0.055 to 0.58) | 91 s (90 to 93) |
| Finite differences, 255 cells | 6.4·10⁻³ | 0.012 s |
| Finite differences, 510 cells | 1.6·10⁻³ | 0.020 s |
| Finite differences, 1,020 cells | 4.1·10⁻⁴ | 0.034 s |
| Finite differences, 16,320 cells | 1.6·10⁻⁶ | 0.60 s |

![u(x) at three times: exact, PINN seed 0 and finite differences on 255 cells](docs/t6_snapshots.png)

- **The PINN works, as the paper says.** Its best seed reaches 7.7·10⁻⁴, close to the paper's
  6.7·10⁻⁴, and its curves sit on the exact ones at the scale of the snapshots. Across 5 seeds the
  error spreads over a factor of 13; the paper reports one run.
- **Finite differences match it about 3,000 times faster.** The coarsest grid at or below the PINN's mean
  error is 510 cells, at 0.020 s against 62 s. 1,020 cells beat the PINN's best seed in 0.034 s,
  and the finite-difference error keeps falling with the grid, to 1.6·10⁻⁶ in 0.6 s.
- **L-BFGS stops on its own long before its limit.** Every run ended on SciPy's rule "relative
  reduction of f ≤ factr·epsmch" after 3,285 to 7,033 iterations, out of the 50,000 allowed: the
  loss stopped improving by more than machine precision. Retraining gives the same numbers to the
  last digit.
- **The paper's choices matter.** The spring's smaller network with Adam ends 40 times worse on
  average (0.23), in more time.

This is the friendliest case for finite differences: one space dimension, a known equation, a
simple domain. The case for a PINN rests on what this topic does not test, such as many dimensions,
awkward geometry, or measurements mixed in, as in the last topic.

**In the lab** a slider moves through time and draws the exact solution, the PINN's seed-0 answer
and the 255-cell finite-difference answer, with each one's error at that time.

### When it is worth it: in 2 of 18 cases here, a PINN beat the classical tool

Every case from topics 3 to 6 next to the classical tool for the same job. The two spring rows
that are new here run on the same 10 dots as the network:

- **ODE solver, d and ω0 known:** the network was told the equation, so the fair rival is told it
  too. It finds the start position and speed that best fit the 10 dots (a linear least-squares
  problem) and solves the equation from there.
- **ODE fit, d and ω0 unknown:** the same, but it also has to find d and ω0. It runs from topic 5's
  5 fixed starts, and the start with the lowest misfit on the 10 dots is kept.

![The spring cases: error after the last dot, four methods](docs/t7_summary.png)

| Case | PINN | best published fix | ODE solver, constants known | ODE fit, constants unknown |
|---|---|---|---|---|
| ω0 = 20, T = 1 (the post's) | 0.040, 5.4 s | 1.43 (Fourier), 14 s | 8·10⁻¹¹, 0.004 s | 8·10⁻¹¹, 0.17 s |
| ω0 = 40, T = 1 | 1.00, 5.6 s | 0.74 (Fourier), 16 s | 2·10⁻¹⁰, 0.006 s | 1·10⁻¹⁰, 0.39 s |
| ω0 = 60, T = 1 | 1.00, 6.8 s | 0.44 (Fourier), 21 s | 2·10⁻¹⁰, 0.009 s | 2·10⁻⁹, 0.84 s |
| ω0 = 80, T = 1 | 1.00, 7.3 s | 0.49 (Fourier), 55 s | 1·10⁻¹⁰, 0.012 s | **1.52**, 3.6 s |
| ω0 = 20, T = 4 | 0.315, 7.0 s | 2.20 (Fourier), 87 s | 9·10⁻¹¹, 0.010 s | 9·10⁻¹¹, 0.18 s |

Errors are relative L2 after the last dot, the network columns as 5-seed means; times are on
this laptop's CPU. A run fails above 0.3.

- **Told the same equation, the solver is exact and 600 to 1,400 times faster.** Its error is at
  rounding level in every case, including the four where the network gives up.
- **The ODE fit fails once, at ω0 = 80, for the same reason as topic 5.** The 10 dots are 0.04 s
  apart, and a spring at ω0 = 80 completes about half a swing between two dots. The fit settles on
  ω0 = 76.8, a different frequency that passes through the same 10 dots. Without d and ω0, nothing
  can tell those two motions apart from these dots.
- **Learning d and ω0 from data (topic 5, 12 settings × 25 runs):** the network had the better
  success share in 2: 10 dots across the whole second, with no noise (72% against 60%) and with
  the most noise (40% against 12%). Those are the aliased layouts, where the fits lock onto the
  wrong frequency. In the other 10 settings the closed-form or ODE fit wins, often 100% against
  under 40%. The closed-form fit takes about 1 ms and the ODE fit 33 to 117 ms; the network about 6 s.
- **Burgers' equation:** finite differences on 510 cells match the network's mean error in 0.02 s
  against 62 s.

Both settings the network won had too few points to pin down the frequency, and the fits
locked onto the wrong one. Everywhere a classical tool could see the problem clearly, it was more
accurate and thousands of times faster. These are small, well-posed test problems; the usual case
made for PINNs (many dimensions, irregular geometry, mixed data and physics) was not tested.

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
- **Fixes:** the annealing weight and the causally weighted physics gradients by hand match
  PyTorch; `site/mlp.js` runs both fixes for 50 Adam steps within 1e-10 of NumPy.
- **Learned constants:** the gradients with respect to log d and log ω0 by hand match autograd to
  a relative 1e-12; 50 Adam steps of the net and both constants match a float64 PyTorch loop to
  1e-10, and `site/mlp.js` matches NumPy to 1e-10.
- **Reproducible:** retraining the 5 physics-informed networks from scratch gives the same numbers
  to the last digit.

## Quick start

```bash
uv sync
uv run pytest -q          # includes the JavaScript tests when Node is installed
uv run pinn report 1      # 5 data-only networks if not cached (about 2 s each), rebuilds docs/
uv run pinn report 2      # 5 physics-informed networks if not cached (about 6 s each)
uv run pinn report 3      # 85 more networks (17 settings × 5 seeds) if not cached, about 10 minutes
uv run pinn report 4      # 200 more networks if not cached, about 1.5 hours
uv run pinn report 5      # 325 networks learning d and ω0 if not cached, about 35 minutes
uv run pinn report 6      # 10 Burgers networks if not cached, about 13 minutes
uv run pinn report 7      # the wrap-up table from reports 4 to 6, about 10 seconds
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
| `pinn/models.py` | The network in PyTorch (1 → 32 → 32 → 32 → 1, tanh), and the same behind 256 Fourier features |
| `pinn/numpy_mlp.py` | The same network by hand in NumPy: forward pass, x′ and x″ with respect to t, backpropagation of the data and physics losses, PyTorch's Adam step |
| `pinn/burgers.py` | Burgers' equation: exact solution by Hopf–Cole quadrature, the finite-difference solver, and the PINN in the paper's setup |
| `pinn/fits.py` | The classical baselines for learning d and ω0: closed-form and ODE-solver least squares |
| `pinn/train.py` | Full-batch Adam on CPU, data-only or physics-informed; weights cached per settings and seed in `runs/` |
| `pinn/report.py`, `pinn/cli.py` | `pinn report <topic>`: charts and the numbers behind them in `docs/` |
| `site/mlp.js`, `site/worker.js` | Both losses and their gradients in JavaScript, training in a Web Worker for the live lab, tested against NumPy through Node |

- **No-data points are only scored.** Every setting is fixed in advance; nothing is tuned on the
  stretch after the last measurement.
- **No lucky seed.** Every number is over 5 seeds, with the range; the lab and charts show seed 0.
- Idea from a Neuron post ("Teach a net physics"). The setup (d = 2, ω0 = 20, 10 early points)
  follows Ben Moseley's [harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn)
  (MIT). The Burgers setup follows Raissi, Perdikaris and Karniadakis,
  [arXiv:1711.10561](https://arxiv.org/abs/1711.10561), and their code
  ([maziarraissi/PINNs](https://github.com/maziarraissi/PINNs), MIT). Code and numbers here are our own.

MIT licence.
