// The tanh network in plain JavaScript (float64): forward pass, backpropagation of the data
// loss, and Adam. A line-by-line port of src/pinn/numpy_mlp.py; tests/mlp.test.mjs checks it
// against NumPy.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// PyTorch's default for nn.Linear: weights and biases uniform in ±1/sqrt(fan_in).
export function init(rng, width = 32, depth = 3) {
  const sizes = [1, ...Array(depth).fill(width), 1];
  const params = [];
  for (let l = 0; l + 1 < sizes.length; l++) {
    const fanIn = sizes[l], out = sizes[l + 1], bound = 1 / Math.sqrt(fanIn);
    const draw = (n) => Float64Array.from({ length: n }, () => (2 * rng() - 1) * bound);
    params.push({ in: fanIn, out, W: draw(out * fanIn), b: draw(out) });
  }
  return params;
}

export function fromJSON(layers) {
  return layers.map(({ W, b }) => ({
    in: W[0].length, out: W.length, W: Float64Array.from(W.flat()), b: Float64Array.from(b),
  }));
}

// Activations of every layer for one input t (acts[0] = [t], last = [x]).
function run(params, t) {
  const acts = [Float64Array.of(t)];
  params.forEach((p, l) => {
    const h = acts[l], z = new Float64Array(p.out);
    for (let o = 0; o < p.out; o++) {
      let s = p.b[o];
      for (let i = 0; i < p.in; i++) s += p.W[o * p.in + i] * h[i];
      z[o] = l === params.length - 1 ? s : Math.tanh(s);
    }
    acts.push(z);
  });
  return acts;
}

export const forward = (params, ts) => ts.map((t) => run(params, t).at(-1)[0]);

// Mean squared error on (ts, xs) and its gradient for every W and b.
export function grads(params, ts, xs) {
  const g = params.map((p) => ({ W: new Float64Array(p.W.length), b: new Float64Array(p.out) }));
  let loss = 0;
  ts.forEach((t, n) => {
    const acts = run(params, t);
    const err = acts.at(-1)[0] - xs[n];
    loss += err * err;
    let delta = Float64Array.of((2 * err) / ts.length); // dL/d(layer output)
    for (let l = params.length - 1; l >= 0; l--) {
      const p = params[l], h = acts[l];
      for (let o = 0; o < p.out; o++) {
        g[l].b[o] += delta[o];
        for (let i = 0; i < p.in; i++) g[l].W[o * p.in + i] += delta[o] * h[i];
      }
      if (l > 0) {
        const below = new Float64Array(p.in);
        for (let i = 0; i < p.in; i++) {
          let s = 0;
          for (let o = 0; o < p.out; o++) s += delta[o] * p.W[o * p.in + i];
          below[i] = s * (1 - h[i] * h[i]); // h = tanh(z): tanh' = 1 - tanh^2
        }
        delta = below;
      }
    }
  });
  return { loss: loss / ts.length, grads: g };
}

// One Adam step with PyTorch's defaults and bias correction; state = null starts fresh.
export function adamStep(params, g, state, lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
  const zeros = () => params.map((p) => ({ W: new Float64Array(p.W.length), b: new Float64Array(p.out) }));
  const s = state ?? { step: 0, m: zeros(), v: zeros() };
  const k = s.step + 1, c1 = 1 - b1 ** k, c2 = Math.sqrt(1 - b2 ** k);
  const next = params.map((p, l) => {
    const q = { in: p.in, out: p.out, W: new Float64Array(p.W.length), b: new Float64Array(p.out) };
    for (const key of ["W", "b"]) {
      const m = s.m[l][key], v = s.v[l][key], gr = g[l][key];
      for (let j = 0; j < p[key].length; j++) {
        m[j] = b1 * m[j] + (1 - b1) * gr[j];
        v[j] = b2 * v[j] + (1 - b2) * gr[j] * gr[j];
        q[key][j] = p[key][j] - ((lr / c1) * m[j]) / (Math.sqrt(v[j]) / c2 + eps);
      }
    }
    return q;
  });
  return { params: next, state: { step: k, m: s.m, v: s.v } };
}

// x, dx/dt, d2x/dt2 at one t, carried forward layer by layer (port of numpy_mlp.derivs).
// Each cache entry: the layer's input (h, h', h'') and, for tanh layers, (a, z', z'').
function runDerivs(params, t) {
  let h = Float64Array.of(t), h1 = Float64Array.of(1), h2 = Float64Array.of(0);
  const cache = [];
  params.forEach((p, l) => {
    const z = new Float64Array(p.out), z1 = new Float64Array(p.out), z2 = new Float64Array(p.out);
    for (let o = 0; o < p.out; o++) {
      let s = p.b[o], s1 = 0, s2 = 0;
      for (let i = 0; i < p.in; i++) {
        const w = p.W[o * p.in + i];
        s += w * h[i]; s1 += w * h1[i]; s2 += w * h2[i];
      }
      z[o] = s; z1[o] = s1; z2[o] = s2;
    }
    if (l === params.length - 1) {
      cache.push({ h, h1, h2, act: null });
      h = z; h1 = z1; h2 = z2;
      return;
    }
    const a = z.map(Math.tanh), a1 = new Float64Array(p.out), a2 = new Float64Array(p.out);
    for (let o = 0; o < p.out; o++) {
      const s = 1 - a[o] * a[o];
      a1[o] = s * z1[o];
      a2[o] = s * z2[o] - 2 * a[o] * s * z1[o] * z1[o];
    }
    cache.push({ h, h1, h2, act: { a, z1, z2 } });
    h = a; h1 = a1; h2 = a2;
  });
  return { x: h[0], x1: h1[0], x2: h2[0], cache };
}

// Mean (weighted) squared spring residual r = x'' + 2d x' + w0^2 x over ts, added into g
// scaled by `scale`. weights: optional per-point constants (causal training).
function addPhysics(params, ts, d, w0, g, scale, weights = null) {
  let loss = 0;
  for (let n = 0; n < ts.length; n++) {
    const { x, x1, x2, cache } = runDerivs(params, ts[n]);
    const r = x2 + 2 * d * x1 + w0 * w0 * x, wn = weights ? weights[n] : 1;
    loss += wn * r * r;
    const gr = (scale * 2 * wn * r) / ts.length;
    let ga = Float64Array.of(w0 * w0 * gr), ga1 = Float64Array.of(2 * d * gr), ga2 = Float64Array.of(gr);
    for (let l = params.length - 1; l >= 0; l--) {
      const p = params[l], { h, h1, h2, act } = cache[l];
      if (act) { // undo tanh: adjoints of (a, a', a'') -> adjoints of (z, z', z'')
        const { a, z1, z2 } = act;
        for (let o = 0; o < p.out; o++) {
          const s = 1 - a[o] * a[o], u = a[o] * s * z1[o];
          const gz = ga[o] * s - 2 * ga1[o] * u
            + ga2[o] * (-2 * a[o] * s * z2[o] - 2 * s * (1 - 3 * a[o] * a[o]) * z1[o] * z1[o]);
          ga1[o] = ga1[o] * s - 4 * ga2[o] * u;
          ga2[o] = ga2[o] * s;
          ga[o] = gz;
        }
      }
      for (let o = 0; o < p.out; o++) {
        g[l].b[o] += ga[o];
        for (let i = 0; i < p.in; i++) {
          g[l].W[o * p.in + i] += ga[o] * h[i] + ga1[o] * h1[i] + ga2[o] * h2[i];
        }
      }
      if (l > 0) {
        const b0 = new Float64Array(p.in), b1 = new Float64Array(p.in), b2 = new Float64Array(p.in);
        for (let i = 0; i < p.in; i++) {
          let s0 = 0, s1 = 0, s2 = 0;
          for (let o = 0; o < p.out; o++) {
            const w = p.W[o * p.in + i];
            s0 += ga[o] * w; s1 += ga1[o] * w; s2 += ga2[o] * w;
          }
          b0[i] = s0; b1[i] = s1; b2[i] = s2;
        }
        ga = b0; ga1 = b1; ga2 = b2;
      }
    }
  }
  return loss / ts.length;
}

// The post's loss: data MSE + lam * mean residual^2 (port of numpy_mlp.pinn_grads).
export function pinnGrads(params, ts, xs, tsPhys, d, w0, lam) {
  const { loss: data, grads: g } = grads(params, ts, xs);
  const physics = addPhysics(params, tsPhys, d, w0, g, lam);
  return { loss: data + lam * physics, data, physics, grads: g };
}

const zerosLike = (params) => params.map((p) => ({ W: new Float64Array(p.W.length), b: new Float64Array(p.out) }));

// Squared residual at each t (forward only).
export function residualSquares(params, ts, d, w0) {
  return ts.map((t) => {
    const { x, x1, x2 } = runDerivs(params, t);
    const r = x2 + 2 * d * x1 + w0 * w0 * x;
    return r * r;
  });
}

// Learning-rate annealing weight (Wang, Teng, Perdikaris 2020, Eq. 40): max|grad L_r| / mean|grad L_d|.
export function annealWeight(gR, gD) {
  let mx = 0, sum = 0, n = 0;
  for (const l of gR) for (const k of ["W", "b"]) for (const v of l[k]) mx = Math.max(mx, Math.abs(v));
  for (const l of gD) for (const k of ["W", "b"]) for (const v of l[k]) { sum += Math.abs(v); n++; }
  return mx / (sum / n);
}

// Causal weights (Wang, Sankaran, Perdikaris 2022, Eq. 3.5): exp(-eps * sum_{k<i} r_k^2).
export function causalWeights(r2, eps) {
  let acc = 0;
  return r2.map((v) => { const w = Math.exp(-eps * acc); acc += v; return w; });
}

const mix = (ga, ka, gb, kb) => ga.map((l, i) => ({
  W: l.W.map((v, j) => ka * v + kb * gb[i].W[j]), b: l.b.map((v, j) => ka * v + kb * gb[i].b[j]),
}));

// Physics-informed training with an optional fix, step for step like numpy_mlp.fit.
// s: { d, w0, lam, lr, fix: null | "anneal" | "causal", alpha, every, eps, delta, steps (budget) }.
export function makeTrainer(params, ts, xs, tsPhys, s) {
  let state = null, lamD = 1, stage = 0, stageSteps = 0, step = 0;
  const perStage = s.fix === "causal" ? Math.floor(s.steps / s.eps.length) : 0;
  return {
    get params() { return params; },
    get info() { return { steps: step, lamD, stage }; },
    done: () => step >= s.steps || (s.fix === "causal" && stage === s.eps.length),
    step() {
      const gd = grads(params, ts, xs).grads;
      let g, w = null;
      if (s.fix === "causal") {
        w = causalWeights(residualSquares(params, tsPhys, s.d, s.w0), s.eps[stage]);
        const gp = zerosLike(params);
        addPhysics(params, tsPhys, s.d, s.w0, gp, 1, w);
        g = mix(gd, 1, gp, s.lam);
      } else {
        const gp = zerosLike(params);
        addPhysics(params, tsPhys, s.d, s.w0, gp, 1);
        if (s.fix === "anneal") {
          if (step % s.every === 0) lamD = (1 - s.alpha) * lamD + s.alpha * annealWeight(gp, gd);
          g = mix(gd, lamD, gp, 1);
        } else g = mix(gd, 1, gp, s.lam);
      }
      ({ params, state } = adamStep(params, g, state, s.lr));
      step++;
      if (s.fix === "causal") {
        stageSteps++;
        if (Math.min(...w) > s.delta || stageSteps >= perStage) { stage++; stageSteps = 0; }
      }
    },
  };
}

// Topic 5: gradient of mean r^2 w.r.t. a = log d and b = log w0 (port of numpy_mlp.constant_grads).
export function constantGrads(params, ts, d, w0) {
  let ga = 0, gb = 0;
  for (const t of ts) {
    const { x, x1, x2 } = runDerivs(params, t);
    const r = x2 + 2 * d * x1 + w0 * w0 * x;
    ga += 4 * d * r * x1;
    gb += 4 * w0 * w0 * r * x;
  }
  return [ga / ts.length, gb / ts.length];
}

// d and w0 unknown: Adam on the net and on (log d, log w0), kept as one extra 1x1 "layer" so the
// same adamStep updates them in the same order as numpy_mlp.inverse_fit.
export function makeInverseTrainer(params, ts, xs, tsPhys, s) {
  let p = params, state = null, steps = 0;
  let k = { in: 1, out: 1, W: Float64Array.of(Math.log(s.d0)), b: Float64Array.of(Math.log(s.w00)) };
  const info = { steps: 0, d: s.d0, w0: s.w00 };
  return {
    step() {
      const d = Math.exp(k.W[0]), w0 = Math.exp(k.b[0]);
      const { grads: g } = pinnGrads(p, ts, xs, tsPhys, d, w0, s.lam);
      const [ga, gb] = constantGrads(p, tsPhys, d, w0);
      const gk = { W: Float64Array.of(s.lam * ga), b: Float64Array.of(s.lam * gb) };
      const out = adamStep([...p, k], [...g, gk], state, s.lr);
      state = out.state;
      p = out.params.slice(0, -1);
      k = out.params.at(-1);
      steps += 1;
      Object.assign(info, { steps, d: Math.exp(k.W[0]), w0: Math.exp(k.b[0]) });
    },
    done: () => steps >= s.steps,
    get params() { return p; },
    info,
  };
}
