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
