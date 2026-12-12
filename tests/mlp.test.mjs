import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { init, forward, grads, adamStep, mulberry32, fromJSON, pinnGrads, makeTrainer, causalWeights, makeInverseTrainer } from "../site/mlp.js";

const fx = JSON.parse(readFileSync(new URL("./fixtures/mlp_adam50.json", import.meta.url)));

const maxDiff = (a, b) => {
  let m = 0;
  a.forEach((layer, i) => {
    layer.W.forEach((v, j) => (m = Math.max(m, Math.abs(v - b[i].W[j]))));
    layer.b.forEach((v, j) => (m = Math.max(m, Math.abs(v - b[i].b[j]))));
  });
  return m;
};

test("matches_numpy", () => {
  let params = fromJSON(fx.init);
  assert.ok(Math.abs(grads(params, fx.t, fx.x).loss - fx.loss0) < 1e-14);
  let state = null;
  for (let k = 0; k < fx.steps; k++) {
    ({ params, state } = adamStep(params, grads(params, fx.t, fx.x).grads, state, fx.lr));
  }
  assert.ok(maxDiff(params, fromJSON(fx.final)) < 1e-12);
});

test("init_follows_torch_rule", () => {
  const params = init(mulberry32(1));
  assert.deepEqual(params.map((p) => [p.out, p.in]), [[32, 1], [32, 32], [32, 32], [1, 32]]);
  for (const p of params) {
    const bound = 1 / Math.sqrt(p.in);
    for (const v of [...p.W, ...p.b]) assert.ok(Math.abs(v) <= bound);
  }
  assert.deepEqual(init(mulberry32(1))[0].W, params[0].W); // same seed, same net
});

test("duplicate_and_single_points", () => {
  for (const ts of [[0.2], Array(10).fill(0.2)]) {
    let params = init(mulberry32(3));
    let state = null;
    const xs = ts.map(() => 0.5);
    for (let k = 0; k < 500; k++) {
      ({ params, state } = adamStep(params, grads(params, ts, xs).grads, state, 1e-3));
    }
    const { loss } = grads(params, ts, xs);
    assert.ok(Number.isFinite(loss) && loss < 1e-3);
    assert.ok(forward(params, [0, 0.5, 1]).every(Number.isFinite));
  }
});

test("pinn_matches_numpy", () => {
  const px = JSON.parse(readFileSync(new URL("./fixtures/pinn_adam50.json", import.meta.url)));
  const step = (params) => pinnGrads(params, px.t, px.x, px.t_phys, px.d, px.w0, px.lam);
  let params = fromJSON(px.init);
  const first = step(params);
  assert.ok(Math.abs(first.loss - px.loss0) / px.loss0 < 1e-12);
  assert.ok(Math.abs(first.physics - px.physics0) / px.physics0 < 1e-12);
  let state = null;
  for (let k = 0; k < px.steps; k++) ({ params, state } = adamStep(params, step(params).grads, state, px.lr));
  assert.ok(maxDiff(params, fromJSON(px.final)) < 1e-12);
});

test("fixes_match_numpy", () => {
  const fx2 = JSON.parse(readFileSync(new URL("./fixtures/fix_adam50.json", import.meta.url)));
  for (const fix of ["anneal", "causal"]) {
    const f = fx2[fix];
    const tr = makeTrainer(fromJSON(fx2.init), fx2.t, fx2.x, fx2.t_phys, { ...f.settings, fix, steps: f.budget });
    while (!tr.done()) tr.step();
    assert.equal(tr.info.steps, f.info.steps);
    assert.equal(tr.info.stage, f.info.stage);
    assert.ok(Math.abs(tr.info.lamD - f.info.lam_d) / f.info.lam_d < 1e-10, fix);
    assert.ok(maxDiff(tr.params, fromJSON(f.final)) < 1e-10, fix);
  }
});

test("causal_weights_by_hand", () => {
  const w = causalWeights([1, 2, 3, 4], 0.5);
  [0, 1, 3, 6].forEach((c, i) => assert.ok(Math.abs(w[i] - Math.exp(-0.5 * c)) < 1e-15));
});

test("inverse_matches_numpy", () => {
  const f = JSON.parse(readFileSync(new URL("./fixtures/inverse_adam50.json", import.meta.url)));
  const tr = makeInverseTrainer(fromJSON(f.init), f.t, f.x, f.t_phys, { d0: f.d0, w00: f.w00, lam: f.lam, lr: 1e-3, steps: f.steps });
  while (!tr.done()) tr.step();
  assert.equal(tr.info.steps, f.steps);
  assert.ok(Math.abs(tr.info.d - f.d) / f.d < 1e-10);
  assert.ok(Math.abs(tr.info.w0 - f.w0) / f.w0 < 1e-10);
  assert.ok(maxDiff(tr.params, fromJSON(f.final)) < 1e-10);
});
