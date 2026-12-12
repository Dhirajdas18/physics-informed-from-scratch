// Trains one net off the main thread and streams its guess while it learns. kind "data" fits the
// dots only; kind "pinn" also penalises the spring's equation at the physics points, with an
// optional published fix (phys.fix: null, "anneal" or "causal").
import { init, grads, adamStep, forward, mulberry32, makeTrainer } from "./mlp.js";

const REPORT_EVERY = 500;

self.onmessage = ({ data: { runId, kind, grid, ts, xs, phys, steps, seed, lr } }) => {
  const report = (step, params, done) =>
    self.postMessage({ runId, kind, step, steps, pred: forward(params, grid), done });
  if (kind === "pinn") {
    const tr = makeTrainer(init(mulberry32(seed)), ts, xs, phys.ts, { ...phys, lr, steps });
    while (!tr.done()) {
      tr.step();
      if (tr.info.steps % REPORT_EVERY === 0 && !tr.done()) report(tr.info.steps, tr.params, false);
    }
    report(tr.info.steps, tr.params, true);
    return;
  }
  let params = init(mulberry32(seed));
  let state = null;
  for (let step = 1; step <= steps; step++) {
    ({ params, state } = adamStep(params, grads(params, ts, xs).grads, state, lr));
    if (step % REPORT_EVERY === 0 || step === steps) report(step, params, step === steps);
  }
};
