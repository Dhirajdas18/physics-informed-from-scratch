// Trains one net off the main thread and streams its guess while it learns. kind "data" fits the
// dots only; kind "pinn" also penalises the spring's equation at the physics points, with an
// optional published fix (phys.fix: null, "anneal" or "causal"), or with d and w0 learned from
// phys.learn = { d0, w00 } instead of given (topic 5).
import { init, grads, adamStep, forward, mulberry32, makeTrainer, makeInverseTrainer } from "./mlp.js";

const REPORT_EVERY = 500;

self.onmessage = ({ data: { runId, kind, grid, ts, xs, phys, steps, seed, lr } }) => {
  let consts = null; // learned d, w0 (phys.learn)
  const report = (step, params, done) =>
    self.postMessage({ runId, kind, step, steps, pred: forward(params, grid), done, consts });
  if (kind === "pinn") {
    const start = init(mulberry32(seed));
    const tr = phys.learn
      ? makeInverseTrainer(start, ts, xs, phys.ts, { ...phys.learn, lam: phys.lam, lr, steps })
      : makeTrainer(start, ts, xs, phys.ts, { ...phys, lr, steps });
    const learned = () => (phys.learn ? { d: tr.info.d, w0: tr.info.w0 } : null);
    while (!tr.done()) {
      tr.step();
      if (tr.info.steps % REPORT_EVERY === 0 && !tr.done()) { consts = learned(); report(tr.info.steps, tr.params, false); }
    }
    consts = learned();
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
