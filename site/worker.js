// Trains one data-only net off the main thread and streams its guess while it learns.
import { init, grads, adamStep, forward, mulberry32 } from "./mlp.js";

const REPORT_EVERY = 500;

self.onmessage = ({ data: { runId, grid, ts, xs, steps, seed, lr } }) => {
  let params = init(mulberry32(seed));
  let state = null;
  for (let step = 1; step <= steps; step++) {
    ({ params, state } = adamStep(params, grads(params, ts, xs).grads, state, lr));
    if (step % REPORT_EVERY === 0 || step === steps) {
      self.postMessage({ runId, step, steps, pred: forward(params, grid), done: step === steps });
    }
  }
};
