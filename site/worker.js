// Trains one net off the main thread and streams its guess while it learns. kind "data" fits the
// dots only; kind "pinn" also penalises the spring's equation at the physics points.
import { init, grads, pinnGrads, adamStep, forward, mulberry32 } from "./mlp.js";

const REPORT_EVERY = 500;

self.onmessage = ({ data: { runId, kind, grid, ts, xs, phys, steps, seed, lr } }) => {
  const lossGrads = kind === "pinn"
    ? (p) => pinnGrads(p, ts, xs, phys.ts, phys.d, phys.w0, phys.lam).grads
    : (p) => grads(p, ts, xs).grads;
  let params = init(mulberry32(seed));
  let state = null;
  for (let step = 1; step <= steps; step++) {
    ({ params, state } = adamStep(params, lossGrads(params), state, lr));
    if (step % REPORT_EVERY === 0 || step === steps) {
      self.postMessage({ runId, kind, step, steps, pred: forward(params, grid), done: step === steps });
    }
  }
};
