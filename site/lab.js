import { nearestIndex, addPoint, movePoint, noDataError, RunGate, MAX_POINTS, hitPoint, DragTracker, compareText, exactSpring, physCount, relL2NoData, failNote, learnedText } from "./lab-core.js";

// timing spike (Node, this Mac): 20,000 steps take ~1.6 s data-only and ~7.4 s physics-informed
const STEPS = 20000;
const LR = 1e-3;
const COLORS = { truth: "#a3a29c", net: "#eb6834", pinn: "#2a78d6", dot: "#0b0b0b", shade: "rgba(223,230,236,0.6)",
  grid: "#e6e5e1", text: "#52514e", ring: "#2a78d6" };

const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");
const trainBtn = document.getElementById("train");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");

let spring;
try {
  const res = await fetch("data/spring.json");
  if (!res.ok) throw new Error(res.status);
  spring = await res.json();
} catch {
  statusEl.textContent = "Could not load the spring data. Reload the page to try again.";
  throw new Error("spring.json failed to load");
}
const grid = spring.t;
// Start from the radios as the browser shows them (reloads can restore a non-default choice).
let w0 = Number(document.querySelector('input[name="w0"]:checked')?.value ?? spring.w0);
let lam = Number(document.querySelector('input[name="lam"]:checked')?.value ?? 1e-4);
let fix = document.querySelector('input[name="fix"]:checked')?.value ?? "none";
let learn = document.querySelector('input[name="consts"]:checked')?.value === "learn";
const LEARN_START = { d0: 3, w00: 15 }; // README topic 5: one of the five declared starts
// Settings from the papers (README, topic 4): annealing alpha 0.9 every 10 steps; causal epsilon
// schedule 1e-2 to 1e2, next one when the smallest weight passes 0.99.
const FIX_SETTINGS = { anneal: { alpha: 0.9, every: 10 }, causal: { eps: [1e-2, 1e-1, 1, 10, 100], delta: 0.99 } };
let truth = exactSpring(grid, spring.d, w0);
let pts = [...spring.default_idx];
let picked = -1;
const spaced = (n) => Array.from({ length: n }, (_, k) => k / (n - 1));
let physTs = spaced(physCount(w0));
let preds = {};
let seed = 0;
let workers = [];
const gate = new RunGate();

const pad = { l: 44, r: 12, t: 12, b: 32 };
const Y = [-1.1, 1.1];
const toX = (t) => pad.l + t * (canvas.clientWidth - pad.l - pad.r);
const toY = (x) => pad.t + ((Y[1] - x) / (Y[1] - Y[0])) * (canvas.clientHeight - pad.t - pad.b);
const fromX = (px) => (px - pad.l) / (canvas.clientWidth - pad.l - pad.r);

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px Instrument Sans, system-ui, sans-serif";
  if (pts.length) {
    const x0 = toX(grid[Math.max(...pts)]);
    ctx.fillStyle = COLORS.shade;
    ctx.fillRect(x0, pad.t, toX(1) - x0, h - pad.t - pad.b);
    if (toX(1) - x0 > 70) {
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = "center";
      ctx.fillText("no data here", (x0 + toX(1)) / 2, h - pad.b - 20);
    }
  }
  ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1; ctx.fillStyle = COLORS.text;
  for (const v of [-1, -0.5, 0, 0.5, 1]) {
    ctx.beginPath(); ctx.moveTo(pad.l, toY(v)); ctx.lineTo(w - pad.r, toY(v)); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(v.toFixed(1), pad.l - 6, toY(v) + 4);
  }
  ctx.textAlign = "center";
  for (const v of [0, 0.2, 0.4, 0.6, 0.8, 1]) ctx.fillText(v.toFixed(1), toX(v), h - pad.b + 18);
  const line = (ys, color, width, dash) => {
    ctx.beginPath();
    ys.forEach((y, i) => (i ? ctx.lineTo(toX(grid[i]), toY(y)) : ctx.moveTo(toX(grid[i]), toY(y))));
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.lineCap = "round";
    ctx.stroke(); ctx.setLineDash([]);
  };
  ctx.strokeStyle = COLORS.dot; ctx.lineWidth = 1.5; // physics points: ticks on the time axis
  for (const t of physTs) {
    ctx.beginPath(); ctx.moveTo(toX(t), h - pad.b); ctx.lineTo(toX(t), h - pad.b - 7); ctx.stroke();
  }
  line(truth, COLORS.truth, 5, []);
  const clip = (ys) => ys.map((v) => Math.max(-5, Math.min(5, v)));
  if (preds.data) line(clip(preds.data.pred), COLORS.net, 2, [7, 5]);
  if (preds.pinn) line(clip(preds.pinn.pred), COLORS.pinn, 2, []);
  pts.forEach((i, k) => {
    ctx.beginPath(); ctx.arc(toX(grid[i]), toY(truth[i]), 5, 0, 2 * Math.PI);
    ctx.fillStyle = COLORS.dot; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
    if (k === picked) {
      ctx.beginPath(); ctx.arc(toX(grid[i]), toY(truth[i]), 10, 0, 2 * Math.PI);
      ctx.strokeStyle = COLORS.ring; ctx.lineWidth = 2; ctx.stroke();
    }
  });
}

function changed(msg) {
  stopWorkers(); gate.start(); // drop any run still going
  preds = {};
  trainBtn.disabled = pts.length === 0;
  statusEl.textContent = pts.length ? `${pts.length} of ${MAX_POINTS} dots` : "Place at least 1 dot to train.";
  resultEl.textContent = msg ?? "";
  draw();
}

function stopWorkers() {
  workers.forEach((w) => w.terminate());
  workers = [];
}

const progressText = () => ["data", "pinn"].map((k) => {
  const name = k === "data" ? "data-only" : "physics-informed";
  const p = preds[k];
  return p?.done ? `${name} done` : `${name} step ${(p?.step ?? 0).toLocaleString("en")} of up to ${STEPS.toLocaleString("en")}`;
}).join(", ");

// Both nets start from the same random weights (same seed); only the loss differs.
function train() {
  stopWorkers();
  const runId = gate.start();
  const runSeed = seed++;
  preds = {};
  trainBtn.disabled = true;
  statusEl.textContent = "Training…";
  resultEl.textContent = "";
  const ts = pts.map((i) => grid[i]), xs = pts.map((i) => truth[i]);
  for (const kind of ["data", "pinn"]) {
    const w = new Worker("worker.js", { type: "module" });
    w.onmessage = ({ data }) => {
      if (!gate.accept(data)) return;
      preds[data.kind] = data;
      const done = preds.data?.done && preds.pinn?.done;
      statusEl.textContent = done ? `${pts.length} of ${MAX_POINTS} dots` : `Training… ${progressText()}`;
      if (done) {
        stopWorkers();
        trainBtn.disabled = false;
        trainBtn.textContent = "Train again (new random start)";
        const errData = noDataError(preds.data.pred, truth, pts);
        resultEl.textContent = errData === null
          ? `Trained (start ${runSeed}). Your last dot is at the end, so there is no stretch without data.`
            + learnedText(preds.pinn.consts, spring.d, w0, LEARN_START)
          : `Trained (start ${runSeed}). ${compareText(errData, noDataError(preds.pinn.pred, truth, pts))}`
            + failNote(relL2NoData(preds.pinn.pred, truth, pts))
            + learnedText(preds.pinn.consts, spring.d, w0, LEARN_START);
      }
      draw();
    };
    w.postMessage({ runId, kind, grid, ts, xs, steps: STEPS, seed: runSeed, lr: LR,
      phys: { ts: physTs, d: spring.d, w0, lam, learn: learn ? LEARN_START : null,
        fix: fix === "none" || learn ? null : fix, ...(FIX_SETTINGS[fix] ?? {}) } });
    workers.push(w);
  }
}

// Pointer: tap near a dot picks and drags it; tap elsewhere adds a dot at that time.
let dragging = false;
const drag = new DragTracker(4);
canvas.addEventListener("pointerdown", (e) => {
  const r = canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  const hit = hitPoint(pts.map((i) => toX(grid[i])), pts.map((i) => toY(truth[i])), px, py);
  if (hit >= 0) {
    picked = hit; dragging = true; drag.start(px, toX(grid[pts[hit]]));
    canvas.setPointerCapture(e.pointerId); draw(); return;
  }
  if (pts.length >= MAX_POINTS) { statusEl.textContent = `${MAX_POINTS} dots is the most. Drag one, or remove one first.`; return; }
  const i = nearestIndex(grid, fromX(px));
  pts = addPoint(pts, i); picked = pts.indexOf(i);
  changed();
});
canvas.addEventListener("pointermove", (e) => {
  if (!dragging || picked < 0) return;
  const r = canvas.getBoundingClientRect();
  const dotX = drag.move(e.clientX - r.left);
  if (dotX === null) return;
  const target = nearestIndex(grid, fromX(dotX));
  if (target === pts[picked]) return;
  ({ pts, k: picked } = movePoint(pts, picked, target - pts[picked], grid.length));
  changed();
});
const endDrag = () => { dragging = false; };
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);

canvas.addEventListener("keydown", (e) => {
  if (e.key === "ArrowUp" || e.key === "ArrowDown") {
    if (!pts.length) return;
    picked = (Math.max(picked, 0) + (e.key === "ArrowDown" ? 1 : pts.length - 1)) % pts.length;
    resultEl.textContent = `Dot ${picked + 1} of ${pts.length} picked, at time ${grid[pts[picked]].toFixed(3)}.`;
    draw();
  } else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && picked >= 0) {
    const by = (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1);
    ({ pts, k: picked } = movePoint(pts, picked, by, grid.length));
    changed(`Dot ${picked + 1} at time ${grid[pts[picked]].toFixed(3)}.`);
  } else if ((e.key === "Delete" || e.key === "Backspace") && picked >= 0) {
    pts = pts.filter((_, k) => k !== picked);
    picked = Math.min(picked, pts.length - 1);
    changed(`Dot removed. ${pts.length} left.`);
  } else if (e.key === "a" || e.key === "A") {
    if (pts.length >= MAX_POINTS) { resultEl.textContent = `${MAX_POINTS} dots is the most.`; return; }
    const edges = [-1, ...pts, grid.length];
    let best = 0;
    for (let k = 1; k < edges.length; k++) if (edges[k] - edges[k - 1] > edges[best + 1] - edges[best]) best = k - 1;
    const i = Math.floor((edges[best] + edges[best + 1]) / 2);
    pts = addPoint(pts, Math.max(0, i)); picked = pts.indexOf(Math.max(0, i));
    changed(`Dot added at time ${grid[pts[picked]].toFixed(3)}.`);
  } else return;
  e.preventDefault();
});

trainBtn.addEventListener("click", train);
for (const input of document.querySelectorAll('input[name="w0"]')) {
  input.addEventListener("change", () => {
    w0 = Number(input.value);
    truth = exactSpring(grid, spring.d, w0);
    physTs = spaced(physCount(w0));
    changed(`Stiffness ω0 = ${w0}: ${physTs.length} physics points. Your dots keep their times.`);
  });
}
for (const input of document.querySelectorAll('input[name="consts"]')) {
  input.addEventListener("change", () => {
    learn = input.value === "learn";
    changed(learn ? "d and ω0 hidden: the physics-informed net learns them (no fix is used)." : "d and ω0 given to the net.");
  });
}
for (const input of document.querySelectorAll('input[name="fix"]')) {
  input.addEventListener("change", () => { fix = input.value; changed(`Fix: ${input.parentElement.textContent.trim()}.`); });
}
for (const input of document.querySelectorAll('input[name="lam"]')) {
  input.addEventListener("change", () => { lam = Number(input.value); changed(`Physics weight λ = ${input.value}.`); });
}
document.getElementById("reset").addEventListener("click", () => {
  pts = [...spring.default_idx]; picked = -1; changed("Back to the 10 early dots.");
});
new ResizeObserver(draw).observe(canvas);
document.getElementById("reset").disabled = false;
changed(); // enables Train once there are dots
