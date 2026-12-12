// Pure helpers behind the lab page (no DOM), so they can be tested in Node.
// Points are indices into the 500-point time grid; each sits on the true motion.

export const MAX_POINTS = 10;

export function nearestIndex(grid, t) {
  const step = grid[1] - grid[0];
  return Math.min(grid.length - 1, Math.max(0, Math.round((t - grid[0]) / step)));
}

export function addPoint(pts, i) {
  if (pts.includes(i) || pts.length >= MAX_POINTS) return pts;
  return [...pts, i].sort((a, b) => a - b);
}

// Move point k by `by` grid steps; never onto another point, never off the grid.
// Returns the new sorted list and the moved point's new position in it.
export function movePoint(pts, k, by, n) {
  const target = Math.min(n - 1, Math.max(0, pts[k] + by));
  if (pts.includes(target) && target !== pts[k]) return { pts, k };
  const next = pts.map((p, j) => (j === k ? target : p)).sort((a, b) => a - b);
  return { pts: next, k: next.indexOf(target) };
}

// Mean |pred - x| over grid points after the last measurement; null if there are none.
export function noDataError(pred, x, pts) {
  const last = Math.max(...pts);
  let sum = 0, n = 0;
  for (let i = last + 1; i < x.length; i++) { sum += Math.abs(pred[i] - x[i]); n++; }
  return n ? sum / n : null;
}

// Only the latest training run may draw: older runs' messages are dropped.
export class RunGate {
  #current = 0;
  start() { return ++this.#current; }
  accept(msg) { return msg.runId === this.#current; }
}

// Index of the dot nearest to (px, py) within the hit radius, else -1. The radius shrinks to
// under half the gap to the closest neighbour, so crowded dots on phones stay tappable apart.
export function hitPoint(xs, ys, px, py, radius = 16) {
  let best = -1, bestD = Infinity;
  xs.forEach((x, k) => {
    const gaps = [xs[k - 1], xs[k + 1]].filter((v) => v !== undefined).map((v) => Math.abs(v - x));
    const r = Math.min(radius, ...gaps.map((g) => g * 0.45));
    const dist = Math.hypot(x - px, ys[k] - py);
    if (dist < r && dist < bestD) { best = k; bestD = dist; }
  });
  return best;
}

// Drag in screen x: keeps where in the dot it was grabbed, and ignores jitter below `threshold`
// px (a tap on a phone fires small pointermoves). move() returns the dot's new centre x or null.
export class DragTracker {
  constructor(threshold = 4) { this.threshold = threshold; }
  start(pointerX, dotX) { this.x0 = pointerX; this.offset = dotX - pointerX; this.moving = false; }
  move(pointerX) {
    if (!this.moving && Math.abs(pointerX - this.x0) < this.threshold) return null;
    this.moving = true;
    return pointerX + this.offset;
  }
}

const fmt = (v) => (v >= 0.01 ? v.toFixed(3) : v.toPrecision(2));

// Readout once both nets are trained: each net's error after the last dot, and the ratio.
export function compareText(errData, errPinn) {
  if (!Number.isFinite(errData) || !Number.isFinite(errPinn)) return "The error after your last dot could not be measured.";
  const ratio = errData / errPinn;
  const how = errPinn >= errData ? "not smaller here"
    : errPinn === 0 ? "far smaller"
      : `${ratio < 10 ? ratio.toFixed(1) : Math.round(ratio).toLocaleString("en")}× smaller`;
  return `Mean error after your last dot: data-only net ${fmt(errData)}, physics-informed net ${fmt(errPinn)} (${how}).`;
}

// The spring's exact motion (underdamped, x(0) = 1, x'(0) = 0), same formula as src/pinn/spring.py.
export function exactSpring(ts, d, w0) {
  const w = Math.sqrt(w0 * w0 - d * d);
  return ts.map((t) => Math.exp(-d * t) * (Math.cos(w * t) + (d / w) * Math.sin(w * t)));
}

// Physics points on [0, 1] at the default density per oscillation: 30 at w0 = 20.
export const physCount = (w0) => Math.round((30 * w0) / 20);

// Error size ÷ motion size after the last dot (relative L2), the project's failure measure.
export function relL2NoData(pred, x, pts) {
  const last = Math.max(...pts);
  let e = 0, n = 0;
  for (let i = last + 1; i < x.length; i++) { e += (pred[i] - x[i]) ** 2; n += x[i] ** 2; }
  return last + 1 < x.length ? Math.sqrt(e / n) : null;
}

export const FAIL_REL_L2 = 0.3;

// Extra readout sentence when the physics-informed net fails by the project's rule.
export function failNote(rel) {
  return rel > FAIL_REL_L2
    ? ` But its error is ${rel.toFixed(2)} times the size of the motion there, so it fails by this project's rule (above ${FAIL_REL_L2}).`
    : "";
}

// Readout line for the learned spring constants (topic 5); "" when they were given, not learned.
export function learnedText(c, trueD, trueW0, start) {
  return c
    ? ` Learned from your dots: d = ${c.d.toFixed(2)} (true ${trueD}), ω0 = ${c.w0.toFixed(2)} (true ${trueW0}),`
      + ` starting from d = ${start.d0}, ω0 = ${start.w00}.`
    : "";
}

