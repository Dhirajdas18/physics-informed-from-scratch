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
