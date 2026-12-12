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
