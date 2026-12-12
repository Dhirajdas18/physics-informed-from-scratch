import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { nearestIndex, addPoint, movePoint, noDataError, RunGate, MAX_POINTS, hitPoint, DragTracker, compareText, exactSpring, physCount, relL2NoData, failNote, learnedText } from "../site/lab-core.js";

const grid = Array.from({ length: 11 }, (_, i) => i / 10);

test("nearest_index_clamps", () => {
  assert.equal(nearestIndex(grid, 0.34), 3);
  assert.equal(nearestIndex(grid, -5), 0);
  assert.equal(nearestIndex(grid, 7), 10);
});

test("add_point_keeps_sorted_unique_and_capped", () => {
  let pts = [];
  for (const i of [5, 2, 5, 9]) pts = addPoint(pts, i);
  assert.deepEqual(pts, [2, 5, 9]);
  pts = Array.from({ length: MAX_POINTS }, (_, i) => i);
  assert.equal(addPoint(pts, 20), pts); // full: unchanged
});

test("move_point_stays_in_grid_and_never_merges", () => {
  assert.deepEqual(movePoint([2, 5], 0, 1, 11).pts, [3, 5]);
  assert.deepEqual(movePoint([2, 5], 1, 99, 11).pts, [2, 10]);
  const r = movePoint([4, 5], 0, 1, 11); // would land on 5: stays put
  assert.deepEqual(r.pts, [4, 5]);
});

test("no_data_error_after_last_point", () => {
  const x = grid.map(() => 0), pred = grid.map((_, i) => (i > 7 ? 0.3 : 9));
  assert.ok(Math.abs(noDataError(pred, x, [1, 7]) - 0.3) < 1e-12);
  assert.equal(noDataError(pred, x, [10]), null); // last point at the end: no such stretch
});

test("stale_run_ignored", () => {
  const gate = new RunGate();
  const a = gate.start();
  const b = gate.start();
  assert.equal(gate.accept({ runId: a }), false);
  assert.equal(gate.accept({ runId: b }), true);
});

test("hit_picks_nearest_dot_and_scales_with_spacing", () => {
  const xs = [100, 111, 122], ys = [50, 50, 50];
  assert.equal(hitPoint(xs, ys, 110, 50), 1); // 4th-vs-5th dot case: nearest wins, not first
  assert.equal(hitPoint(xs, ys, 105.5, 50), -1); // halfway between dots: room to add a new one
  assert.equal(hitPoint([100, 300], [50, 50], 112, 50), 0); // far apart: full 16px radius
  assert.equal(hitPoint([], [], 0, 0), -1);
});

test("drag_keeps_grab_offset_and_ignores_jitter", () => {
  const d = new DragTracker(4);
  d.start(108, 100); // grabbed 8px right of the dot's centre at x = 100
  assert.equal(d.move(110), null); // 2px of jitter: no move
  assert.equal(d.move(118), 110); // past threshold: dot centre follows, offset kept
});

test("compare_text", () => {
  assert.equal(compareText(0.6021, 0.003),
    "Mean error after your last dot: data-only net 0.602, physics-informed net 0.0030 (201× smaller).");
  assert.equal(compareText(0.01, 0.02),
    "Mean error after your last dot: data-only net 0.010, physics-informed net 0.020 (not smaller here).");
});

test("compare_text_small_and_zero_ratios", () => {
  assert.match(compareText(0.012, 0.010), /\(1\.2× smaller\)/);
  assert.match(compareText(0.5, 0), /\(far smaller\)/);
  assert.match(compareText(NaN, 0.1), /could not be measured/);
});

test("exact_spring_matches_python", () => {
  const sp = JSON.parse(readFileSync(new URL("../site/data/spring.json", import.meta.url)));
  const x = exactSpring(sp.t, sp.d, sp.w0);
  // spring.json rounds t and x to 6 decimals; |x'| <= ~20, so up to ~1e-5 from t alone
  x.forEach((v, i) => assert.ok(Math.abs(v - sp.x[i]) < 2e-5));
  assert.equal(exactSpring([0], 2, 80)[0], 1);
});

test("phys_count_follows_rule", () => {
  assert.deepEqual([20, 40, 60, 80].map(physCount), [30, 60, 90, 120]);
});

test("rel_l2_and_fail_note", () => {
  const x = [1, 1, 3, 4], pts = [0, 1];
  assert.equal(relL2NoData([1, 1, 0, 0], x, pts), 1);
  assert.equal(relL2NoData([1, 1, 3, 4], x, pts), 0);
  assert.equal(relL2NoData([0, 0], [1, 1], [1]), null); // last dot at the end: no stretch
  assert.match(failNote(1.0), /fails/);
  assert.match(failNote(1.0), /1\.00/);
  assert.equal(failNote(0.05), "");
});

test("learned_text_shows_values_or_nothing", () => {
  assert.equal(learnedText(null, 2, 20, { d0: 3, w00: 15 }), "");
  const t = learnedText({ d: 2.1612, w0: 19.857 }, 2, 20, { d0: 3, w00: 15 });
  assert.match(t, /d = 2\.16 \(true 2\)/);
  assert.match(t, /ω0 = 19\.86 \(true 20\)/);
  assert.match(t, /d = 3, ω0 = 15/);
});

