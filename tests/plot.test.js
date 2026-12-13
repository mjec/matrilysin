// Unit tests for the pure logic in ../src/matrilysin/plot.js, the interactive
// page's script.
// Run: node --test tests/plot.test.js
// (test_plot_js.py runs this from the usual unittest command.)
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const C = require("../src/matrilysin/plot.js");

/** @param {number} got @param {number} want @param {number} [eps] */
const near = (got, want, eps = 1e-9) => {
  assert.ok(Math.abs(got - want) <= eps, `${got} is not within ${eps} of ${want}`);
};

test("decodeScores turns base64 bytes into 0..1 floats", () => {
  const ys = C.decodeScores(Buffer.from([0, 255, 51]).toString("base64"));
  assert.equal(ys.length, 3);
  near(ys[0], 0);
  near(ys[1], 1);
  near(ys[2], 0.2, 1e-6);
});

test("reduceMax keeps the max of each pixel's span, so a narrow peak survives", () => {
  const ys = Float32Array.from([0, 1, 0, 0.5]);
  assert.deepEqual([...C.reduceMax(ys, 1, 0, 4, 2)], [1, 0.5]);
  const many = new Float32Array(1000);
  many[517] = 1;
  const px = C.reduceMax(many, 1, 0, 1000, 10);
  assert.equal(px[5], 1);
  assert.equal(Math.max(...px), 1);
});

test("reduceMax with more pixels than buckets repeats each bucket", () => {
  const ys = Float32Array.from([0, 1]);
  assert.deepEqual([...C.reduceMax(ys, 1, 0, 2, 4)], [0, 0, 1, 1]);
});

test("reduceMax is NaN past the end of the data", () => {
  const px = C.reduceMax(Float32Array.from([0.5, 0.5]), 1, 0, 4, 4);
  assert.equal(px[1], 0.5);
  assert.ok(Number.isNaN(px[3]));
});

test("findPeaks keeps the strongest peak in each spacing window, in time order", () => {
  const ys = new Float32Array(100);
  ys[10] = 0.9;
  ys[11] = 0.95;
  ys[12] = 0.9; // one bumper and its beat-shifted echoes
  ys[60] = 0.85;
  ys[80] = 0.5; // below thresh
  const peaks = C.findPeaks(ys, 1, 0.8, 10);
  assert.deepEqual(
    peaks.map((p) => [p.t, Math.round(p.score * 100) / 100]),
    [
      [11, 0.95],
      [60, 0.85],
    ],
  );
});

test("bestBelow ignores a peak's own shoulders", () => {
  const ys = new Float32Array(100);
  ys[10] = 0.95;
  ys[12] = 0.6; // shoulder, within spacing of the peak
  ys[50] = 0.4;
  const peaks = C.findPeaks(ys, 1, 0.8, 10);
  near(C.bestBelow(ys, 1, 0.8, peaks, 10), 0.4, 1e-6);
});

test("niceStep picks a round step giving at most maxTicks ticks", () => {
  assert.equal(C.niceStep(3000, 12), 300);
  assert.equal(C.niceStep(10, 12), 1);
  assert.equal(C.niceStep(2, 12), 0.2);
  assert.ok(3000 / C.niceStep(3000, 4) <= 4);
});

test("fmtTime shows fractions only when the step needs them", () => {
  assert.equal(C.fmtTime(605, 60), "10:05");
  assert.equal(C.fmtTime(3725, 300), "1:02:05");
  assert.equal(C.fmtTime(12.34, 0.1), "0:12.3");
  assert.equal(C.fmtTime(1.25, 0.05), "0:01.25");
});

test("zoomAround keeps the anchor time under the cursor", () => {
  assert.deepEqual(C.zoomAround({ t0: 0, t1: 100 }, 50, 0.5, 100, 1), { t0: 25, t1: 75 });
  assert.deepEqual(C.zoomAround({ t0: 0, t1: 100 }, 20, 0.5, 100, 1), { t0: 10, t1: 60 });
});

test("zoomAround clamps to the episode and to the minimum span", () => {
  assert.deepEqual(C.zoomAround({ t0: 0, t1: 100 }, 0, 0.5, 100, 1), { t0: 0, t1: 50 });
  assert.deepEqual(C.zoomAround({ t0: 40, t1: 60 }, 50, 10, 100, 1), { t0: 0, t1: 100 });
  const v = C.zoomAround({ t0: 49, t1: 51 }, 50, 0.01, 100, 1);
  near(v.t1 - v.t0, 1);
});

test("panBy keeps the span and stops at either end", () => {
  assert.deepEqual(C.panBy({ t0: 10, t1: 30 }, 5, 100), { t0: 15, t1: 35 });
  assert.deepEqual(C.panBy({ t0: 10, t1: 30 }, -50, 100), { t0: 0, t1: 20 });
  assert.deepEqual(C.panBy({ t0: 70, t1: 90 }, 50, 100), { t0: 80, t1: 100 });
});

test("normaliseView orders, clamps and enforces the minimum span", () => {
  assert.deepEqual(C.normaliseView(30, 10, 100, 1), { t0: 10, t1: 30 });
  assert.deepEqual(C.normaliseView(-5, 120, 100, 1), { t0: 0, t1: 100 });
  const v = C.normaliseView(99.8, 99.9, 100, 1);
  near(v.t0, 99, 1e-9);
  near(v.t1, 100, 1e-9);
});

test("the URL hash round-trips view and threshold, and rejects junk", () => {
  const h = C.formatHash({ t0: 10.5, t1: 20 }, 0.75);
  assert.equal(h, "#t=10.50-20.00&th=0.750");
  assert.deepEqual(C.parseHash(h), { view: { t0: 10.5, t1: 20 }, thresh: 0.75 });
  assert.deepEqual(C.parseHash("#th=0.5"), { view: null, thresh: 0.5 });
  assert.deepEqual(C.parseHash("#t=abc&th=7"), { view: null, thresh: null });
  assert.deepEqual(C.parseHash(""), { view: null, thresh: null });
});
