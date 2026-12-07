// The live-preview geometry, checked as arithmetic rather than by eye.
// Run: node --test tests/preview.test.mjs   (from the repository root)
import test from "node:test";
import assert from "node:assert/strict";

import {
  affineFromTriangles,
  torsoQuad,
  withNeckline,
  garmentQuad,
  FrameMeter,
} from "../app/preview.js";

const close = (a, b, eps = 1e-9) => Math.abs(a - b) < eps;

test("the affine map sends each source corner onto its target corner", () => {
  const src = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 0, y: 10 }];
  const dst = [{ x: 5, y: 7 }, { x: 25, y: 9 }, { x: 3, y: 47 }];
  const m = affineFromTriangles(src, dst);
  assert.ok(m, "a non-degenerate triangle must produce a transform");
  for (let i = 0; i < 3; i++) {
    const x = m[0] * src[i].x + m[2] * src[i].y + m[4];
    const y = m[1] * src[i].x + m[3] * src[i].y + m[5];
    assert.ok(close(x, dst[i].x, 1e-6), `corner ${i} x: ${x} vs ${dst[i].x}`);
    assert.ok(close(y, dst[i].y, 1e-6), `corner ${i} y: ${y} vs ${dst[i].y}`);
  }
});

test("a degenerate triangle is refused instead of drawn as garbage", () => {
  const flat = [{ x: 0, y: 0 }, { x: 5, y: 5 }, { x: 10, y: 10 }];
  assert.equal(affineFromTriangles(flat, flat), null);
});

test("the torso quad follows the landmarks and can grow around its centre", () => {
  const lm = [];
  lm[11] = { x: 0.40, y: 0.30 };
  lm[12] = { x: 0.60, y: 0.30 };
  lm[23] = { x: 0.42, y: 0.55 };
  lm[24] = { x: 0.58, y: 0.55 };
  const q = torsoQuad(lm, 1000, 1000);
  assert.deepEqual(q, [
    { x: 400, y: 300 },
    { x: 600, y: 300 },
    { x: 580, y: 550 },
    { x: 420, y: 550 },
  ]);
  const big = torsoQuad(lm, 1000, 1000, 1.1);
  assert.ok(big[0].x < q[0].x && big[1].x > q[1].x, "growing widens the quad");
});

test("the neckline lifts both shoulders by the same amount and leaves the hips", () => {
  const q = [
    { x: 0, y: 100 },
    { x: 50, y: 100 },
    { x: 45, y: 200 },
    { x: 5, y: 200 },
  ];
  const out = withNeckline(q, { x: 25, y: 80 }, 0.5);
  assert.equal(out[0].y, 90);
  assert.equal(out[1].y, 90);
  assert.deepEqual(out[2], q[2]);
  assert.deepEqual(out[3], q[3]);
});

test("the garment quad is the whole cut-out when no box is given", () => {
  assert.deepEqual(garmentQuad(10, 20), [
    { x: 0, y: 0 },
    { x: 10, y: 0 },
    { x: 10, y: 20 },
    { x: 0, y: 20 },
  ]);
});

test("the frame meter reports a rate only once it has two frames", () => {
  const meter = new FrameMeter(30);
  assert.equal(meter.tick(0), null);
  meter.tick(10);
  const fps = meter.tick(20);
  assert.ok(close(fps, 100, 1e-9), `expected 100 fps, got ${fps}`);
});

test("drawWarped draws two clipped halves and needs both to succeed", async () => {
  const { drawWarped } = await import("../app/preview.js");
  const calls = [];
  const ctx = {
    save: () => calls.push("save"),
    restore: () => calls.push("restore"),
    beginPath: () => calls.push("beginPath"),
    moveTo: () => calls.push("moveTo"),
    lineTo: () => calls.push("lineTo"),
    closePath: () => calls.push("closePath"),
    clip: () => calls.push("clip"),
    setTransform: (...args) => calls.push(`setTransform:${args.length}`),
    drawImage: () => calls.push("drawImage"),
  };
  const garment = { width: 100, height: 200 };
  const quad = [
    { x: 10, y: 10 },
    { x: 60, y: 12 },
    { x: 55, y: 120 },
    { x: 15, y: 118 },
  ];
  assert.equal(drawWarped(ctx, garment, quad), true);
  assert.equal(calls.filter((c) => c === "drawImage").length, 2);
  assert.equal(calls.filter((c) => c === "setTransform:6").length, 2);
  assert.equal(calls.filter((c) => c === "clip").length, 2);
  assert.equal(calls.filter((c) => c === "save").length, calls.filter((c) => c === "restore").length);
});

test("drawWarped refuses a collapsed quad instead of painting nonsense", async () => {
  const { drawWarped } = await import("../app/preview.js");
  const ctx = { save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, clip() {}, setTransform() {}, drawImage() {} };
  const flat = [
    { x: 0, y: 0 },
    { x: 0, y: 0 },
    { x: 0, y: 0 },
    { x: 0, y: 0 },
  ];
  assert.equal(drawWarped(ctx, { width: 10, height: 10 }, flat), false);
});
