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

test("the torso band takes the hem width, not the spread sleeves", async () => {
  const { torsoBand } = await import("../app/preview.js");
  // 100x100 cut-out: a 20px torso column in the middle, plus 30px sleeves on
  // each side for the top 30 rows.
  const w = 100;
  const h = 100;
  const alpha = new Uint8Array(w * h);
  for (let y = 10; y < 90; y += 1) {
    for (let x = 40; x < 60; x += 1) alpha[y * w + x] = 255;
  }
  for (let y = 10; y < 40; y += 1) {
    for (let x = 10; x < 40; x += 1) alpha[y * w + x] = 255;
    for (let x = 60; x < 90; x += 1) alpha[y * w + x] = 255;
  }
  const box = torsoBand(alpha, w, h);
  assert.ok(box, "an opaque cut-out must produce a box");
  assert.equal(Math.round(box.x), 40);
  assert.equal(Math.round(box.w), 20);
  // The box starts at the shoulder row: here the cloth is 20px wide from row 10.
  assert.equal(Math.round(box.y), 10);
  assert.equal(Math.round(box.h), 80);
  assert.equal(torsoBand(new Uint8Array(w * h), w, h), null, "an empty cut-out has no box");
});

test("the arm quad spans shoulder to elbow and has area", async () => {
  const { armQuad } = await import("../app/preview.js");
  const landmarks = [];
  for (let i = 0; i < 33; i += 1) landmarks.push({ x: 0.5, y: 0.5 });
  landmarks[11] = { x: 0.4, y: 0.3 };
  landmarks[13] = { x: 0.38, y: 0.45 };
  landmarks[12] = { x: 0.6, y: 0.3 };
  const left = armQuad(landmarks, "left", 1000, 1000);
  assert.ok(left, "a shoulder and elbow must give a quad");
  // The quad is symmetric about the shoulder-elbow axis, so its centre is the
  // midpoint of that axis.
  const cx = left.reduce((t, p) => t + p.x, 0) / 4;
  const cy = left.reduce((t, p) => t + p.y, 0) / 4;
  assert.ok(close(cx, 390, 1e-6) && close(cy, 375, 1e-6), `centre must be the arm's midpoint, got ${cx},${cy}`);
  const area =
    Math.abs(
      (left[1].x - left[0].x) * (left[2].y - left[0].y) -
        (left[2].x - left[0].x) * (left[1].y - left[0].y),
    ) / 2;
  assert.ok(area > 100, `a sleeve needs area, got ${area}`);
  const right = armQuad(landmarks, "right", 1000, 1000);
  assert.ok(right);
  assert.equal(armQuad(landmarks, "right", 1000, 1000, 0.62).length, 4);
  const missing = landmarks.map((p, i) => (i === 13 ? undefined : p));
  assert.equal(armQuad(missing, "left", 1000, 1000), null, "no elbow, no sleeve");
});

test("drawWarped can take the torso box so the sleeves are not squeezed in", async () => {
  const { drawWarped } = await import("../app/preview.js");
  const seen = [];
  const ctx = {
    save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
    clip() {}, setTransform(...a) { seen.push(a); }, drawImage() {},
  };
  const quad = [
    { x: 10, y: 10 },
    { x: 60, y: 12 },
    { x: 55, y: 120 },
    { x: 15, y: 118 },
  ];
  assert.equal(drawWarped(ctx, { width: 100, height: 200 }, quad, { x: 25, y: 0, w: 50, h: 200 }), true);
  // The box's own left edge must land on the quad's top-left corner.
  assert.ok(close(seen[0][4] + 25 * seen[0][0] + 0 * seen[0][2], 10, 1e-6));
});

test("a short sleeve stops part way down the upper arm", async () => {
  const { armQuad } = await import("../app/preview.js");
  const landmarks = [];
  for (let i = 0; i < 33; i += 1) landmarks.push({ x: 0.5, y: 0.5 });
  landmarks[11] = { x: 0.4, y: 0.3 };
  landmarks[13] = { x: 0.4, y: 0.5 };
  const full = armQuad(landmarks, "left", 1000, 1000, 0.6, 1);
  const half = armQuad(landmarks, "left", 1000, 1000, 0.6, 0.5);
  const span = (q) => Math.abs(q[1].y - q[0].y);
  assert.ok(close(span(half) / span(full), 0.5, 1e-6), "half length must halve the axis");
  assert.ok(close(half[0].y, 300, 1e-6), "the shoulder end stays put");
});

test("sleeves that reach the hem do not widen the torso band", async () => {
  const { torsoBand } = await import("../app/preview.js");
  // A flat lay whose sleeves run the full height, separated from the body by
  // background: the hem row is wide, but the body is still the middle run.
  const w = 120;
  const h = 100;
  const alpha = new Uint8Array(w * h);
  for (let y = 8; y < 96; y += 1) {
    for (let x = 45; x < 76; x += 1) alpha[y * w + x] = 255;
    for (let x = 4; x < 41; x += 1) alpha[y * w + x] = 255;
    for (let x = 80; x < 117; x += 1) alpha[y * w + x] = 255;
  }
  const box = torsoBand(alpha, w, h);
  assert.ok(box);
  assert.equal(Math.round(box.x), 45);
  assert.equal(Math.round(box.w), 31);
});

test("the sleeve quad follows the cloth's diagonal", async () => {
  const { sleeveQuad } = await import("../app/preview.js");
  const w = 200;
  const h = 200;
  const alpha = new Uint8Array(w * h);
  // A torso column and a sleeve running down-left at about 60 degrees.
  for (let y = 20; y < 180; y += 1) for (let x = 90; x < 110; x += 1) alpha[y * w + x] = 255;
  const cx = 55;
  const cy = 100;
  const ang = (125 * Math.PI) / 180;
  for (let t = -70; t <= 70; t += 1) {
    for (let s = -10; s <= 10; s += 1) {
      const x = Math.round(cx + t * Math.cos(ang) + s * Math.sin(ang));
      const y = Math.round(cy + t * Math.sin(ang) - s * Math.cos(ang));
      if (x >= 0 && x < w && y >= 0 && y < h) alpha[y * w + x] = 255;
    }
  }
  const band = { x: 90, y: 20, w: 20, h: 160 };
  const q = sleeveQuad(alpha, w, h, "left", band);
  assert.ok(q, "a sleeve region must give a quad");
  assert.equal(q.length, 4);
  // The long edge of the quad must run along the sleeve, not along the frame.
  const edge = { x: q[1].x - q[0].x, y: q[1].y - q[0].y };
  const deg = (Math.atan2(edge.y, edge.x) * 180) / Math.PI;
  const off = Math.min(Math.abs(deg - 125), Math.abs(deg - 125 + 180), Math.abs(deg - 125 - 180));
  assert.ok(off < 8, `the quad must lie on the sleeve, got ${deg.toFixed(1)} degrees`);
  assert.equal(sleeveQuad(alpha, w, h, "left", null), null, "no band, no sleeve");
});
