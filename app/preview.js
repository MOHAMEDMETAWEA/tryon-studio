/* The live preview: fit a garment to a torso in the browser, at camera rate.
 *
 * This is the preview layer described in docs/live-mode.md. It is a warp, not a
 * generative render: it is drawn on every camera frame, it is labelled as a
 * preview wherever it appears, and it never claims to be the engine's output.
 *
 * No dependencies. The caller supplies pose landmarks (MediaPipe Pose, 33 points)
 * and a garment image; this file does the geometry and the drawing.
 *
 * Landmark indices used, from the MediaPipe pose model:
 *   11 left shoulder, 12 right shoulder, 23 left hip, 24 right hip
 */

/** A quadrilateral as four corners in image space, clockwise from top-left. */
export function torsoQuad(landmarks, width, height, grow = 1.0) {
  const p = (i) => ({ x: landmarks[i].x * width, y: landmarks[i].y * height });
  const ls = p(11), rs = p(12), lh = p(23), rh = p(24);
  if (!ls || !rs || !lh || !rh) return null;
  const cx = (ls.x + rs.x + lh.x + rh.x) / 4;
  const cy = (ls.y + rs.y + lh.y + rh.y) / 4;
  const scale = (q) => ({
    x: cx + (q.x - cx) * grow,
    y: cy + (q.y - cy) * grow,
  });
  return [scale(ls), scale(rs), scale(rh), scale(lh)];
}

/** Extend a torso quad upward so a collar sits at the neck rather than the shoulder line. */
export function withNeckline(quad, landmarkNeck, fraction = 0.35) {
  if (!quad || !landmarkNeck) return quad;
  const [ls, rs, rh, lh] = quad;
  const shoulderMid = { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2 };
  const lift = { x: landmarkNeck.x, y: landmarkNeck.y };
  const dy = (shoulderMid.y - lift.y) * fraction;
  return [
    { x: ls.x, y: ls.y - dy },
    { x: rs.x, y: rs.y - dy },
    rh,
    lh,
  ];
}

/** The affine transform that maps triangle (a,b,c) onto (d,e,f), as [a,b,c,d,e,f]. */
export function affineFromTriangles(src, dst) {
  const [a, b, c] = src;
  const [d, e, f] = dst;
  const det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  if (Math.abs(det) < 1e-9) return null; // degenerate triangle, nothing to draw
  // The target can collapse too, for example when pose landmarks merge because
  // the person turned side-on. A transform into a zero-area triangle is not an
  // error in the maths, it is just invisible, so refuse it here instead of
  // reporting a frame as drawn when nothing appeared.
  const dstDet = (e.x - d.x) * (f.y - d.y) - (f.x - d.x) * (e.y - d.y);
  if (Math.abs(dstDet) < 1e-9) return null;
  const m11 = ((e.x - d.x) * (c.y - a.y) - (f.x - d.x) * (b.y - a.y)) / det;
  const m12 = ((f.x - d.x) * (b.x - a.x) - (e.x - d.x) * (c.x - a.x)) / det;
  const m21 = ((e.y - d.y) * (c.y - a.y) - (f.y - d.y) * (b.y - a.y)) / det;
  const m22 = ((f.y - d.y) * (b.x - a.x) - (e.y - d.y) * (c.x - a.x)) / det;
  const dx = d.x - m11 * a.x - m12 * a.y;
  const dy = d.y - m21 * a.x - m22 * a.y;
  // Canvas order: [x-scale, y-shear, x-shear, y-scale, translate-x, translate-y].
  return [m11, m21, m12, m22, dx, dy];
}

/** Where the garment's own torso sits inside its cut-out: the four corners of the garment quad. */
export function garmentQuad(garmentWidth, garmentHeight, box = null) {
  const b = box || { x: 0, y: 0, w: garmentWidth, h: garmentHeight };
  return [
    { x: b.x, y: b.y },
    { x: b.x + b.w, y: b.y },
    { x: b.x + b.w, y: b.y + b.h },
    { x: b.x, y: b.y + b.h },
  ];
}

/**
 * Draw the garment into the torso quad as two triangles.
 *
 * Two triangles, not one quad: a canvas 2D transform is affine, and a quad's two
 * halves are generally not the same affine map, so a single transform shears the
 * garment where the shoulders and hips disagree. Splitting at the diagonal is what
 * keeps both halves attached to the body.
 */
export function drawWarped(ctx, garment, quad) {
  if (!quad || !garment) return false;
  const gw = garment.width;
  const gh = garment.height;
  const src = garmentQuad(gw, gh);
  const halves = [
    [[src[0], src[1], src[2]], [quad[0], quad[1], quad[2]]],
    [[src[0], src[2], src[3]], [quad[0], quad[2], quad[3]]],
  ];
  let drawn = 0;
  for (const [s, d] of halves) {
    const m = affineFromTriangles(s, d);
    if (!m) continue;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(d[0].x, d[0].y);
    ctx.lineTo(d[1].x, d[1].y);
    ctx.lineTo(d[2].x, d[2].y);
    ctx.closePath();
    ctx.clip();
    ctx.setTransform(m[0], m[1], m[2], m[3], m[4], m[5]);
    ctx.drawImage(garment, 0, 0);
    ctx.restore();
    drawn += 1;
  }
  return drawn === 2;
}

/** The frame-rate readout the page shows, so "live" is a measurement and not a claim. */
export class FrameMeter {
  constructor(window = 30) {
    this.window = window;
    this.times = [];
  }

  tick(now) {
    this.times.push(now);
    if (this.times.length > this.window) this.times.shift();
    if (this.times.length < 2) return null;
    const span = this.times[this.times.length - 1] - this.times[0];
    return span > 0 ? ((this.times.length - 1) * 1000) / span : null;
  }
}
