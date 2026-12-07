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
export function drawWarped(ctx, garment, quad, box = null) {
  if (!quad || !garment) return false;
  const gw = garment.width;
  const gh = garment.height;
  // The source can be the whole cut-out, a box inside it, or a rotated quad,
  // which is what a sleeve needs: a flat-lay sleeve lies on a diagonal.
  const src = Array.isArray(box) && box.length === 4 ? box : garmentQuad(gw, gh, box);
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

/**
 * The garment's torso box inside a flat-lay cut-out.
 *
 * A flat lay spreads the sleeves, so its full width is roughly two torso widths.
 * Mapping the whole cut-out onto the torso squeezes the garment into a narrow bib,
 * which is exactly what the first visual check showed. Take the hem width from the
 * bottom of the cut-out and use that as the torso width.
 *
 * `alpha` is the cut-out's alpha channel, one byte per pixel, row-major.
 */
export function torsoBand(alpha, width, height, opaque = 24) {
  const rowSpan = (y) => {
    let lo = -1;
    let hi = -1;
    for (let x = 0; x < width; x += 1) {
      if (alpha[y * width + x] > opaque) {
        if (lo < 0) lo = x;
        hi = x;
      }
    }
    return lo < 0 ? null : { lo, hi };
  };
  // The run of opaque pixels containing column x, or null when x is background.
  const runAt = (y, x) => {
    if (alpha[y * width + x] <= opaque) return null;
    let lo = x;
    let hi = x;
    while (lo > 0 && alpha[y * width + lo - 1] > opaque) lo -= 1;
    while (hi < width - 1 && alpha[y * width + hi + 1] > opaque) hi += 1;
    return { lo, hi };
  };
  let top = -1;
  let bottom = -1;
  let left = width;
  let right = -1;
  for (let y = 0; y < height; y += 1) {
    const s = rowSpan(y);
    if (s) {
      if (top < 0) top = y;
      bottom = y;
      left = Math.min(left, s.lo);
      right = Math.max(right, s.hi);
    }
  }
  if (top < 0) return null;
  // A flat lay spreads the sleeves, so a row's full extent is not the torso. Walk
  // down the middle of the cut-out instead and take the run of cloth the centre
  // sits in: at the hem that run is the body, with the sleeves as separate runs
  // to either side.
  const cx = Math.round((left + right) / 2);
  // Hem width: the run through the middle at the very bottom of the cut-out,
  // where a flat lay has the body and nothing else. Taking the widest row in the
  // bottom fifth instead picks up the sleeve roots and drags sleeve cloth into the
  // torso warp, which showed up as diagonal streaks down both sides.
  const from = Math.floor(bottom - (bottom - top) * 0.06);
  const widths = [];
  let centre = 0;
  for (let y = from; y <= bottom; y += 1) {
    const run = runAt(y, cx);
    if (run) {
      widths.push(run.hi - run.lo + 1);
      centre = (run.lo + run.hi) / 2;
    }
  }
  widths.sort((a, b) => a - b);
  const torsoW = widths.length ? widths[Math.floor(widths.length / 2)] : 0;
  if (torsoW <= 0) return null;
  // Start at the shoulder seam, not at the top of the cloth: above that row the
  // cut-out is only the collar, a quarter of the width, and stretching it across
  // the torso quad leaves the shoulders bare. The collar is left to the render.
  let shoulder = top;
  for (let y = top; y <= bottom; y += 1) {
    const run = runAt(y, cx);
    if (run && run.hi - run.lo + 1 >= torsoW * 0.6) {
      shoulder = y;
      break;
    }
  }
  const x = Math.max(0, centre - torsoW / 2);
  return { x, y: shoulder, w: Math.min(width - x, torsoW), h: bottom - shoulder + 1 };
}

/**
 * The sleeve's own quad inside a flat lay, as four corners in order.
 *
 * A flat-lay sleeve lies on a diagonal, so its box is rotated: crop it as a
 * rotated rectangle aligned with the sleeve, otherwise mapping it onto the arm
 * makes the sleeve flare away from the body like a wing. `side` picks the cloth
 * left or right of the torso band; `band` is what torsoBand returned.
 */
export function sleeveQuad(alpha, width, height, side, band, opaque = 24) {
  if (!band) return null;
  const xFrom = side === "left" ? 0 : Math.round(band.x + band.w);
  const xTo = side === "left" ? Math.round(band.x) : width;
  let n = 0;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (let y = band.y; y < band.y + band.h; y += 1) {
    for (let x = xFrom; x < xTo; x += 1) {
      if (alpha[y * width + x] <= opaque) continue;
      n += 1;
      sx += x;
      sy += y;
      sxx += x * x;
      syy += y * y;
      sxy += x * y;
    }
  }
  if (n < 50) return null;
  const mx = sx / n;
  const my = sy / n;
  const cxx = sxx / n - mx * mx;
  const cyy = syy / n - my * my;
  const cxy = sxy / n - mx * my;
  // Principal axis of the sleeve cloth.
  const angle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const ux = Math.cos(angle);
  const uy = Math.sin(angle);
  const vx = -uy;
  const vy = ux;
  let uMin = Infinity;
  let uMax = -Infinity;
  let vMin = Infinity;
  let vMax = -Infinity;
  for (let y = band.y; y < band.y + band.h; y += 1) {
    for (let x = xFrom; x < xTo; x += 1) {
      if (alpha[y * width + x] <= opaque) continue;
      const u = (x - mx) * ux + (y - my) * uy;
      const v = (x - mx) * vx + (y - my) * vy;
      if (u < uMin) uMin = u;
      if (u > uMax) uMax = u;
      if (v < vMin) vMin = v;
      if (v > vMax) vMax = v;
    }
  }
  const at = (u, v) => ({
    x: mx + u * ux + v * vx,
    y: my + u * uy + v * vy,
  });
  // Clockwise from the corner nearest the shoulder: uMin is the shoulder end.
  const shoulderEnd = side === "left" ? uMax : uMin;
  const cuffEnd = side === "left" ? uMin : uMax;
  return [
    at(shoulderEnd, vMin),
    at(cuffEnd, vMin),
    at(cuffEnd, vMax),
    at(shoulderEnd, vMax),
  ];
}

/**
 * The upper-arm quad from shoulder to elbow, so a sleeve has somewhere to go.
 *
 * `side` is "left" or "right" in MediaPipe's naming, which is the person's own
 * left and right, so it is mirrored on screen for a camera facing them. `length`
 * shortens the quad towards the shoulder for a short sleeve.
 */
export function armQuad(landmarks, side, width, height, thickness = 0.62, length = 1) {
  if (!landmarks) return null;
  const shoulder = side === "left" ? 11 : 12;
  const elbow = side === "left" ? 13 : 14;
  const a = landmarks[shoulder];
  const b = landmarks[elbow];
  if (!a || !b) return null;
  const s = { x: a.x * width, y: a.y * height };
  const elbowPoint = { x: b.x * width, y: b.y * height };
  // A short sleeve stops part way down the upper arm; `length` says how far.
  const e = {
    x: s.x + (elbowPoint.x - s.x) * length,
    y: s.y + (elbowPoint.y - s.y) * length,
  };
  const dx = e.x - s.x;
  const dy = e.y - s.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return null;
  // Perpendicular to the arm, half the arm's length times the thickness ratio.
  const half = (len * thickness) / 2;
  const nx = (-dy / len) * half;
  const ny = (dx / len) * half;
  return [
    { x: s.x + nx, y: s.y + ny },
    { x: e.x + nx, y: e.y + ny },
    { x: e.x - nx, y: e.y - ny },
    { x: s.x - nx, y: s.y - ny },
  ];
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
