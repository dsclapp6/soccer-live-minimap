// The picture operations: where the grass and the paint are, and how the background moved. Written out, no library.
import { dice, median, solve } from "./pitch.js";

/** Shrink one-channel picture a (w x h) to W x H, each new pixel the average of the area it covers. */
export function shrink(a, w, h, W, H, ch = 1) {
  const spans = (n, N) => Array.from({ length: N }, (_, i) => {
    const a0 = i * n / N, a1 = (i + 1) * n / N, out = [];
    for (let k = Math.floor(a0); k < a1 && k < n; k++) { const f = Math.min(k + 1, a1) - Math.max(k, a0); if (f > 1e-6) out.push([k, f * N / n]); }
    return out;
  });
  const X = spans(w, W), Y = spans(h, H), mid = new Float32Array(W * h * ch), out = new Float32Array(W * H * ch);
  for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) for (const [k, f] of X[x]) for (let c = 0; c < ch; c++) mid[(y * W + x) * ch + c] += f * a[(y * w + k) * ch + c];
  for (let y = 0; y < H; y++) for (const [k, f] of Y[y]) for (let i = 0, o = y * W * ch, p = k * W * ch; i < W * ch; i++) out[o + i] += f * mid[p + i];
  return out;
}

/** Average over a (2r+1) square, borders mirrored. */
export function blur(a, w, h, r) {
  const mirror = (i, n) => { if (n === 1) return 0; while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i; return i; };
  const mid = new Float32Array(w * h), out = new Float32Array(w * h), n = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += a[y * w + mirror(k, w)];
    for (let x = 0; x < w; x++) { mid[y * w + x] = s / n; s += a[y * w + mirror(x + r + 1, w)] - a[y * w + mirror(x - r, w)]; }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += mid[mirror(k, h) * w + x];
    for (let y = 0; y < h; y++) { out[y * w + x] = s / n; s += mid[mirror(y + r + 1, h) * w + x] - mid[mirror(y - r, h) * w + x]; }
  }
  return out;
}

/** Smallest (sign 1) or largest (sign -1) value within r pixels along each row, then each column. */
function extreme(a, w, h, r, sign) {
  const pass = (src, n, lines, step, jump) => {
    const out = new Uint8Array(src.length), q = new Int32Array(n + 1);
    for (let l = 0; l < lines; l++) {
      const o = l * jump;
      let head = 0, tail = 0;
      for (let i = 0; i < n + r; i++) {
        if (i < n) { const v = sign * src[o + i * step]; while (tail > head && sign * src[o + q[tail - 1] * step] >= v) tail--; q[tail++] = i; }
        if (q[head] < i - 2 * r) head++;
        if (i >= r) out[o + (i - r) * step] = src[o + q[head] * step];
      }
    }
    return out;
  };
  return pass(pass(a, w, h, 1, w), h, w, w, 1);
}

/** Green pixels (1). How strong the green must be follows the turf: artificial pitches can be nearly grey. */
export function grassMask(rgba, w, h) {
  const hue = new Uint8Array(w * h), sat = new Uint8Array(w * h), out = new Uint8Array(w * h), some = [];
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    const r = rgba[j], g = rgba[j + 1], b = rgba[j + 2], v = Math.max(r, g, b), d = v - Math.min(r, g, b);
    sat[i] = v ? Math.round(255 * d / v) : 0;
    let t = d ? (v === r ? 30 * (g - b) / d : v === g ? 60 + 30 * (b - r) / d : 120 + 30 * (r - g) / d) : 0;
    hue[i] = Math.round(t < 0 ? t + 180 : t);
  }
  for (let y = Math.floor(h / 3); y < h; y += 8) for (let x = 0; x < w; x += 8) { const i = y * w + x; if (hue[i] > 28 && hue[i] < 95 && sat[i] > 12) some.push(sat[i]); }
  const low = some.length ? Math.floor(Math.min(35, Math.max(12, 0.4 * median(some)))) : 35;
  for (let i = 0, j = 0; i < w * h; i++, j += 4) out[i] = +(hue[i] >= 28 && hue[i] <= 95 && sat[i] >= low && Math.max(rgba[j], rgba[j + 1], rgba[j + 2]) >= 30);
  return out;
}

/** The largest green patch, filled out to a convex shape: it leaves out the crowd, where specks pass for paint.
 *  Returns, for each column of a picture 240 wide, the first and last row of it. */
function pitchArea(grass, w, h) {
  const W = 240, H = Math.round(h * 240 / w), soft = blur(shrink(grass, w, h, W, H), W, H, 3), label = new Int32Array(W * H);
  let best = 0, size = 0;
  for (let i = 0, n = 0; i < W * H; i++) {
    if (label[i] || soft[i] <= 150 / 255) continue;
    const stack = [i];
    let count = 0;
    label[i] = ++n;
    while (stack.length) {
      const p = stack.pop(), x = p % W;
      count++;
      for (let dy = -W; dy <= W; dy += W) for (let dx = -1; dx <= 1; dx++) {
        const q = p + dy + dx;
        if (x + dx >= 0 && x + dx < W && q >= 0 && q < W * H && !label[q] && soft[q] > 150 / 255) { label[q] = n; stack.push(q); }
      }
    }
    if (count > size) { size = count; best = n; }
  }
  const top = new Float32Array(W).fill(1e9), end = new Float32Array(W).fill(-1e9);
  if (!best) return { W, H, top, end };
  for (let i = 0; i < W * H; i++) if (label[i] === best) { const x = i % W, y = (i - x) / W; top[x] = Math.min(top[x], y); end[x] = Math.max(end[x], y); }
  const hull = (a, sign) => {                                       // one side of the convex hull, filled in between
    const p = [];
    for (let x = 0; x < W; x++) {
      if (Math.abs(a[x]) > 1e8) continue;
      while (p.length > 1) { const [q, r] = p.slice(-2); if (sign * ((r - q) * (a[x] - a[q]) - (a[r] - a[q]) * (x - q)) <= 0) p.pop(); else break; }
      p.push(x);
    }
    for (let i = 1; i < p.length; i++) for (let x = p[i - 1] + 1; x < p[i]; x++) a[x] = a[p[i - 1]] + (a[p[i]] - a[p[i - 1]]) * (x - p[i - 1]) / (p[i] - p[i - 1]);
  };
  hull(top, 1); hull(end, -1);
  const wide = (a, f) => a.map((_, x) => f(...a.subarray(Math.max(0, x - 2), x + 3)));
  return { W, H, top: wide(top, Math.min).map(v => v - 2), end: wide(end, Math.max).map(v => v + 2) };
}

/** How much each pixel looks like a thin white line on grass (0..255), people blanked out. boxes: [x0, y0, x1, y1]. */
export function paintImage(rgba, w, h, boxes) {
  const grass = grassMask(rgba, w, h), n = w * h, v = new Uint8Array(n), soft = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) v[i] = Math.min(rgba[j], rgba[j + 2]);     // paint is neutral, grass has little blue or red
  const mid = new Uint16Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; mid[i] = v[x ? i - 1 : i + 1] + 2 * v[i] + v[x < w - 1 ? i + 1 : i - 1]; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; soft[i] = mid[y ? i - w : i + w] + 2 * mid[i] + mid[y < h - 1 ? i + w : i - w] + 8 >> 4; }
  const r = Math.max(9, Math.floor(w / 90)) | 1, k = r >> 1, open = extreme(extreme(soft, w, h, k, 1), w, h, k, -1), top = new Uint8Array(n);
  // paint has grass on both sides; the foot of an advertising board has it on one
  const reach = k + 2, sides = new Uint8Array(n), area = pitchArea(grass, w, h);
  const run = (count, lines, step, jump, a, b) => {
    for (let l = 0; l < lines; l++) {
      let last = -1e9;
      for (let i = 0; i < count; i++) { const p = l * jump + i * step; if (i - last <= reach) sides[p] |= a; if (grass[p]) last = i; }
      last = 1e9;
      for (let i = count - 1; i >= 0; i--) { const p = l * jump + i * step; if (last - i <= reach) sides[p] |= b; if (grass[p]) last = i; }
    }
  };
  run(w, h, 1, w, 1, 2); run(h, w, w, 1, 4, 8);
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) {
    const t = soft[i] - open[i], ax = Math.floor(x * area.W / w), ay = Math.floor(y * area.H / h);
    if (t >= 8 && ((sides[i] & 3) === 3 || (sides[i] & 12) === 12) && ay >= area.top[ax] && ay <= area.end[ax]) top[i] = t;
  }
  for (const [x0, y0, x1, y1] of boxes) for (let y = Math.max(0, Math.trunc(y0) - 3); y < Math.min(h, Math.trunc(y1) + 4); y++) top.fill(0, y * w + Math.max(0, Math.trunc(x0) - 3), y * w + Math.max(0, Math.min(w, Math.trunc(x1) + 4)));
  return top;
}

/** What the pitch network looks at: white paint and grass, 320 x 180 each, with the turf's own texture taken out. */
export function netInput(rgba, w, h, top) {
  const W = 320, H = 180, half = shrink(top.map(v => Math.min(v, 60)), w, h, 2 * W, 2 * H), paint = new Float32Array(W * H), out = new Float32Array(2 * W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = 4 * y * W + 2 * x; paint[y * W + x] = Math.max(half[i], half[i + 1], half[i + 2 * W], half[i + 2 * W + 1]) / 60; }
  const green = blur(grassMask(shrink(rgba, w, h, W, H, 4).map(Math.round), W, H), W, H, 2), texture = blur(paint.map(v => Math.min(v, 0.35)), W, H, 10);
  for (let i = 0; i < W * H; i++) {
    const g = +(green[i] > 0.5), t = 2 * texture[i] * g;
    out[i] = Math.min(1, Math.max(0, (paint[i] - t) / (1 - Math.min(t, 0.5))));
    out[W * H + i] = g;
  }
  return out;
}

/** The homography (9 numbers) that best takes points P to Q (both [x, y, x, y, ...]) in spite of outliers, and who agrees. */
export function homography(P, Q, limit, tries = 600) {
  const n = P.length / 2, rnd = dice(3);
  if (n < 4) return null;
  const norm = A => { let mx = 0, my = 0, d = 0; for (let i = 0; i < A.length; i += 2) { mx += A[i]; my += A[i + 1]; } mx /= A.length / 2; my /= A.length / 2; for (let i = 0; i < A.length; i += 2) d += Math.hypot(A[i] - mx, A[i + 1] - my); return [mx, my, d / (A.length / 2) / Math.SQRT2 || 1]; };
  const [px, py, ps] = norm(P), [qx, qy, qs] = norm(Q);
  const fit = ids => {
    const A = new Float64Array(64), b = new Float64Array(8);
    for (const i of ids) {
      const x = (P[2 * i] - px) / ps, y = (P[2 * i + 1] - py) / ps, u = (Q[2 * i] - qx) / qs, v = (Q[2 * i + 1] - qy) / qs;
      for (const [row, t] of [[[x, y, 1, 0, 0, 0, -u * x, -u * y], u], [[0, 0, 0, x, y, 1, -v * x, -v * y], v]])
        for (let r = 0; r < 8; r++) { b[r] += row[r] * t; for (let c = 0; c < 8; c++) A[8 * r + c] += row[r] * row[c]; }
    }
    return solve(A, b, 8);
  };
  const to = (H, x, y) => { x = (x - px) / ps; y = (y - py) / ps; const z = H[6] * x + H[7] * y + 1; return [(H[0] * x + H[1] * y + H[2]) / z * qs + qx, (H[3] * x + H[4] * y + H[5]) / z * qs + qy]; };
  const agree = H => { const ok = []; for (let i = 0; i < n; i++) { const [u, v] = to(H, P[2 * i], P[2 * i + 1]); if (Math.hypot(u - Q[2 * i], v - Q[2 * i + 1]) < limit) ok.push(i); } return ok; };
  let ok = [];
  for (let t = 0; t < tries; t++) {
    const ids = new Set();
    while (ids.size < 4) ids.add(Math.floor(rnd() * n));
    const H = fit(ids), who = H && agree(H);
    if (who && who.length > ok.length) { ok = who; if (ok.length > 0.95 * n && t > 30) break; }
  }
  if (ok.length < 4) return null;
  let H;
  for (let k = 0; k < 3; k++) { H = fit(ok) ?? H; if (!H) return null; const who = agree(H); if (who.length < 4) break; ok = who; }
  return { to: (x, y) => to(H, x, y), ok };
}

/** Grey picture, at most 960 wide, with smaller and smaller copies for following big movements. */
export function greyStack(rgba, w, h) {
  const full = new Float32Array(w * h);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) full[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
  const W = Math.min(w, 960), H = Math.round(h * W / w), out = [{ a: W < w ? shrink(full, w, h, W, H) : full, w: W, h: H }];
  while (out.length < 5 && Math.min(out.at(-1).w, out.at(-1).h) > 50) { const p = out.at(-1), q = { w: p.w + 1 >> 1, h: p.h + 1 >> 1 }; q.a = halve(p, q.w, q.h); out.push(q); }
  return { levels: out, scale: W / w };
}
function halve({ a, w, h }, W, H) {
  const K = [1, 4, 6, 4, 1], mid = new Float32Array(W * h), out = new Float32Array(W * H), at = (i, n) => i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
  for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) { let s = 0; for (let k = -2; k <= 2; k++) s += K[k + 2] * a[y * w + at(2 * x + k, w)]; mid[y * W + x] = s / 16; }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let s = 0; for (let k = -2; k <= 2; k++) s += K[k + 2] * mid[at(2 * y + k, h) * W + x]; out[y * W + x] = s / 16; }
  return out;
}

/** Up to 400 corners worth following, at least 12 px apart, outside the boxes. */
function corners({ a, w, h }, boxes) {
  const xx = new Float32Array(w * h), xy = new Float32Array(w * h), yy = new Float32Array(w * h), ban = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, gx = a[i - w + 1] + 2 * a[i + 1] + a[i + w + 1] - a[i - w - 1] - 2 * a[i - 1] - a[i + w - 1], gy = a[i + w - 1] + 2 * a[i + w] + a[i + w + 1] - a[i - w - 1] - 2 * a[i - w] - a[i - w + 1];
    xx[i] = gx * gx; xy[i] = gx * gy; yy[i] = gy * gy;
  }
  const A = blur(xx, w, h, 1), B = blur(xy, w, h, 1), C = blur(yy, w, h, 1), q = new Float32Array(w * h);
  for (const [x0, y0, x1, y1] of boxes) for (let y = Math.max(0, Math.floor(y0) - 4); y < Math.min(h, y1 + 5); y++) ban.fill(1, y * w + Math.max(0, Math.floor(x0) - 4), y * w + Math.max(0, Math.min(w, Math.floor(x1) + 5)));
  let most = 0;
  for (let i = 0; i < w * h; i++) { q[i] = (A[i] + C[i]) / 2 - Math.sqrt(((A[i] - C[i]) / 2) ** 2 + B[i] ** 2); if (!ban[i] && q[i] > most) most = q[i]; }
  const list = [];
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, v = q[i];
    if (v > 0.005 * most && !ban[i] && v >= q[i - 1] && v >= q[i + 1] && v >= q[i - w] && v >= q[i + w] && v >= q[i - w - 1] && v >= q[i - w + 1] && v >= q[i + w - 1] && v >= q[i + w + 1]) list.push(i);
  }
  list.sort((m, n) => q[n] - q[m]);
  const gap = 12, gw = Math.ceil(w / gap), cells = new Map(), out = [];
  for (const i of list) {
    const x = i % w, y = (i - x) / w, cx = Math.floor(x / gap), cy = Math.floor(y / gap);
    let free = true;
    for (let dy = -1; dy <= 1 && free; dy++) for (let dx = -1; dx <= 1 && free; dx++) for (const [u, v] of cells.get((cy + dy) * gw + cx + dx) ?? []) if ((u - x) ** 2 + (v - y) ** 2 < gap * gap) { free = false; break; }
    if (!free) continue;
    const key = cy * gw + cx;
    cells.set(key, [...cells.get(key) ?? [], [x, y]]);
    out.push(x, y);
    if (out.length >= 800) break;
  }
  return Float64Array.from(out);
}

/** Follow points from one picture to the next, coarse to fine: each small patch is slid until it matches. NaN where lost. */
function follow(from, to, pts, r = 10) {
  const n = 2 * r + 1, I = new Float32Array(n * n), X = new Float32Array(n * n), Y = new Float32Array(n * n), out = new Float64Array(pts.length);
  const big = new Float32Array((n + 2) * (n + 2));
  const patch = ({ a, w, h }, x, y, r, dst) => {                    // bilinear, edges repeated
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, n = 2 * r + 1, inside = x0 - r >= 0 && y0 - r >= 0 && x0 + r + 1 < w && y0 + r + 1 < h;
    for (let j = 0, k = 0; j < n; j++) for (let i = 0; i < n; i++, k++) {
      let p, q = 1, s = w;
      if (inside) p = (y0 - r + j) * w + x0 - r + i;
      else { const cx = Math.min(w - 1, Math.max(0, x0 - r + i)), cy = Math.min(h - 1, Math.max(0, y0 - r + j)); p = cy * w + cx; q = cx < w - 1 ? 1 : 0; s = cy < h - 1 ? w : 0; }
      dst[k] = (a[p] * (1 - fx) + a[p + q] * fx) * (1 - fy) + (a[p + s] * (1 - fx) + a[p + s + q] * fx) * fy;
    }
  };
  const J = new Float32Array(n * n);
  for (let p = 0; p < pts.length; p += 2) {
    const top = from.length - 1;
    let dx = 0, dy = 0, fine = !Number.isNaN(pts[p]);
    for (let l = top; l >= 0 && fine; l--) {
      const x = pts[p] / 2 ** l, y = pts[p + 1] / 2 ** l, m = n + 2;
      patch(from[l], x, y, r + 1, big);
      let a = 0, b = 0, c = 0;
      for (let j = 0, k = 0; j < n; j++) for (let i = 0; i < n; i++, k++) {
        const o = (j + 1) * m + i + 1;
        I[k] = big[o];
        const gx = X[k] = (3 * (big[o - m + 1] - big[o - m - 1]) + 10 * (big[o + 1] - big[o - 1]) + 3 * (big[o + m + 1] - big[o + m - 1])) / 32;
        const gy = Y[k] = (3 * (big[o + m - 1] - big[o - m - 1]) + 10 * (big[o + m] - big[o - m]) + 3 * (big[o + m + 1] - big[o - m + 1])) / 32;
        a += gx * gx; b += gx * gy; c += gy * gy;
      }
      const det = a * c - b * b;
      if ((a + c - Math.sqrt((a - c) ** 2 + 4 * b * b)) / (2 * n * n) < 1e-2 || det < 1e-6) { if (l === 0) fine = false; else { dx *= 2; dy *= 2; } continue; }
      for (let it = 0; it < 20; it++) {
        patch(to[l], x + dx, y + dy, r, J);
        let e = 0, f = 0;
        for (let k = 0; k < n * n; k++) { const d = I[k] - J[k]; e += d * X[k]; f += d * Y[k]; }
        const mx = (c * e - b * f) / det, my = (a * f - b * e) / det;
        dx += mx; dy += my;
        if (mx * mx + my * my < 1e-4) break;
      }
      if (l) { dx *= 2; dy *= 2; }
    }
    const x = pts[p] + dx, y = pts[p + 1] + dy;
    fine &&= x > 0 && y > 0 && x < to[0].w - 1 && y < to[0].h - 1;
    out[p] = fine ? x : NaN; out[p + 1] = fine ? y : NaN;
  }
  return out;
}

/** Background points matched between two pictures (greyStack each): [from, to] in full-size pixels, empty if lost. */
export function flow(A, B, boxes) {
  const p = corners(A.levels[0], boxes.map(b => b.slice(0, 4).map(v => v * A.scale))), none = [new Float64Array(0), new Float64Array(0)];
  if (p.length < 40) return none;
  const q = follow(A.levels, B.levels, p), back = follow(B.levels, A.levels, q), P = [], Q = [];
  for (let i = 0; i < p.length; i += 2) if (Math.abs(back[i] - p[i]) < 0.7 && Math.abs(back[i + 1] - p[i + 1]) < 0.7) { P.push(p[i], p[i + 1]); Q.push(q[i], q[i + 1]); }
  if (P.length < 40) return none;
  // a fixed camera moves the whole background by one homography; logos and people disagree with it
  const H = homography(P, Q, 1.5);
  if (!H || H.ok.length < 20 || H.ok.length < 0.35 * P.length / 2) return none;
  const out = v => Float64Array.from(H.ok.flatMap(i => [(v[2 * i] + 0.5) / A.scale - 0.5, (v[2 * i + 1] + 0.5) / A.scale - 0.5]));
  return [out(P), out(Q)];
}
