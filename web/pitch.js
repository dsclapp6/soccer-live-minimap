// Pitch template, camera model and the little linear algebra they need. The same math as pitch.py.
// World in meters: x along the pitch 0..105, y across it 0 (far) .. 68 (near), z down.
// A shot has one g = [Cx, Cy, Cz, distortion]; each frame has a state s = [pan, tilt, roll, log focal length].

export const L = 105, W = 68, SPOT = 11, R = 9.15;
const LW = 0.06, BOX = 16.5, GOAL_BOX = 5.5, BOX_H = 7.32 / 2 + BOX, GOAL_H = 7.32 / 2 + GOAL_BOX;

/** Points every 0.25 m along every painted line, the direction there, and a line number. */
export function lines(step = 0.25) {
  const m = W / 2, b = BOX_H - LW, g = GOAL_H - LW, o = LW, p = { x: [], y: [], tx: [], ty: [], id: [] };
  const add = (x, y, tx, ty, id) => { p.x.push(x); p.y.push(y); p.tx.push(tx); p.ty.push(ty); p.id.push(id); };
  const half = [[o, o, o, W - o], [o, m - b, BOX - o, m - b], [o, m + b, BOX - o, m + b], [BOX - o, m - b, BOX - o, m + b],
    [o, m - g, GOAL_BOX - o, m - g], [o, m + g, GOAL_BOX - o, m + g], [GOAL_BOX - o, m - g, GOAL_BOX - o, m + g]];
  const seg = [[o, o, L - o, o], [o, W - o, L - o, W - o], [L / 2, o, L / 2, W - o], ...half, ...half.map(([a, c, d, e]) => [L - a, c, L - d, e])];
  seg.forEach(([x0, y0, x1, y1], id) => {
    const len = Math.hypot(x1 - x0, y1 - y0), n = Math.floor(len / step) + 1;
    for (let i = 0; i < n; i++) add(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1), (x1 - x0) / len, (y1 - y0) / len, id);
  });
  const r = R - LW, h = Math.acos((BOX - SPOT) / r);
  [[L / 2, 0, 2 * Math.PI], [SPOT, -h, h], [L - SPOT, Math.PI - h, Math.PI + h]].forEach(([cx, a0, a1], k) => {
    const n = Math.floor(r * (a1 - a0) / step);
    for (let i = 0; i < n; i++) { const a = a0 + (a1 - a0) * i / (n - 1); add(cx + r * Math.cos(a), m + r * Math.sin(a), -Math.sin(a), Math.cos(a), seg.length + k); }
  });
  return Object.fromEntries(Object.entries(p).map(([k, v]) => [k, Float64Array.from(v)]));
}

/** One camera state, ready to map points. Results land in .u .v .z (pixels, depth), .dx .dy .dz (ray) or .x .y (meters). */
export class Cam {
  constructor(s, g, size) {
    const sp = Math.sin(s[0]), cp = Math.cos(s[0]), st = Math.sin(s[1]), ct = Math.cos(s[1]), sr = Math.sin(s[2]), cr = Math.cos(s[2]);
    const a = -sp * st, b = cp * st;
    this.r0 = cp * cr + a * sr; this.r1 = sp * cr + b * sr; this.r2 = ct * sr;
    this.d0 = a * cr - cp * sr; this.d1 = b * cr - sp * sr; this.d2 = ct * cr;
    this.f0 = sp * ct; this.f1 = -cp * ct; this.f2 = st;
    this.f = Math.exp(s[3]); this.g = g; this.k = g[3] ?? 0;
    this.cx = size[0] / 2; this.cy = size[1] / 2; this.q = 4 / (size[0] ** 2 + size[1] ** 2);
  }
  look(dx, dy, dz) {                                                // ray -> pixel
    const z = this.z = dx * this.f0 + dy * this.f1 + dz * this.f2, zs = Math.abs(z) < 1e-6 ? 1e-6 : z;
    const px = this.f * (dx * this.r0 + dy * this.r1 + dz * this.r2) / zs, py = this.f * (dx * this.d0 + dy * this.d1 + dz * this.d2) / zs;
    const c = 1 + this.k * Math.min((px * px + py * py) * this.q, 4);
    this.u = px * c + this.cx; this.v = py * c + this.cy;
  }
  px(x, y, z = 0) { this.look(x - this.g[0], y - this.g[1], z - this.g[2]); }       // point on the pitch -> pixel
  ray(u, v) {
    const a = u - this.cx, b = v - this.cy;
    let x = a, y = b;
    for (let i = 0; i < 6; i++) { const c = 1 + this.k * Math.min((x * x + y * y) * this.q, 4); x = a / c; y = b / c; }
    x /= this.f; y /= this.f;
    this.dx = x * this.r0 + y * this.d0 + this.f0; this.dy = x * this.r1 + y * this.d1 + this.f1; this.dz = x * this.r2 + y * this.d2 + this.f2;
  }
  ground(u, v) {                                                    // pixel -> place on the pitch, NaN above the horizon
    this.ray(u, v);
    const t = this.dz > 1e-4 ? -this.g[2] / this.dz : NaN;
    this.x = this.g[0] + this.dx * t; this.y = this.g[1] + this.dy * t;
  }
}

/** The eight slightly nudged cameras from which numeric derivatives are taken. */
export function nudged(s, g, size, e = 1e-5) {
  return [0, 1, 2, 3].map(i => [1, -1].map(sign => { const q = Float64Array.from(s); q[i] += sign * e; return new Cam(q, g, size); }));
}

/** 2x2 covariance [xx, xy, yy] in m² of a pixel mapped to the pitch: camera uncertainty cov, plus an error of px pixels. */
export function pitchCov(cam, near, cov, u, v, px, e = 1e-5) {
  const J = near.map(([p, m]) => { p.ground(u, v); m.ground(u, v); return [(p.x - m.x) / (2 * e), (p.y - m.y) / (2 * e)]; });
  const K = [[0.5, 0], [0, 0.5]].map(([a, b]) => { cam.ground(u + a, v + b); const x = cam.x, y = cam.y; cam.ground(u - a, v - b); return [x - cam.x, y - cam.y]; });
  let xx = 0, xy = 0, yy = 0;
  if (cov) for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    const c = cov[4 * i + j];
    xx += J[i][0] * c * J[j][0]; xy += J[i][0] * c * J[j][1]; yy += J[i][1] * c * J[j][1];
  }
  for (const [x, y] of K) { xx += x * x * px * px; xy += x * y * px * px; yy += y * y * px * px; }
  return [xx, xy, yy];
}

/** Solve A x = B for n x n A and n x m B (row by row, both left alone). Null when A is singular. */
export function solve(A, B, n, m = 1) {
  const a = Float64Array.from(A), b = Float64Array.from(B);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r * n + c]) > Math.abs(a[p * n + c])) p = r;
    if (!(Math.abs(a[p * n + c]) > 1e-300)) return null;
    if (p !== c) {
      for (let k = 0; k < n; k++) [a[p * n + k], a[c * n + k]] = [a[c * n + k], a[p * n + k]];
      for (let k = 0; k < m; k++) [b[p * m + k], b[c * m + k]] = [b[c * m + k], b[p * m + k]];
    }
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = a[r * n + c] / a[c * n + c];
      if (f) { for (let k = c; k < n; k++) a[r * n + k] -= f * a[c * n + k]; for (let k = 0; k < m; k++) b[r * m + k] -= f * b[c * m + k]; }
    }
  }
  for (let r = 0; r < n; r++) for (let k = 0; k < m; k++) b[r * m + k] /= a[r * n + r];
  return b;
}
const EYE = Float64Array.from({ length: 16 }, (_, i) => +(i % 5 === 0));
export const inv4 = A => solve(A, EYE, 4, 4);
export const mul4 = (A, B) => Float64Array.from({ length: 16 }, (_, i) => { const r = i >> 2, c = i & 3; return A[4 * r] * B[c] + A[4 * r + 1] * B[4 + c] + A[4 * r + 2] * B[8 + c] + A[4 * r + 3] * B[12 + c]; });
export const mulv = (A, x) => Float64Array.from({ length: 4 }, (_, r) => A[4 * r] * x[0] + A[4 * r + 1] * x[1] + A[4 * r + 2] * x[2] + A[4 * r + 3] * x[3]);
export const plus = (A, B, k = 1) => A.map((v, i) => v + k * B[i]);
export const diag4 = d => Float64Array.from({ length: 16 }, (_, i) => i % 5 === 0 ? d[i / 5] : 0);

export function median(a) {
  if (!a.length) return NaN;
  const b = Float64Array.from(a).sort(), m = b.length >> 1;
  return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2;
}
export function percentile(a, p) {
  const b = Float64Array.from(a).sort(), i = p / 100 * (b.length - 1), k = Math.floor(i);
  return b[k] + (b[Math.min(k + 1, b.length - 1)] - b[k]) * (i - k);
}

/** Random numbers that come out the same every time. */
export function dice(seed = 1) {
  let a = seed >>> 0;
  const next = () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  next.normal = () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next());
  return next;
}
