// The camera for every frame of a shot, with an honest uncertainty. The same method as calibrate.py.
import { Cam, diag4, dice, inv4, L, lines, median, mul4, mulv, nudged, percentile, plus, solve, W } from "./pitch.js";
import { blur, homography, shrink } from "./vision.js";

export const MODEL = lines();
const PAINT_PX = 1, FLOW_PX = 0.7, CORR = 150, ROLL = 1.5 * Math.PI / 180;
const DRIFT = diag4([1.5e-4, 1.5e-4, 1e-4, 4e-4].map(v => v * v)), LOST = diag4([0.05, 0.02, 0.01, 0.1].map(v => 1 / (v * v)));
const E = 1e-5;                                                     // how far cameras are nudged for derivatives
export const NO_PITCH = "Not enough of the pitch in view", NO_FIT = "The lines here do not fit a soccer pitch", UNCLEAR = "More than one camera position fits this view";
const KEPT = 0.6;                                                   // share of a frame's match with the paint that has to survive the motion step
const LEAST = 0.1, MARGIN = 0.5, APART = 3;                       // see choose(); the same as calibrate.py

/** Network output (240 patches x 4) -> pitch points X, their pixels uv and errors px; null if it makes no sense. */
export function landmarks(out, size) {
  const X = [], uv = [], err = [];
  for (let j = 0, k = 0; j < 12; j++) for (let i = 0; i < 20; i++, k += 4) if (out[k + 3] > 0) {
    X.push(out[k], out[k + 1]); uv.push((i + 0.5) / 20 * size[0], (j + 0.5) / 12 * size[1]); err.push(Math.exp(Math.min(5, Math.max(-3, out[k + 2]))));
  }
  if (err.length < 12) return null;
  const H = homography(X, uv, size[0] / 40);                        // patches of one flat pitch must agree with one homography
  if (!H || H.ok.length < Math.max(12, 0.4 * err.length)) return null;
  const pick = (a, n) => Float64Array.from(H.ok.flatMap(i => n === 2 ? [a[2 * i], a[2 * i + 1]] : [a[i]]));
  return { X: pick(X, 2), uv: pick(uv, 2), px: Float64Array.from(H.ok, i => {
    const x = X[2 * i], y = X[2 * i + 1], [a, b] = H.to(x + 0.5, y), [c, d] = H.to(x - 0.5, y), [e, f] = H.to(x, y + 0.5), [g, h] = H.to(x, y - 0.5);
    return Math.max(err[i] * Math.sqrt(Math.abs((a - c) * (f - h) - (b - d) * (e - g))), size[0] / 250) * Math.sqrt(Math.max(1, H.ok.length / 6));
  }) };
}

/** Change of camera state that explains the tracked points, and how firmly they say so. */
function stepMotion(s, g, [p, q], size) {
  if (!p.length) return [new Float64Array(4), LOST];
  const n = p.length / 2, rays = new Float64Array(3 * n), c0 = new Cam(s, g, size);
  for (let i = 0; i < n; i++) { c0.ray(p[2 * i], p[2 * i + 1]); rays.set([c0.dx, c0.dy, c0.dz], 3 * i); }
  let x = Float64Array.from(s), A;
  for (let it = 0; it < 4; it++) {
    const c = new Cam(x, g, size), N = nudged(x, g, size, E), b = new Float64Array(4), J = new Float64Array(8);
    A = diag4([1e-3, 1e-3, 1e-3, 1e-3]);
    for (let i = 0; i < n; i++) {
      const dx = rays[3 * i], dy = rays[3 * i + 1], dz = rays[3 * i + 2];
      c.look(dx, dy, dz);
      const ru = q[2 * i] - c.u, rv = q[2 * i + 1] - c.v, w = 1 / (1 + (ru * ru + rv * rv) / FLOW_PX ** 2);
      for (let k = 0; k < 4; k++) { const [a, m] = N[k]; a.look(dx, dy, dz); m.look(dx, dy, dz); J[k] = (a.u - m.u) / (2 * E); J[4 + k] = (a.v - m.v) / (2 * E); }
      for (let a = 0; a < 4; a++) { b[a] += w * (J[a] * ru + J[4 + a] * rv); for (let k = 0; k < 4; k++) A[4 * a + k] += w * (J[a] * J[k] + J[4 + a] * J[4 + k]); }
    }
    x = plus(x, solve(A, b, 4));
  }
  return [plus(x, s, -1), inv4(plus(inv4(A.map(v => v / FLOW_PX ** 2)), DRIFT))];
}

/** Match model lines to paint: model points (index into MODEL), normals, and signed offsets in px (NaN: no paint there). */
function findPaint(s, g, top, size, reach, drop = []) {
  const [w, h] = size, c = new Cam(s, g, size), out = { at: [], nx: [], ny: [], u: [], v: [], off: [] }, n = 2 * reach + 1, prof = new Float64Array(n);
  let run = 0;
  for (let i = 0; i < MODEL.x.length; i++) {
    if (drop.includes(MODEL.id[i])) continue;
    c.px(MODEL.x[i], MODEL.y[i]);
    const u = c.u, v = c.v;
    if (!(c.z > 1 && u > 8 && v > 8 && u < w - 9 && v < h - 9)) continue;
    c.px(MODEL.x[i] + 0.05 * MODEL.tx[i], MODEL.y[i] + 0.05 * MODEL.ty[i]);
    const tx = c.u - u, ty = c.v - v, len = Math.hypot(tx, ty) + 1e-12, before = run;
    run += 5 * len;                                                 // px per 0.25 m step
    if (Math.floor(run / 10) === Math.floor(before / 10)) continue; // thinned out to a sample every 10 px or so
    const nx = -ty / len, ny = tx / len;
    let k = 0, best = -1;
    for (let j = 0; j < n; j++) {
      const o = j - reach, x = u + o * nx, y = v + o * ny, x0 = Math.floor(x), y0 = Math.floor(y);
      let t = 0;
      if (x0 >= 0 && y0 >= 0 && x0 < w - 1 && y0 < h - 1) { const i = y0 * w + x0, fx = x - x0, fy = y - y0; t = (top[i] * (1 - fx) + top[i + 1] * fx) * (1 - fy) + (top[i + w] * (1 - fx) + top[i + w + 1] * fx) * fy; }
      prof[j] = t;
      t *= Math.exp(-0.5 * (o / (0.6 * reach)) ** 2);
      if (t > best) { best = t; k = j; }
    }
    let off = NaN;
    if (prof[k] > 10) {                                             // middle of the stripe around the peak
      let m = 0, mo = 0;
      for (let j = Math.max(0, k - 3); j <= Math.min(n - 1, k + 3); j++) if (prof[j] > 0.4 * prof[k]) { m += prof[j]; mo += prof[j] * (j - reach); }
      off = mo / m;
    }
    out.at.push(i); out.nx.push(nx); out.ny.push(ny); out.u.push(u); out.v.push(v); out.off.push(off);
  }
  return out;
}

/** Normal equations of the paint evidence, and how well model and paint agree. */
function paintTerms(s, g, top, size, reach) {
  const m = findPaint(s, g, top, size, reach), total = m.at.length, A = new Float64Array(16), b = new Float64Array(4);
  const seen = m.off.reduce((l, o, i) => (Number.isNaN(o) || l.push(i), l), []), support = total ? m.off.filter(o => Math.abs(o) < 3).length / total : 0;
  if (seen.length < 8 || support < 0.3 && reach <= 8) return { A, b, support, miss: 0, hits: 0, seen: total };  // what is there isn't our lines
  const N = nudged(s, g, size, E), c = Math.max(1.5, reach / 4), J = new Float64Array(4);
  for (const i of seen) {
    const x = MODEL.x[m.at[i]], y = MODEL.y[m.at[i]], r = m.off[i], w = 10 / CORR / PAINT_PX ** 2 / (1 + (r / c) ** 2) ** 2;   // far outliers lose all pull
    for (let k = 0; k < 4; k++) { const [p, q] = N[k]; p.px(x, y); q.px(x, y); J[k] = (m.nx[i] * (p.u - q.u) + m.ny[i] * (p.v - q.v)) / (2 * E); }
    for (let a = 0; a < 4; a++) { b[a] += w * J[a] * r; for (let k = 0; k < 4; k++) A[4 * a + k] += w * J[a] * J[k]; }
  }
  return { A, b, support, miss: 1.48 * median(seen.map(i => Math.abs(m.off[i]))), hits: seen.length, seen: total };
}

/** The same for landmarks. */
function kpTerms(s, g, kp, size, A, b) {
  if (!kp) return;
  const c = new Cam(s, g, size), N = nudged(s, g, size, E), J = new Float64Array(8);
  for (let i = 0; i < kp.px.length; i++) {
    const x = kp.X[2 * i], y = kp.X[2 * i + 1];
    c.px(x, y);
    const ru = kp.uv[2 * i] - c.u, rv = kp.uv[2 * i + 1] - c.v, w = 1 / kp.px[i] ** 2 / (1 + (ru * ru + rv * rv) / (3 * kp.px[i]) ** 2) ** 2;
    for (let k = 0; k < 4; k++) { const [p, q] = N[k]; p.px(x, y); q.px(x, y); J[k] = (p.u - q.u) / (2 * E); J[4 + k] = (p.v - q.v) / (2 * E); }
    for (let a = 0; a < 4; a++) { b[a] += w * (J[a] * ru + J[4 + a] * rv); for (let k = 0; k < 4; k++) A[4 * a + k] += w * (J[a] * J[k] + J[4 + a] * J[4 + k]); }
  }
}

/** A paint picture as its few non-zero pixels, and back (into a buffer that is used again and again). */
export function pack(top) {
  let n = 0;
  for (let i = 0; i < top.length; i++) if (top[i]) n++;
  const at = new Int32Array(n), v = new Uint8Array(n);
  for (let i = 0, k = 0; i < top.length; i++) if (top[i]) { at[k] = i; v[k++] = top[i]; }
  return { at, v };
}
let sheet = new Uint8Array(0), drawn = null;
export function unpack(p, size) {
  if (sheet.length !== size[0] * size[1]) { sheet = new Uint8Array(size[0] * size[1]); drawn = null; }
  if (drawn === p) return sheet;
  if (drawn) for (const i of drawn.at) sheet[i] = 0;
  for (let k = 0; k < p.at.length; k++) sheet[p.at[k]] = p.v[k];
  drawn = p;
  return sheet;
}

/** The same picture without the turf's own texture. The fibers of artificial turf look like paint everywhere. */
export function withoutTurf(p, size) {
  const top = unpack(p, size), turf = blur(top.map(v => Math.min(v, 30)), ...size, Math.floor(size[0] / 15) >> 1);
  return pack(top.map((v, i) => Math.max(v - 3 * turf[i], 0)));
}

/** Least squares over a chain of frames: A, b hold each frame, D, Q link it to the next. Two sweeps give the solution
 *  and each frame's covariance. */
function solveChain(A, b, D, Q) {
  const n = A.length, zero = () => [new Float64Array(16), new Float64Array(4)];
  const send = (S, t, d, w, sign) => {                              // pass what is known about a frame through the link to its neighbor
    const G = mul4(w, inv4(plus(S, w))), M = plus(w, mul4(G, w), -1), wd = mulv(w, d);
    return [M.map((v, i) => (v + M[4 * (i & 3) + (i >> 2)]) / 2), plus(mulv(G, plus(t, wd, -sign)), wd, sign)];
  };
  const F = [zero()], B = Array(n);
  B[n - 1] = zero();
  for (let i = 0; i < n - 1; i++) F[i + 1] = send(plus(A[i], F[i][0]), plus(b[i], F[i][1]), D[i], Q[i], 1);
  for (let i = n - 2; i >= 0; i--) B[i] = send(plus(A[i + 1], B[i + 1][0]), plus(b[i + 1], B[i + 1][1]), D[i], Q[i], -1);
  const cov = A.map((a, i) => inv4(plus(plus(a, F[i][0]), B[i][0])));
  return [cov.map((c, i) => mulv(c, plus(plus(b[i], F[i][1]), B[i][1]))), cov];
}

/** Broadcast cameras stand 3-60 m up, within ~150 m, and have little distortion. Weak, but a flat telephoto view cannot
 *  separate distance from zoom by itself. */
const prior = g => [Math.log(Math.max(-g[2], 0.1) / 15) / 0.7, Math.log(Math.hypot(g[0] - L / 2, g[1] - W / 2) / 80) / 0.5, (g[3] ?? 0) / 0.05];

/** Fit the shared numbers g (the first ng of them) and one state per frame together: Levenberg-Marquardt with a Cauchy
 *  loss, so outliers pull little. res[j](g, s) gives frame j's misses. A frame's state only touches its own misses, so
 *  the frames are eliminated one by one and only an ng x ng system is left. */
function fitTogether(res, g, S, ng, soft, rounds) {
  const c2 = soft * soft, step = [1e-4, 1e-4, 1e-4, 1e-6], all = (j, g, s) => { const r = res[j](g, s); r.push(s[2] / ROLL); return r; };
  const loss = r => { let t = 0; for (const v of r) t += c2 * Math.log(1 + v * v / c2); return t; };
  const cost = (g, S) => { const t = loss(prior(g)) + S.reduce((t, s, j) => t + loss(all(j, g, s)), 0); return Number.isFinite(t) ? t : Infinity; };
  const slope = (f, x, n, h) => Array.from({ length: n }, (_, i) => { const a = Float64Array.from(x), b = Float64Array.from(x); a[i] += h[i]; b[i] -= h[i]; const p = f(a), q = f(b); return p.map((v, k) => (v - q[k]) / (2 * h[i])); });
  const tiny = [1e-6, 1e-6, 1e-6, 1e-6];
  let now = cost(g, S), damp = 1e-3;
  for (let it = 0; it < rounds; it++) {
    const G = new Float64Array(ng * ng), bg = new Float64Array(ng), parts = [];
    const gather = (r, J, A, b, n) => { for (let k = 0; k < r.length; k++) { const w = 1 / (1 + r[k] * r[k] / c2); for (let a = 0; a < n; a++) { const t = w * J[a][k]; b[a] -= t * r[k]; for (let d = 0; d < n; d++) A[n * a + d] += t * J[d][k]; } } };
    gather(prior(g), slope(prior, g, ng, step), G, bg, ng);
    for (let j = 0; j < S.length; j++) {
      const r = all(j, g, S[j]), J = [...slope(x => all(j, x, S[j]), g, ng, step), ...slope(x => all(j, g, x), S[j], 4, tiny)], n = ng + 4, A = new Float64Array(n * n), b = new Float64Array(n);
      gather(r, J, A, b, n); parts.push([A, b]);
    }
    let better = false;
    while (damp < 1e8) {
      const M = G.map((v, i) => i % (ng + 1) ? v : v * (1 + damp) + 1e-12), v = Float64Array.from(bg), keep = [], n = ng + 4;
      let fine = true;
      for (const [A, b] of parts) {
        const D = new Float64Array(16), R = new Float64Array(4 * (ng + 1));   // own block, then coupling to g and right side
        for (let a = 0; a < 4; a++) { for (let d = 0; d < 4; d++) D[4 * a + d] = A[(ng + a) * n + ng + d] * (a === d ? 1 + damp : 1) + (a === d ? 1e-12 : 0); for (let d = 0; d < ng; d++) R[a * (ng + 1) + d] = A[(ng + a) * n + d]; R[a * (ng + 1) + ng] = b[ng + a]; }
        const X = solve(D, R, 4, ng + 1);
        if (!X) { fine = false; break; }
        keep.push(X);
        for (let a = 0; a < ng; a++) {
          v[a] += b[a];
          for (let d = 0; d < ng; d++) M[ng * a + d] += A[n * a + d] * (a === d ? 1 + damp : 1);
          for (let k = 0; k < 4; k++) { const c = A[(ng + k) * n + a]; v[a] -= c * X[k * (ng + 1) + ng]; for (let d = 0; d < ng; d++) M[ng * a + d] -= c * X[k * (ng + 1) + d]; }
        }
      }
      const dg = fine && solve(M, v, ng);
      if (dg) {
        const g2 = Float64Array.from(g, (x, i) => i < ng ? x + dg[i] : x);
        const S2 = S.map((s, j) => s.map((x, k) => { let t = keep[j][k * (ng + 1) + ng]; for (let d = 0; d < ng; d++) t -= keep[j][k * (ng + 1) + d] * dg[d]; return x + t; }));
        const next = cost(g2, S2);
        if (next < now) { better = now - next > 1e-7 * now; g = g2; S = S2; now = next; damp = Math.max(1e-9, damp / 8); break; }
      }
      damp *= 5;
    }
    if (!better) break;
  }
  return { g, S, cost: now };
}

const spread = (ids, n) => [...new Set(Array.from({ length: Math.min(n, ids.length) }, (_, i, m = Math.min(n, ids.length)) => ids[Math.round(m > 1 ? i * (ids.length - 1) / (m - 1) : 0)]))];
const stats = (a, k) => { let m = 0, v = 0; const n = a.length / 2; for (let i = k; i < a.length; i += 2) m += a[i] / n; for (let i = k; i < a.length; i += 2) v += (a[i] - m) ** 2 / n; return [m, Math.sqrt(v)]; };

/** Camera at C aimed so the landmarks land roughly right. */
function firstGuess(C, { X, uv }, size) {
  const d = [stats(X, 0)[0] - C[0], stats(X, 1)[0] - C[1], -C[2]], s = Float64Array.of(Math.atan2(d[0], -d[1]), Math.atan2(d[2], Math.hypot(d[0], d[1])), 0, Math.log(size[0]));
  const c = new Cam(s, [...C, 0], size), p = [];
  for (let i = 0; i < X.length; i += 2) { c.px(X[i], X[i + 1]); p.push(c.u, c.v); }
  s[3] += Math.log(Math.min(50, Math.max(0.05, (stats(uv, 0)[1] + stats(uv, 1)[1]) / (stats(p, 0)[1] + stats(p, 1)[1]))));
  s[0] -= (stats(uv, 0)[0] - size[0] / 2) / Math.exp(s[3]); s[1] -= (stats(uv, 1)[0] - size[1] / 2) / Math.exp(s[3]);
  return s;
}

const kpMiss = (kp, size, r = []) => (g, s) => {
  const c = new Cam(s, g, size);
  for (let i = 0; i < kp.px.length; i++) { c.px(kp.X[2 * i], kp.X[2 * i + 1]); r.push((c.u - kp.uv[2 * i]) / kp.px[i], (c.v - kp.uv[2 * i + 1]) / kp.px[i]); }
  return r;
};

/** Can a camera stand there? Not on the pitch, not at grass level, not in the clouds; behind the near touchline or
 *  behind a goal (the pitch looks the same from the far side, so that case never comes up). */
const possible = g => -g[2] > 2.5 && -g[2] < 80 && (g[1] > W + 1 || g[1] > -20 && !(g[0] > -1 && g[0] < L + 1));

/** States that fit the landmarks of frames ids best if the camera stands at g. */
function aim(g, kps, ids, size) {
  return new Map(ids.map(i => [i, fitTogether([kpMiss(kps.get(i), size)], g, [firstGuess(g, kps.get(i), size)], 0, 1, 15).S[0]]));
}

/** The n likeliest camera positions, none close to another, and the frames to fit them on. From each place on a coarse
 *  grid the landmarks aim the camera and a quick search snaps it to the paint; how well it snaps ranks the place. */
function starts(kps, tops, size, n = 12) {
  const all = [...kps.keys()].sort((a, b) => a - b), most = Math.max(...all.map(i => kps.get(i).px.length));
  let ids = all.filter(i => kps.get(i).px.length > 0.75 * most);                  // few that agree are often all wrong
  ids = [...new Set(Array.from({ length: 8 }, (_, k) => ids[Math.round(k * (ids.length - 1) / 7)]))];
  const few = ids.filter((_, k) => k % Math.max(1, Math.floor(ids.length / 2)) === 0).slice(0, 2);
  const grid = [10, 23, 45, 85].flatMap(d => [0, 0.25, 0.5, 0.75, 1].flatMap(x => [7, 14, 28].map(h => Float64Array.of(x * L, W + d, -h, 0))));
  for (const x of [-30, L + 30]) for (const y of [0.3, 0.7]) grid.push(Float64Array.of(x, y * W, -14, 0));
  const rank = g => match(g, new Map([...aim(g, kps, few, size)].map(([i, s]) => [i, snap(s, g, unpack(tops[i], size), size, 1)[0]])), tops, kps, size);
  const place = g => { const k = 40 / 12 / Math.max(30, Math.hypot(g[0] - L / 2, g[1] - W / 2)); return [g[0] * k, g[1] * k, 3 * Math.log(-g[2])]; };
  const out = [];
  for (const [, g] of grid.map(g => [rank(g), g]).sort((a, b) => b[0] - a[0]))
    if (out.length < n && out.every(o => Math.hypot(...place(g).map((v, k) => v - place(o)[k])) > 1)) out.push(g);
  return { tries: out.map(g => [g, aim(g, kps, ids, size)]), ids };
}

/** Position and distortion from a few frames: snap each frame to the paint, fit the shared camera, and repeat, because
 *  a better camera lets more frames snap. Touchlines join late: dashed coaching lines and advertising strips run right
 *  beside them and would capture a wide search. Returns g, the states of the frames that fit, and how well. */
async function settle(g, known, tops, kps, size, tell) {
  const reachOf = r => Math.trunc(r * size[0] / 1280);
  let best = null;
  for (const [rnd, reaches] of [[28, 24, 20, 16, 12, 9], [24, 16, 12, 9], [16, 12, 9], []].entries()) {
    const got = new Map();
    for (const [i, s] of known) { got.set(i, snap(s, g, unpack(tops[i], size), size, rnd ? 0.4 : 1)); await tell(); }
    const marks = [...got.values()].map(v => v[1]), top = Math.max(...marks);
    known = new Map([...got].map(([i, v]) => [i, v[0]]));
    let use = new Map([...got].filter(([, v]) => v[1] > 0.85 * top).map(([i, v]) => [i, v[0]]));     // a wrong aim never matches this well
    const score = marks.reduce((a, b) => a + b, 0) / marks.length;
    if (!best || score > best.score) best = { score, g, use, top };
    for (const r of reaches) { [use, g] = fitJointly(use, g, tops, kps, size, reachOf(r), rnd ? [] : [0, 1]); await tell(); }
    for (const [i, s] of use) known.set(i, s);
  }
  ({ g, use: known } = best);
  for (const r of [9, 7, 6, 5, 5]) { [known, g] = fitJointly(known, g, tops, kps, size, reachOf(r)); await tell(); }
  return { g, known, top: best.top };
}

/** How well a camera explains what is seen, 0 to 1: the share of its lines that lie on paint, times the share of the
 *  paint that lies on its lines, less if the landmarks lie elsewhere. A wrong camera can do well at one, not at all. */
function match(g, known, tops, kps, size) {
  const w = 480, q = size[0] / w, h = Math.round(size[1] / q), grow = (m) => { const o = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x]) for (let b = Math.max(0, y - 1); b <= Math.min(h - 1, y + 1); b++) for (let a = Math.max(0, x - 1); a <= Math.min(w - 1, x + 1); a++) o[b * w + a] = 1; return o; };
  let on = 0, lines = 0, told = 0, paint = 0;
  const miss = [];
  for (const [i, s] of known) {
    const small = shrink(unpack(tops[i], size), size[0], size[1], w, h).map(v => Math.min(Math.round(v), 40)), drawn = new Uint8Array(w * h), c = new Cam(s, g, size);
    let last = null;
    for (let k = 0; k < MODEL.x.length; k++) {
      c.px(MODEL.x[k], MODEL.y[k]);
      const u = Math.round(c.u / q), v = Math.round(c.v / q), ok = c.z > 1 && u > 1 && v > 1 && u < w - 2 && v < h - 2;
      if (ok && last && MODEL.id[k] === MODEL.id[k - 1]) {                       // a straight line of pixels to the last point
        const n = Math.max(Math.abs(u - last[0]), Math.abs(v - last[1]));
        for (let t = 0; t <= n; t++) drawn[Math.round(last[1] + (v - last[1]) * t / (n || 1)) * w + Math.round(last[0] + (u - last[0]) * t / (n || 1))] = 1;
      }
      last = ok ? [u, v] : null;
    }
    const lit = grow(small.map(v => v > 10)), near = grow(drawn);
    for (let k = 0; k < w * h; k++) {
      if (drawn[k]) { lines++; on += lit[k]; }
      if (small[k] > 6) { paint += small[k]; if (near[k]) told += small[k]; }
    }
    const kp = kps.get(i), e = [];
    for (let k = 0; k < kp.px.length; k++) { c.px(kp.X[2 * k], kp.X[2 * k + 1]); e.push(Math.hypot(c.u - kp.uv[2 * k], c.v - kp.uv[2 * k + 1])); }
    miss.push(median(e) / size[0]);
  }
  return on / Math.max(lines, 1) * told / Math.max(paint, 1) / (1 + (median(miss) / 0.03) ** 2);
}

/** Typical distance in meters between where two cameras put the same pixels on the pitch. */
function mapsApart(a, b, size) {
  const d = [];
  for (const [i, s] of a.known) {
    if (!b.known.has(i)) continue;
    const p = new Cam(s, a.g, size), q = new Cam(b.known.get(i), b.g, size);
    for (const x of [0.15, 0.4, 0.6, 0.85]) for (const y of [0.45, 0.55, 0.7, 0.85]) {
      p.ground(x * size[0], y * size[1]); q.ground(x * size[0], y * size[1]);
      if (!(Math.abs(p.x - L / 2) < L / 2 + 12 && Math.abs(p.y - W / 2) < W / 2 + 12)) continue;
      const m = Math.hypot(p.x - q.x, p.y - q.y);
      d.push(Number.isNaN(m) ? 99 : m);
    }
  }
  return d.length ? median(d) : 99;
}

/** Fit the camera from many starting points and keep the best: {g, known, top}, or a reason why not. No map when even
 *  the best matches worse than LEAST, or when another whose map lies more than APART meters away matches MARGIN times
 *  as well: a short or shaky clip often fits several wrong cameras about equally. */
async function choose(tops, kps, size, tell) {
  const { tries, ids } = starts(kps, tops, size), found = [];
  for (const [g0, known] of tries) {
    const tried = ids.filter((_, k) => k % 2 === 0), c = await settle(g0, new Map(tried.map(i => [i, known.get(i)])), tops, kps, size, tell);
    if (!possible(c.g) || !c.g.every(Number.isFinite)) continue;
    for (const [i, s] of aim(c.g, kps, tried.filter(i => !c.known.has(i)), size)) c.known.set(i, snap(s, c.g, unpack(tops[i], size), size, 1)[0]);       // judge every camera on the same frames
    found.push({ ...c, q: match(c.g, c.known, tops, kps, size) });
  }
  const best = found.reduce((a, b) => b.q > (a?.q ?? -1) ? b : a, null);
  if (!best || !(best.q >= LEAST)) return NO_FIT;
  if (found.some(c => c.q > MARGIN * best.q && mapsApart(best, c, size) > APART)) return UNCLEAR;
  return settle(best.g, aim(best.g, kps, ids, size), tops, kps, size, tell);         // once more, on all the frames
}

/** Try many aims near s and keep the one whose lines lie best on paint: [state, share of its visible line with paint]. */
function snap(s, g, top, size, wide, tries = 400) {
  const w = 480, q = size[0] / w, h = Math.round(size[1] / q), small = shrink(top, size[0], size[1], w, h), d = new Float32Array(w * h), rnd = dice(1);
  for (let i = 0; i < w * h; i++) d[i] = small[i] >= 12 ? 0 : 1e6;
  for (const back of [false, true]) for (let n = 0; n < w * h; n++) {            // distance to the nearest paint, in two sweeps
    const i = back ? w * h - 1 - n : n, x = i % w, k = back ? -1 : 1, a = back ? x < w - 1 : x > 0, b = back ? x > 0 : x < w - 1, up = i - k * w, has = up >= 0 && up < w * h;
    if (a) d[i] = Math.min(d[i], d[i - k] + 1);
    if (has) { d[i] = Math.min(d[i], d[up] + 1); if (a) d[i] = Math.min(d[i], d[up - k] + 1.4); if (b) d[i] = Math.min(d[i], d[up + k] + 1.4); }
  }
  for (let i = 0; i < w * h; i++) d[i] = d[i] > 12 ? 0 : Math.exp(-((d[i] / 3) ** 2));
  let best = -1;
  for (const reach of [wide, wide / 2, wide / 4, wide / 10]) {
    const base = s, f = Math.exp(base[3]), sd = [100 / f, 50 / f, 0.01, 0.08];
    best = -1;
    for (let t = 0; t < tries; t++) {
      const x = t ? base.map((v, k) => v + rnd.normal() * reach * sd[k]) : base, c = new Cam(x, g, size);
      let sum = 0, n = 0;
      for (let i = 0; i < MODEL.x.length; i += 4) {
        c.px(MODEL.x[i], MODEL.y[i]);
        const u = c.u / q, v = c.v / q;
        if (c.z > 1 && u > 2 && v > 2 && u < w - 3 && v < h - 3) { n++; sum += d[Math.floor(v) * w + Math.floor(u)]; }
      }
      sum /= Math.max(n, 40);                                       // a few lucky points are not enough
      if (sum > best) { best = sum; s = x; }
    }
  }
  return [s, best];
}

/** One round on a few frames: match paint, then fit position, distortion and those frames' states together. */
function fitJointly(S, g, tops, kps, size, reach, drop = []) {
  const ids = [...S.keys()].sort((a, b) => a - b), w = Math.sqrt(10 / CORR) / PAINT_PX;
  const res = ids.map(i => {
    const m = findPaint(S.get(i), g, unpack(tops[i], size), size, reach, drop), ok = m.at.map((_, k) => k).filter(k => !Number.isNaN(m.off[k])), kp = kps.get(i);
    const u = ok.map(k => m.u[k] + m.off[k] * m.nx[k]), v = ok.map(k => m.v[k] + m.off[k] * m.ny[k]);
    return (g, s) => {
      const c = new Cam(s, g, size), r = ok.map((k, j) => { c.px(MODEL.x[m.at[k]], MODEL.y[m.at[k]]); return ((c.u - u[j]) * m.nx[k] + (c.v - v[j]) * m.ny[k]) * w; });
      return kp ? kpMiss(kp, size, r)(g, s) : r;
    };
  });
  const fit = fitTogether(res, g, ids.map(i => S.get(i)), 4, Math.max(1, reach / 8), 40);
  return [new Map(ids.map((i, j) => [i, fit.S[j]])), fit.g];
}

/** The state that, with globals g2, shows the pitch where s showed it with globals g. */
function rebase(s, g, g2, size) {
  const c = new Cam(s, g, size), P = [];
  for (let j = 0; j < 5; j++) for (let i = 0; i < 6; i++) {
    const u = (0.05 + 0.18 * i) * size[0], v = (0.3 + 0.1625 * j) * size[1];
    c.ground(u, v);
    if (Math.abs(c.x - 52.5) < 80 && Math.abs(c.y - 34) < 60) P.push([u, v, c.x, c.y]);
  }
  if (P.length < 4) return s;
  for (let it = 0; it < 6; it++) {
    const c = new Cam(s, g2, size), N = nudged(s, g2, size, E), A = diag4([1e-9, 1e-9, 1e-9, 1e-9]), b = new Float64Array(4);
    for (const [u, v, x, y] of P) {
      c.px(x, y);
      const J = N.map(([p, m]) => { p.px(x, y); m.px(x, y); return [(p.u - m.u) / (2 * E), (p.v - m.v) / (2 * E)]; });
      for (let a = 0; a < 4; a++) { b[a] += J[a][0] * (u - c.u) + J[a][1] * (v - c.v); for (let k = 0; k < 4; k++) A[4 * a + k] += J[a][0] * J[k][0] + J[a][1] * J[k][1]; }
    }
    s = plus(s, solve(A, b, 4));
  }
  return s;
}

/** Frames where plenty of line should be in view but far less of it lies on paint than in the shot's good frames. */
const mismatched = q => { const p = 0.6 * percentile(q.map(t => t.support), 80); return q.map(t => t.seen >= 30 && t.support < p); };

/** Of those, the ones that no unbroken run of links ties to a good frame. The others are only blurred. */
function cutOff(poor, strain) {
  const tied = poor.map(p => !p);
  for (let i = 0; i < poor.length - 1; i++) tied[i + 1] ||= tied[i] && strain[i] < 6;
  for (let i = poor.length - 2; i >= 0; i--) tied[i] ||= tied[i + 1] && strain[i] < 6;
  return tied.map(t => !t);
}

const swap = ([p, q]) => [q, p];

/** Refit lost frames stepping outwards from the good ones: follow the motion, then look for the paint again. */
function walk(S, g, lost, tops, flows, size, enough) {
  const n = S.length, best = lost.map(l => l ? 0 : Infinity);
  const go = (i, j, link) => {
    if (!(best[i] > 0 && best[j] < Infinity)) return;
    const guess = plus(S[i], stepMotion(S[i], g, link, size)[0]), [s, v] = snap(guess, g, unpack(tops[j], size), size, 0.4, 150), fine = v > enough;
    if ((fine ? v : 0.01) > best[j]) { S[j] = fine ? s : guess; best[j] = fine ? v : 0.01; }
  };
  for (let i = 0; i < n - 1; i++) go(i, i + 1, flows[i]);
  for (let i = n - 1; i > 0; i--) go(i, i - 1, swap(flows[i - 1]));
}

/** Fit all frames together: paint and landmarks hold each frame, background motion links it to the next. */
async function chain(S, g, tops, flows, kps, size, reaches, tell, refit = []) {
  const n = S.length, scale = size[0] / 1280;
  let terms, links, cov, D;
  for (let it = 0; it < reaches.length; it++) {
    const reach = Math.trunc(reaches[it] * scale);
    terms = [];
    for (let i = 0; i < n; i++) {
      const t = paintTerms(S[i], g, unpack(tops[i], size), size, reach), k = 1 / Math.max(1, (t.miss / PAINT_PX) ** 2);      // a visible misfit must cost confidence
      t.A = t.A.map(v => v * k); t.b = t.b.map(v => v * k);
      kpTerms(S[i], g, kps.get(i), size, t.A, t.b);
      t.A[10] += 1 / ROLL ** 2; t.b[2] -= S[i][2] / ROLL ** 2;
      for (let a = 0; a < 16; a += 5) t.A[a] += 1e-2;
      terms.push(t);
      if (i % 25 === 24) await tell();
    }
    if (it === 0 || it === reaches.length - 1 || reaches[it] !== reaches[it - 1]) links = flows.map((f, i) => stepMotion(S[i], g, f, size));
    D = links.map((l, i) => plus(plus(S[i], l[0]), S[i + 1], -1));
    const [step, c] = solveChain(terms.map(t => t.A), terms.map(t => t.b), D, links.map(l => l[1]));
    cov = c;
    S = S.map((s, i) => s.map((v, k) => v + Math.min(0.2, Math.max(-0.2, step[i][k]))));
    const hits = terms.map(t => t.hits);
    if (refit.includes(it) && Math.max(...hits) > 40) {             // the shared camera again, on the frames with most paint
      const enough = median(hits) * 0.8, pick = spread(hits.flatMap((h, i) => h > enough ? [i] : []), 16);
      const g2 = fitJointly(new Map(pick.map(i => [i, S[i]])), g, tops, kps, size, reach)[1];
      S = S.map(s => rebase(s, g, g2, size)); g = g2;
    }
    await tell();
  }
  return { S, g, cov, terms, strain: D.map((d, i) => { const w = mulv(links[i][1], d); return d.reduce((t, v, k) => t + v * w[k], 0); }) };
}

/** tops: packed paint pictures, flows: matches from frame i to i+1, kps: Map(frame -> landmarks), tell: called now and
 *  then so the caller can show progress. Returns g, S, cov, misfit, fitted per frame, or {why} when no camera can be trusted. */
export async function calibrateShot(tops, flows, kps, size, tell = async () => {}) {
  if (!kps.size) return { why: NO_PITCH };
  const c = await fitShot(tops, flows, kps, size, tell);
  return c.why === NO_FIT ? fitShot(tops.map(t => withoutTurf(t, size)), flows, kps, size, tell) : c;
}

/** One attempt of calibrateShot(). */
async function fitShot(tops, flows, kps, size, tell) {
  const n = tops.length, scale = size[0] / 1280, found = await choose(tops, kps, size, tell);
  if (typeof found === "string") return { why: found };
  const { g, known, top } = found;
  const supportOf = (i, s, g) => paintTerms(s, g, unpack(tops[i], size), size, Math.floor(5 * scale)).support;
  const before = [...known].map(([i, s]) => [i, supportOf(i, s, g)]);          // placed by the paint alone, before motion had a say
  let S = Array(n).fill(null);
  for (const [i, s] of known) S[i] = s;
  for (let i = 0; i < n - 1; i++) if (S[i] && !S[i + 1]) S[i + 1] = plus(S[i], stepMotion(S[i], g, flows[i], size)[0]);
  for (let i = n - 1; i > 0; i--) if (S[i] && !S[i - 1]) S[i - 1] = plus(S[i], stepMotion(S[i], g, swap(flows[i - 1]), size)[0]);
  let c = await chain(S, g, tops, flows, kps, size, [12, 8, 6], tell, [1, 2]);
  const poor = mismatched(c.terms);
  if (poor.includes(true) && poor.includes(false)) {
    walk(c.S, c.g, poor, tops, flows, size, 0.75 * top);
    c = await chain(c.S, c.g, tops, flows, kps, size, [12, 8, 6], tell);
  }
  c = await chain(c.S, c.g, tops, flows, kps, size, [5, 5, 5], tell);
  const support = c.terms.map(t => t.support), miss = c.terms.map(t => t.miss), bad = mismatched(c.terms), cut = cutOff(bad, c.strain), low = 0.25 * percentile(support, 80);
  const lost = bad.map((b, i) => cut[i] || b && support[i] < low), usual = median(miss.filter((_, i) => support[i] > 0.3));
  // one false motion reading can drag all the frames on one side of it off the lines, so hide what lies nearest to those
  const dragged = before.map(([i, v]) => supportOf(i, c.S[i], c.g) < KEPT * v);
  lost.forEach((_, i) => { if (dragged[before.reduce((b, [j], k) => Math.abs(j - i) < Math.abs(before[b][0] - i) ? k : b, 0)]) lost[i] = true; });
  if (!possible(c.g)) return { why: NO_FIT };
  lost.forEach((l, i) => { if (l) for (let a = 0; a < 16; a += 5) c.cov[i][a] += 0.01; });            // claim nothing there
  const fitted = support.map((s, i) => s > 0.3 && miss[i] < 4 * scale && !lost[i]);
  if (!fitted.includes(true)) return { why: NO_FIT };
  return { g: c.g, S: c.S, cov: c.cov, support, fitted,
    misfit: support.map((s, i) => Math.max(1, s > 0.3 ? miss[i] : Number.isNaN(usual) ? 10 : usual)) };
}
