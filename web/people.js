// Who is who: kit colors, tracks in pitch meters, teams, and the ball. The same method as people.py and minimap.py.
import { Cam, L, median, mul4, nudged, pitchCov, SPOT, W } from "./pitch.js";

export const TEAM_A = 0, TEAM_B = 1, REFEREE = 2, UNKNOWN = 3;
const KIT_GAP = 30, KIT_NOISE = 12, ACCEL = 4, SURE = 0.6, FAINT = 0.3, REACH = 3;
const EDGE = 1, BALL_SCORE = 0.5, FOOT_PX = 2, JITTER_PX = 10, TWIN = 0.4, FLOOR = 0.4, WIDEN = 1.5, SIZE_DOUBT = 0.6;
export const SOLID = 1, HIDE = 3;                                   // meters of error: above SOLID is low confidence, above HIDE is not shown

/** The 1-sigma error to state, from the one the fit works out (set on labeled clips, where 92% lie within twice this). */
export const honest = sigma => Math.hypot(FLOOR, SIZE_DOUBT, WIDEN * sigma);            // the page can't know the pitch's size: as minimap.py without --pitch

export function overlap(a, b) {
  const i = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9);
}

/** Keep the best of boxes [x0, y0, x1, y1, score] that show the same thing. */
export function merge(boxes, limit = 0.6) {
  const keep = [];
  for (const b of [...boxes].sort((p, q) => q[4] - p[4])) if (keep.every(k => overlap(k, b) < limit)) keep.push(b);
  return keep;
}

function lab(r, g, b) {                                             // 0..255 each -> L 0..100, a, b
  const f = v => { v /= 255; return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92; }, h = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  r = f(r); g = f(g); b = f(b);
  const y = 0.212671 * r + 0.71516 * g + 0.072169 * b, fx = h((0.412453 * r + 0.35758 * g + 0.180423 * b) / 0.950456), fy = h(y), fz = h((0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754);
  return [y > 0.008856 ? 116 * fy - 16 : 903.3 * y, 500 * (fx - fy), 200 * (fy - fz)];
}
/** A team's kit, as sameLight stores it, back to a color to draw: "#rrggbb". */
function shirt([l, a, b]) {
  const fy = (l / (2.55 * 0.35) + 16) / 116, h = t => t > 0.2069 ? t ** 3 : (t - 16 / 116) / 7.787, x = 0.950456 * h(fy + a / 500), y = h(fy), z = 1.088754 * h(fy - b / 200);
  const rgb = [[3.240479, -1.53715, -0.498535], [-0.969256, 1.875992, 0.041556], [0.055648, -0.204043, 1.057311]].map(([p, q, r]) => p * x + q * y + r * z);
  return "#" + rgb.map(v => Math.round(255 * Math.min(1, Math.max(0, v > 0.0031308 ? 1.055 * v ** (1 / 2.4) - 0.055 : 12.92 * v)))).map(v => v.toString(16).padStart(2, "0")).join("");
}

/** The two kits as colors to draw on the pitch: each keeps its hue, stronger than under match lighting, and the lighter kit
 *  is drawn clearly lighter, so the teams differ for color-blind eyes too. */
export function dotColors(kits) {
  const unit = 2.55 * 0.35, light = +(kits[1][0] > kits[0][0]);
  return kits.map(([l, a, b], k) => {
    const c = Math.hypot(a, b), more = c > 6 ? Math.max(c, k === light ? 35 : 75) / c : 0;      // a kit with next to no color stays white, grey or black
    return shirt([(k === light ? Math.max(l / unit, 80) : Math.min(50, Math.max(l / unit, 32))) * unit, a * more, b * more]);
  });
}

/** Typical color of shirt, shorts and the grass at the feet (9 numbers: red, green, blue of each), NaN if not visible. */
export function kit(rgba, w, h, box) {
  const [x0, y0, x1, y1] = box.map(Math.trunc), bw = x1 - x0, bh = y1 - y0, out = new Float64Array(9).fill(NaN);
  const cx = Math.max(0, x0), cy = Math.max(0, y0), cw = Math.min(w, x1) - cx, ch = Math.min(h, y1) - cy;
  if (ch < 12 || cw < 5) return out;
  const C = [];                                                     // the box as 24 x 48 pixels
  for (let j = 0; j < 48; j++) for (let i = 0; i < 24; i++) {
    const x = Math.min(cw - 1, Math.max(0, (i + 0.5) * cw / 24 - 0.5)), y = Math.min(ch - 1, Math.max(0, (j + 0.5) * ch / 48 - 0.5)), a = Math.floor(x), b = Math.floor(y), fx = x - a, fy = y - b;
    const p = 4 * ((cy + b) * w + cx + a), q = a < cw - 1 ? 4 : 0, s = b < ch - 1 ? 4 * w : 0;
    C.push([0, 1, 2].map(k => (rgba[p + k] * (1 - fx) + rgba[p + q + k] * fx) * (1 - fy) + (rgba[p + s + k] * (1 - fx) + rgba[p + s + q + k] * fx) * fy));
  }
  const T = C.map(c => lab(...c)), rim = T.filter((_, i) => i % 24 < 2 || i % 24 > 21), beside = [0, 1, 2].map(k => median(rim.map(t => t[k])));
  [[8, 23], [24, 31]].forEach(([a, b], part) => {
    const s = [0, 0, 0];
    let n = 0;
    for (let j = a; j < b; j++) for (let i = 6; i < 18; i++) {
      const t = T[24 * j + i];
      if (Math.hypot((t[0] - beside[0]) * 2.55 * 0.4, t[1] - beside[1], t[2] - beside[2]) > 12) { n++; C[24 * j + i].forEach((v, k) => { s[k] += v; }); }
    }
    if (n > 8) s.forEach((v, k) => { out[3 * part + k] = v / n; });
  });
  const near = [[], [], []];
  for (let y = Math.max(0, y0 + (bh >> 1)); y < Math.min(h, y1 + (bh >> 3)); y++) for (let x = Math.max(0, x0 - (bw >> 1)); x < Math.min(w, x1 + (bw >> 1)); x++) {
    const p = 4 * (y * w + x), r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
    if (g > 1.1 * b && g > 1.04 * r) { near[0].push(r); near[1].push(g); near[2].push(b); }
  }
  if (near[0].length >= 20) near.forEach((v, k) => { out[6 + k] = median(v); });
  return out;
}

/** Kits as Lab colors of shirt and shorts, each as it would look on the shot's typical grass: sun and shade then match. */
function sameLight(frames) {
  const usual = median(frames.flat().map(k => k[7]).filter(v => !Number.isNaN(v)));
  return frames.map(f => f.map(k => {
    const gain = Math.min(3, Math.max(0.3, usual / Math.max(k[7], 1) || 1));
    return [0, 3].flatMap(o => { if (Number.isNaN(k[o])) return [NaN, NaN, NaN]; const t = lab(...[0, 1, 2].map(i => Math.min(255, k[o + i] * gain))); return [t[0] * 2.55 * 0.35, t[1], t[2]]; });
  }));
}
const kitGap = (a, b) => { let s = 0, n = 0; for (let k = 0; k < 6; k++) { const d = a[k] - b[k]; if (!Number.isNaN(d)) { s += d * d; n++; } } return Math.sqrt(s / n); };     // NaN when nothing compares
const middle = kits => [0, 1, 2, 3, 4, 5].map(k => median(kits.map(q => q[k]).filter(v => !Number.isNaN(v))));

/** Pair rows with columns at the lowest total cost: [[row, column], ...]. */
export function assign(C) {
  if (!C.length || !C[0].length) return [];
  if (C.length > C[0].length) return assign(C[0].map((_, j) => C.map(r => r[j]))).map(([a, b]) => [b, a]);
  const n = C.length, m = C[0].length, u = new Float64Array(n + 1), v = new Float64Array(m + 1), p = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    const low = new Float64Array(m + 1).fill(Infinity), used = new Uint8Array(m + 1);
    let j0 = 0;
    p[0] = i;
    do {
      used[j0] = 1;
      let d = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) if (!used[j]) {
        const c = C[p[j0] - 1][j - 1] - u[p[j0]] - v[j];
        if (c < low[j]) { low[j] = c; way[j] = j0; }
        if (low[j] < d) { d = low[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) if (used[j]) { u[p[j]] += d; v[j] -= d; } else low[j] -= d;
      j0 = j1;
    } while (p[j0]);
    for (; j0; j0 = way[j0]) p[j0] = p[way[j0]];
  }
  return [...p].flatMap((i, j) => j && i ? [[i - 1, j - 1]] : []);
}

/** Join detections into tracks, on the pitch and not in the picture. dets[i] = [{x, y, cov, score, kit}]. Sets .id on each
 *  detection that belongs to a track. Predictions and detections are paired at the lowest total cost, sure ones first. */
export function track(dets, fps) {
  const dt = 1 / fps, F = Float64Array.of(1, 0, dt, 0, 0, 1, 0, dt, 0, 0, 1, 0, 0, 0, 0, 1), Ft = Float64Array.of(1, 0, 0, 0, 0, 1, 0, 0, dt, 0, 1, 0, 0, dt, 0, 1), k = 3 * ACCEL ** 2;
  const a = k * dt ** 4 / 4, b = k * dt ** 3 / 2, c = k * dt * dt, Q = [a, 0, b, 0, 0, a, 0, b, b, 0, c, 0, 0, b, 0, c];
  let live = [];
  const done = [];
  dets.forEach((D, i) => {
    for (const t of live) { t.x = [t.x[0] + dt * t.x[2], t.x[1] + dt * t.x[3], t.x[2], t.x[3]]; t.P = mul4(mul4(F, t.P), Ft).map((v, j) => v + Q[j]); }
    const free = new Set(D);
    for (const [lo, hi] of [[SURE, 2], [FAINT, SURE]]) {
      const ds = [...free].filter(d => d.score >= lo && d.score < hi), ts = live.filter(t => t.last < i);
      const cost = ts.map(t => ds.map(d => {
        const xx = t.P[0] + d.cov[0], xy = t.P[1] + d.cov[1], yy = t.P[5] + d.cov[2], det = xx * yy - xy * xy, ex = d.x - t.x[0], ey = d.y - t.x[1];
        const m = (ex * ex * yy - 2 * ex * ey * xy + ey * ey * xx) / det, gap = kitGap(t.kit, d.kit) * Math.sqrt(3);
        return m > 12 || Math.hypot(ex, ey) > 4 ? 1e3 : m + Math.min((Number.isNaN(gap) ? KIT_NOISE : gap) / KIT_NOISE, 4) ** 2 + Math.log(det);
      }));
      for (const [r, q] of assign(cost)) if (cost[r][q] <= 900) {
        const t = ts[r], d = ds[q], xx = t.P[0] + d.cov[0], xy = t.P[1] + d.cov[1], yy = t.P[5] + d.cov[2], det = xx * yy - xy * xy, ex = d.x - t.x[0], ey = d.y - t.x[1], P = t.P;
        const K = [0, 1, 2, 3].map(j => [(P[4 * j] * yy - P[4 * j + 1] * xy) / det, (P[4 * j + 1] * xx - P[4 * j] * xy) / det]);
        t.x = t.x.map((v, j) => v + K[j][0] * ex + K[j][1] * ey);
        t.P = P.map((v, j) => v - K[j >> 2][0] * P[j & 3] - K[j >> 2][1] * P[4 + (j & 3)]);
        t.kit = t.kit.map((v, j) => Number.isNaN(d.kit[j]) ? v : Number.isNaN(v) ? d.kit[j] : 0.9 * v + 0.1 * d.kit[j]);
        t.last = i; t.at.push([i, d]); free.delete(d);
      }
    }
    for (const d of free) if (d.score >= SURE) live.push({ x: [d.x, d.y, 0, 0], P: Float64Array.of(d.cov[0], 0, 0, 0, 0, d.cov[2], 0, 0, 0, 0, 9, 0, 0, 0, 0, 9), kit: d.kit, last: i, at: [[i, d]] });
    done.push(...live.filter(t => i - t.last >= 0.6 * fps));
    live = live.filter(t => i - t.last < 0.6 * fps);
  });
  return join([...done, ...live].filter(t => t.at.length >= 3).map(t => t.at), fps);
}

/** Join pieces of track whose ends fit in place, speed and kit color. */
function join(parts, fps) {
  const ends = at => {
    const one = near => {
      const k = at.filter(([i]) => Math.abs(i - near) <= 0.5 * fps), close = at.filter(([i]) => Math.abs(i - near) <= 0.1 * fps).map(a => a[1]), mt = k.reduce((s, [i]) => s + i / fps, 0) / k.length;
      const v = key => { if (k.length < 5) return 0; let a = 0, b = 0; for (const [i, d] of k) { a += (i / fps - mt) * d[key]; b += (i / fps - mt) ** 2; } return Math.min(9, Math.max(-9, a / b)); };
      return { t: near / fps, x: median(close.map(d => d.x)), y: median(close.map(d => d.y)), vx: v("x"), vy: v("y") };
    };
    return { at, kit: middle(at.map(a => a[1].kit)), first: one(at[0][0]), last: one(at.at(-1)[0]) };
  };
  let out = parts.map(ends);
  while (out.length > 1) {
    const cost = out.map(A => out.map(B => {
      const p = A.last, q = B.first, gap = q.t - p.t, near = Math.min(gap, 1);
      if (A === B || !(gap > 0 && gap < REACH)) return 1e3;
      const miss = Math.hypot(q.x - p.x - (p.vx + q.vx) / 2 * near, q.y - p.y - (p.vy + q.vy) / 2 * near) / (0.8 + 1.5 * gap), g = kitGap(A.kit, B.kit) * Math.sqrt(6) / KIT_GAP, color = Number.isNaN(g) ? 0.5 : g;
      return miss < 2.5 && color < 1 ? miss + 2 * color + gap / REACH : 1e3;
    }));
    const pairs = assign(cost).filter(([a, b]) => cost[a][b] < 900).sort((p, q) => cost[p[0]][p[1]] - cost[q[0]][q[1]]);
    if (!pairs.length) break;
    const [a, b] = pairs[0];
    out[a] = ends([...out[a].at, ...out[b].at]);
    out = out.filter((_, i) => i !== b);
  }
  return out.map(t => t.at);
}

/** The two kits that explain most of the people are the teams. Whoever wears neither is a referee, or a keeper if they
 *  stay by a goal. tracks: [{kit, n, x, y}]; sets .team on each. */
export function assignTeams(tracks) {
  const far = (a, b) => Math.hypot(...a.map((v, k) => v - b[k])), use = tracks.filter(t => t.kit.every(v => !Number.isNaN(v)));
  for (const t of tracks) t.team = UNKNOWN;
  if (use.length < 4) return null;
  const w = use.map(t => Math.min(t.n, 100)), d = use.map(a => use.map(b => far(a.kit, b.kit)));
  let C = null, low = Infinity;
  for (let i = 0; i < use.length; i++) for (let j = i + 1; j < use.length; j++) {
    let s = 0;
    for (let k = 0; k < use.length; k++) s += w[k] * Math.min(d[i][k], d[j][k], KIT_GAP);
    if (s < low) { low = s; C = [use[i].kit, use[j].kit]; }
  }
  for (let it = 0; it < 10; it++) {
    for (const t of use) { const e = C.map(c => far(t.kit, c)); t.team = Math.min(...e) > KIT_GAP ? REFEREE : +(e[1] < e[0]); }
    C = C.map((c, k) => { const own = use.flatMap((t, i) => t.team === k ? [i] : []), n = own.reduce((s, i) => s + w[i], 0); return n ? c.map((_, j) => own.reduce((s, i) => s + w[i] * use[i].kit[j], 0) / n) : c; });
  }
  if (C[0][2] + C[0][5] < C[1][2] + C[1][5]) { C.reverse(); for (const t of use) if (t.team < 2) t.team = 1 - t.team; }   // team B wears the bluer kit
  const mid = [0, 1].map(k => { const own = use.filter(t => t.team === k), n = own.reduce((s, t) => s + t.n, 0); return n ? own.reduce((s, t) => s + t.n * t.x, 0) / n : 52.5; });
  for (const goal of [0, L]) {
    const at = use.filter(t => t.team === REFEREE && Math.abs(t.x - goal) < 20 && Math.abs(t.y - 34) < 18);
    if (!at.length) continue;
    // often seen, close to goal, in a kit unlike either team's; other pieces of track in that kit are keeper too
    const mark = t => t.n * Math.min(...C.map(c => far(t.kit, c))) / (5 + Math.abs(t.x - goal)), keeper = at.reduce((a, b) => mark(b) > mark(a) ? b : a);
    for (const t of at) if (far(t.kit, keeper.kit) < KIT_GAP) t.team = +(Math.abs(mid[1] - goal) < Math.abs(mid[0] - goal));
  }
  return C;
}

/** Pick one ball per frame or none: the cheapest path through the candidates [x, y, score], judged after taking out the
 *  camera's movement. shift(i, u, v) moves a pixel of frame i to frame i+1 with the camera. */
function ballPath(cands, size, fps, shift) {
  const gate = size[0] / 1920 * 60 * 25 / fps, miss = 1.2, back = [];
  let cost = null;
  cands.forEach((c, i) => {
    const own = [...c.map(q => -Math.log(Math.min(1, Math.max(0.02, q[2]))) * 0.5), miss];          // the last state means "not seen"
    if (!cost) { cost = own; back.push(own.map(() => 0)); return; }
    const prev = cands[i - 1].map(q => shift(i - 1, q[0], q[1])), from = [];
    cost = own.map((o, j) => {
      let best = Infinity, at = 0;
      cost.forEach((p, k) => { let t = 0.3; if (k < prev.length && j < c.length) { const d = Math.hypot(prev[k][0] - c[j][0], prev[k][1] - c[j][1]) / gate; t = d < 1 ? d : 1 + 3 * d; } if (p + t < best) { best = p + t; at = k; } });
      from.push(at);
      return best + o;
    });
    back.push(from);
  });
  const out = cands.map(() => null);
  for (let i = cands.length - 1, k = cost ? cost.indexOf(Math.min(...cost)) : 0; i >= 0; i--) { if (k < cands[i].length) out[i] = cands[i][k]; k = back[i][k]; }
  for (let i = 0, a = 0; i <= out.length; i++) if (!out[i]) { if (i - a < 3) out.fill(null, a, i); a = i + 1; }        // too brief to trust
  return out;
}

/** Ball candidates that can be trusted: not weak, not a hand or head, not a painted spot, and not a ball-like thing that
 *  sits at the edge of the pitch for much of the shot. */
function likelyBalls(frames, cams) {
  const n = frames.length, cells = new Map(), key = (x, y) => `${Math.round(x / 2)},${Math.round(y / 2)}`, clip = v => Math.min(500, Math.max(-500, v));
  const all = frames.map((f, i) => f.balls.filter(q => q[2] > BALL_SCORE && !f.people.some(([x0, y0, x1, y1, s]) => s > 0.3 && q[0] > x0 - 4 && q[0] < x1 + 4 && q[1] > y0 - 4 && q[1] < y0 + 0.7 * (y1 - y0))).map(q => {
    cams[i].ground(q[0], q[1]);
    const x = cams[i].x, y = cams[i].y;
    return { q, x, y, edge: Math.min(x, y, L - x, W - y) < 3 };
  }));
  for (const f of all) for (const k of new Set(f.filter(b => b.edge).map(b => key(clip(b.x), clip(b.y))))) cells.set(k, (cells.get(k) ?? 0) + 1);
  const near = b => { let s = 0; const x = Math.round(clip(b.x) / 2), y = Math.round(clip(b.y) / 2); for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) s += cells.get(`${x + i},${y + j}`) ?? 0; return s; };
  return all.map(f => f.filter(b => !([SPOT, L / 2, L - SPOT].some(x => Math.hypot(b.x - x, b.y - 34) < 0.8) || b.edge && near(b) > 0.2 * n)).map(b => b.q));
}

/** Map feet and ball of one calibrated shot to the pitch and follow them. frames: [{people, kits, balls}]. Returns per
 *  frame {people: [{id, team, x, y, sigma, box}], ball: {x, y, sigma, air, u, v} or null}. */
export function locatePeople(frames, c, size, fps) {
  const unit = size[0] / 1920, kits = sameLight(frames.map(f => f.kits)), cams = c.S.map(s => new Cam(s, c.g, size)), near = c.S.map(s => nudged(s, c.g, size));
  const spread = (i, u, v) => { const k = pitchCov(cams[i], near[i], c.cov[i], u, v, Math.hypot(FOOT_PX * unit, c.misfit[i])); return honest(Math.sqrt(k[0] + k[2])); };
  const dets = frames.map((f, i) => f.people.flatMap((b, j) => {
    const u = (b[0] + b[2]) / 2, v = b[3];
    if (b[4] < FAINT || v >= size[1] - 3 || f.people.some(o => o[4] > b[4] && overlap(o, b) > TWIN)) return [];
    cams[i].ground(u, v);
    const x = cams[i].x, y = cams[i].y;
    if (!(x > -EDGE && y > -EDGE && x < L + EDGE && y < W + EDGE)) return [];        // coaches, ball kids and the crowd
    const sigma = spread(i, u, v);
    // from frame to frame the camera's error hardly changes, so following people only has to allow for the feet
    return sigma < HIDE ? [{ x, y, cov: pitchCov(cams[i], near[i], null, u, v, JITTER_PX * unit), score: b[4], kit: kits[i][j], sigma, box: b }] : [];
  }));
  const out = frames.map(() => ({ people: [], ball: null })), about = [];
  track(dets, fps).forEach((at, id) => { if (at.length >= 0.4 * fps) about.push({ id: id + 1, at, kit: middle(at.map(a => a[1].kit)), n: at.length, x: median(at.map(a => a[1].x)), y: median(at.map(a => a[1].y)), sigma: median(at.map(a => a[1].sigma)) }); });
  const C = assignTeams(about);
  out.kits = C && dotColors(C);
  for (const t of about) {
    if (t.team > 1 && t.sigma > SOLID && Math.min(t.x, L - t.x, t.y, W - t.y) < 3) continue;       // in no team's kit and maybe not on the pitch: staff
    for (const [i, d] of t.at) {                                    // a straight-line fit over +/-0.3 s: foot boxes jitter, people don't
      let s = 1e-6, sk = 0, skk = 1e-6, sx = 0, sy = 0, kx = 0, ky = 0;
      for (const [j, e] of t.at) { const k = j - i, w = Math.exp(-0.5 * (k / (0.15 * fps)) ** 2); if (w < 1e-6) continue; s += w; sk += w * k; skk += w * k * k; sx += w * e.x; sy += w * e.y; kx += w * k * e.x; ky += w * k * e.y; }
      const det = s * skk - sk * sk;
      out[i].people.push({ id: t.id, team: t.team, x: (skk * sx - sk * kx) / det, y: (skk * sy - sk * ky) / det, sigma: d.sigma, box: d.box });
    }
  }
  const path = ballPath(likelyBalls(frames, cams), size, fps, (i, u, v) => { cams[i].ray(u, v); cams[i + 1].look(cams[i].dx, cams[i].dy, cams[i].dz); return [cams[i + 1].u, cams[i + 1].v]; });
  const spot = path.map((q, i) => { if (!q) return null; cams[i].ground(q[0], q[1]); return { x: cams[i].x, y: cams[i].y }; }), k = Math.max(1, Math.round(fps * 0.1));
  path.forEach((q, i) => {
    const sigma = q && spread(i, q[0], q[1]);
    if (!q || !(sigma < HIDE)) return;
    const lo = Math.max(0, i - k), hi = Math.min(path.length - 1, i + k), a = spot[lo], b = spot[hi], v = a && b ? Math.hypot(b.x - a.x, b.y - a.y) / (hi - lo) * fps : 0, { x, y } = spot[i];
    // a ball in the air lands too far away when mapped as if on the grass: it seems to fly off or race
    out[i].ball = { x, y, sigma, air: v > 33 || x < -2 || y < -2 || x > L + 2 || y > W + 2, u: q[0], v: q[1] };
  });
  return out;
}

const round = (v, d) => Math.round(v * 10 ** d) / 10 ** d;

/** The result as the page draws it, and as the sample is stored: plain rounded numbers. shots: [{a, b, c, frames}]. */
export function report(shots, size, fps) {
  const frames = [];
  let last = 0;
  const cams = shots.map(({ a, b, c, why, frames: found }) => {
    if (!c) { for (let i = a; i < b; i++) frames.push({ people: [], ball: null }); return { a, b, why }; }
    let top = 0;
    for (const f of found) frames.push({
      people: f.people.map(p => { top = Math.max(top, p.id); return [last + p.id, p.team, round(p.x, 2), round(p.y, 2), round(p.sigma, 2), round((p.box[0] + p.box[2]) / 2, 1), round(p.box[3], 1), round(p.box[2] - p.box[0], 1)]; }),
      ball: f.ball && [round(f.ball.x, 2), round(f.ball.y, 2), round(f.ball.sigma, 2), +f.ball.air, round(f.ball.u, 1), round(f.ball.v, 1)],
    });
    last += top;
    const doubt = c.S.map((s, i) => { const k = pitchCov(new Cam(s, c.g, size), nudged(s, c.g, size), c.cov[i], size[0] / 2, size[1] * 0.6, c.misfit[i]), v = honest(Math.sqrt(k[0] + k[2])); return Number.isFinite(v) ? round(Math.min(v, 99), 2) : 99; });
    return { a, b, g: [...c.g].map(v => round(v, 5)), S: c.S.map(s => [...s].map(v => round(v, 6))), doubt, fitted: c.fitted.map(Number) };
  });
  return { size, fps, shots: cams, frames, teams: shots.find(s => s.frames?.kits)?.frames.kits ?? null };
}
