// The full-screen picture: the clip as the camera saw it, tipping over into the map seen from straight above.
// It is one camera move. The video lies on the grass, so it stays where it was filmed as the view swings overhead, and
// the players' markers rise off it and land on the board.
import { MODEL } from "./calibrate.js";
import { SOLID } from "./people.js";
import { L, W } from "./pitch.js";

const EDGE = 4, HIGH = 160, LIFT = 3, TRAIL = 2;      // board around the pitch (m), overhead height (m), marker flight (m), trail (s)
export const FELT = "#2e6b45", PAGE = "#eceeec";
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const smooth = t => t * t * (3 - 2 * t);
const clamp = t => Math.min(1, Math.max(0, t));

const VS = "attribute vec2 p; void main() { gl_Position = vec4(p, 0., 1.); }";
const FS = `precision highp float;
uniform sampler2D clip;
uniform vec2 screen, size, kq;
uniform vec3 eye, at, felt, page;
uniform mat3 view, film;
uniform vec3 lens;
uniform float shown, focal, has;
void main() {
  vec2 px = vec2(gl_FragCoord.x, screen.y - gl_FragCoord.y);
  vec3 ray = view * vec3((px - lens.yz) / lens.x, 1.);
  vec3 c = page;
  if (ray.z > 1e-6) {
    vec2 q = (eye + ray * (-eye.z / ray.z)).xy;
    float board = step(-${EDGE}., q.x) * step(q.x, ${L + EDGE}.) * step(-${EDGE}., q.y) * step(q.y, ${W + EDGE}.);
    c = mix(page, felt * (1. + .05 * mod(floor(q.x / 7.5), 2.)), board);
    vec3 d = film * (vec3(q, 0.) - at);
    if (has > .5 && d.z > 1e-6) {
      vec2 p = focal * d.xy / d.z;
      vec2 u = (p * (1. + kq.x * min(dot(p, p) * kq.y, 4.)) + .5 * size) / size;
      if (u.x >= 0. && u.x <= 1. && u.y >= 0. && u.y <= 1.) {
        c = mix(mix(c, c * 1.1 + .015, board), texture2D(clip, u).rgb, shown);
      }
    }
  }
  gl_FragColor = vec4(c, 1.);
}`;

/** Rotation (rows: right, down, forward) of the camera state s, as in pitch.js. */
function rotation(s) {
  const sp = Math.sin(s[0]), cp = Math.cos(s[0]), st = Math.sin(s[1]), ct = Math.cos(s[1]), sr = Math.sin(s[2]), cr = Math.cos(s[2]), a = -sp * st, b = cp * st;
  return [[cp * cr + a * sr, sp * cr + b * sr, ct * sr], [a * cr - cp * sr, b * cr - sp * sr, ct * cr], [sp * ct, -cp * ct, st]];
}
function quat(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m, t = a + e + i;
  let q;
  if (t > 0) { const s = 2 * Math.sqrt(t + 1); q = [s / 4, (h - f) / s, (c - g) / s, (d - b) / s]; }
  else if (a > e && a > i) { const s = 2 * Math.sqrt(1 + a - e - i); q = [(h - f) / s, s / 4, (b + d) / s, (c + g) / s]; }
  else if (e > i) { const s = 2 * Math.sqrt(1 + e - a - i); q = [(c - g) / s, (b + d) / s, s / 4, (f + h) / s]; }
  else { const s = 2 * Math.sqrt(1 + i - a - e); q = [(d - b) / s, (c + g) / s, (f + h) / s, s / 4]; }
  return q;
}
function matrix([w, x, y, z]) {
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}
function slerp(a, b, t) {
  let d = a.reduce((s, v, i) => s + v * b[i], 0);
  if (d < 0) { b = b.map(v => -v); d = -d; }
  if (d > 0.9995) { const q = a.map((v, i) => v + t * (b[i] - v)), n = Math.hypot(...q); return q.map(v => v / n); }
  const o = Math.acos(d), s = Math.sin(o);
  return a.map((v, i) => (Math.sin((1 - t) * o) * v + Math.sin(t * o) * b[i]) / s);
}

export class Stage {
  constructor(glCanvas, inkCanvas, video) {
    this.c = glCanvas; this.ink = inkCanvas; this.video = video; this.pen = inkCanvas.getContext("2d");
    const gl = this.gl = glCanvas.getContext("webgl", { antialias: false, premultipliedAlpha: false });
    if (!gl) return;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { this.gl = null; return; }
    gl.useProgram(p);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.u = Object.fromEntries(["clip", "screen", "size", "kq", "eye", "at", "felt", "page", "view", "film", "lens", "shown", "focal", "has"].map(n => [n, gl.getUniformLocation(p, n)]));
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.uniform3fv(this.u.felt, rgb(FELT)); gl.uniform3fv(this.u.page, rgb(PAGE));
  }

  /** Size the canvases to the screen. Returns the size in device pixels. */
  fit() {
    const d = Math.min(2, devicePixelRatio || 1), w = Math.round(innerWidth * d), h = Math.round(this.c.getBoundingClientRect().height * d);
    for (const c of [this.c, this.ink]) if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return [w, h];
  }

  /** The screen camera at blend t: 0 is the real camera, filling the screen; 1 is straight above the pitch. */
  view(cam, t, size, [sw, sh]) {
    const R0 = rotation(cam.s), g = cam.g, f0 = R0[2];
    const cover = Math.max(sw / size[0], sh / size[1]), fit = Math.min(sw / size[0], sh / size[1]);
    const zoom = sw / sh > 1.1 ? cover : Math.max(fit, cover * 0.55);           // full screen, but upright phones keep most of a wide clip
    const reach = Math.min(160, -g[2] / Math.max(f0[2], 0.03)), aim = [0, 1, 2].map(i => g[i] + f0[i] * reach);
    const tall = sh > sw * 1.15, R1 = tall ? [[0, -1, 0], [1, 0, 0], [0, 0, 1]] : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const scale = sw / innerWidth, height = Math.max(1, sh - 44 * scale), margin = Math.min(8 * scale, height / 4);
    const room = Math.min((sw - 2 * margin) / ((tall ? W : L) + 2 * EDGE), (height - 2 * margin) / ((tall ? L : W) + 2 * EDGE));
    const e = smooth(t), R = matrix(slerp(quat(R0), quat(R1), e)), mid = [L / 2, W / 2, 0];
    const target = aim.map((v, i) => v + (mid[i] - v) * e), dist = Math.exp(Math.log(reach) + (Math.log(HIGH) - Math.log(reach)) * e);
    const F0 = Math.exp(cam.s[3]) * zoom, F = F0 * Math.exp((Math.log(room * HIGH) - Math.log(F0)) * e), eye = target.map((v, i) => v - R[2][i] * dist);
    const top = Math.min(sh, size[1] * zoom);                                     // a clip shorter than the screen starts at its top
    return { R, eye, F, cx: sw / 2, cy: (top + (height - top) * e) / 2 };
  }

  px(v, x, y, z = 0) {
    const d = [x - v.eye[0], y - v.eye[1], z - v.eye[2]], R = v.R, depth = R[2][0] * d[0] + R[2][1] * d[1] + R[2][2] * d[2];
    if (depth < 0.5) return null;
    return [v.cx + v.F * (R[0][0] * d[0] + R[0][1] * d[1] + R[0][2] * d[2]) / depth, v.cy + v.F * (R[1][0] * d[0] + R[1][1] * d[1] + R[1][2] * d[2]) / depth, v.F / depth];
  }

  /** Draw frame i of result at blend t. cam: {s, g} of this frame, or null when there is no map for it. */
  draw({ cam, t, frame, past, size, teams, fresh, shown = 1 - smooth(clamp((t - 0.15) / 0.7)) }) {
    const [sw, sh] = this.fit(), gl = this.gl, pen = this.pen;
    pen.setTransform(1, 0, 0, 1, 0, 0); pen.clearRect(0, 0, sw, sh);
    if (!cam) t = 0;
    const v = cam ? this.view(cam, t, size, [sw, sh]) : null;
    if (this.video.readyState < 2) {                                            // nothing to show yet: the poster behind shows through
      if (gl) { gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); }
      return;
    }
    if (gl) {
      gl.viewport(0, 0, sw, sh);
      if (fresh) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, this.video);
      const u = this.u;
      gl.uniform2f(u.screen, sw, sh); gl.uniform2f(u.size, ...size); gl.uniform1f(u.shown, shown);
      if (v) {
        const R0 = rotation(cam.s), f = Math.exp(cam.s[3]);
        gl.uniformMatrix3fv(u.view, false, v.R.flat());                         // column-major upload of R gives R transposed
        gl.uniformMatrix3fv(u.film, false, [0, 1, 2].flatMap(c => R0.map(r => r[c])));
        gl.uniform3f(u.lens, v.F, v.cx, v.cy); gl.uniform3fv(u.eye, v.eye); gl.uniform3fv(u.at, cam.g.slice(0, 3));
        gl.uniform1f(u.focal, f); gl.uniform2f(u.kq, cam.g[3] ?? 0, 4 / (size[0] ** 2 + size[1] ** 2)); gl.uniform1f(u.has, 1);
      } else {                                                                   // no camera: show the clip flat, filling the screen
        const k = Math.max(sw / size[0], sh / size[1]);
        gl.uniformMatrix3fv(u.view, false, [1, 0, 0, 0, 1, 0, 0, 0, 1]); gl.uniformMatrix3fv(u.film, false, [1, 0, 0, 0, 1, 0, 0, 0, 1]);
        gl.uniform3f(u.lens, k, sw / 2, sh / 2); gl.uniform3f(u.eye, 0, 0, -1); gl.uniform3f(u.at, 0, 0, -1);
        gl.uniform1f(u.focal, 1); gl.uniform2f(u.kq, 0, 0); gl.uniform1f(u.has, 1); gl.uniform1f(u.shown, 1);
      }
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    } else {                                                                     // no WebGL: the clip flat, fading as the view tips
      const k = Math.max(sw / size[0], sh / size[1]);
      pen.fillStyle = PAGE; pen.fillRect(0, 0, sw, sh);
      pen.globalAlpha = v ? shown : 1; pen.drawImage(this.video, (sw - size[0] * k) / 2, (sh - size[1] * k) / 2, size[0] * k, size[1] * k); pen.globalAlpha = 1;
    }
    if (!v) return;
    this.lines(v, t);
    if (frame) this.players(v, t, frame, past, teams, sw);
  }

  lines(v, t) {
    const pen = this.pen;
    pen.beginPath();
    let last = -1;
    for (let k = 0; k < MODEL.x.length; k++) {
      const p = this.px(v, MODEL.x[k], MODEL.y[k]);
      if (!p) { last = -1; continue; }
      pen[MODEL.id[k] === last ? "lineTo" : "moveTo"](p[0], p[1]); last = MODEL.id[k];
    }
    pen.strokeStyle = `rgba(255,255,255,${0.35 + 0.4 * smooth(t)})`;
    pen.lineWidth = Math.max(1.2, Math.min(3, this.c.width / 900)); pen.stroke();
  }

  /** Markers rise off the clip in turn, from the camera's side outward, and land on the board. Trails follow once landed. */
  players(v, t, frame, past, teams, sw) {
    const pen = this.pen, ppm = this.px(v, L / 2, W / 2)?.[2] ?? 1, unit = Math.max(sw / 1600, 0.7);
    const landed = smooth(clamp((t - 0.55) / 0.45));
    if (landed > 0 && past) {
      for (const [id, pts] of past) {
        const team = frame.people.find(p => p[0] === id)?.[1];
        if (team === undefined) continue;
        this.trail(v, pts, team === 2 ? "#1c2420" : teams[team] ?? "#8a948e", landed * 0.55, unit);
      }
      if (past.ball?.length) this.trail(v, past.ball, "#ffffff", landed * 0.9, unit);
    }
    const order = frame.people.map(p => p[3]).sort((a, b) => b - a);
    for (const [, team, x, y, sigma] of frame.people) {
      const delay = 0.35 * order.indexOf(y) / Math.max(1, order.length - 1), k = clamp((t - delay) / 0.65), up = LIFT * Math.sin(Math.PI * k);
      const ground = this.px(v, x, y), p = this.px(v, x, y, -up);
      if (!p || !ground) continue;
      const r = Math.max(4 * unit, Math.min(14 * unit, 0.95 * ppm) * (0.55 + 0.45 * smooth(k)) * (1 + 0.25 * Math.sin(Math.PI * k)));
      if (up > 0.05) { pen.beginPath(); pen.ellipse(ground[0], ground[1], r * 0.9, r * 0.45, 0, 0, 7); pen.fillStyle = `rgba(10,30,18,${0.25 * Math.sin(Math.PI * k)})`; pen.fill(); }
      const color = team === 2 ? "#1c2420" : teams[team] ?? "#8a948e";
      pen.beginPath(); pen.arc(p[0], p[1], r, 0, 7);
      pen.lineWidth = Math.max(1.5, r * 0.28);
      if (sigma < SOLID) { pen.fillStyle = color; pen.fill(); pen.strokeStyle = "rgba(255,255,255,.9)"; } else {                                                                     // a pale edge keeps an open ring visible on the grass
        const line = pen.lineWidth;
        pen.strokeStyle = "rgba(255,255,255,.8)"; pen.lineWidth = line * 1.9; pen.stroke();
        pen.strokeStyle = color; pen.lineWidth = line;
      }
      pen.stroke();
    }
    const b = frame.ball;
    if (b) {
      const p = this.px(v, b[0], b[1]);
      if (p) { const r = Math.max(5 * unit, Math.min(11 * unit, 0.75 * ppm)); pen.beginPath(); pen.arc(p[0], p[1], r, 0, 7); pen.fillStyle = "#fff"; pen.lineWidth = Math.max(1.5, r * 0.35); pen.strokeStyle = "#0b1f12"; pen.stroke(); if (!(b[3] || b[2] > SOLID)) pen.fill(); }
    }
  }

  /** A smooth path through recent places: midpoints joined by curves, fading toward its tail. */
  trail(v, pts, color, alpha, unit) {
    const pen = this.pen, q = pts.map(([x, y]) => this.px(v, x, y)).filter(Boolean);
    if (q.length < 3) return;
    pen.strokeStyle = color; pen.lineCap = "round"; pen.lineWidth = 2.2 * unit;
    for (let i = 1; i < q.length - 1; i++) {
      const a = [(q[i - 1][0] + q[i][0]) / 2, (q[i - 1][1] + q[i][1]) / 2], b = [(q[i][0] + q[i + 1][0]) / 2, (q[i][1] + q[i + 1][1]) / 2];
      pen.globalAlpha = alpha * i / q.length; pen.beginPath(); pen.moveTo(...a); pen.quadraticCurveTo(q[i][0], q[i][1], ...b); pen.stroke();
    }
    pen.globalAlpha = 1;
  }
}
export { TRAIL };
