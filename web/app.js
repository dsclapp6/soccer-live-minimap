// Plays a clip with its tracks, worked out beforehand by make_demo.py, on the footage and on a map of the pitch.
import { makePlayer } from "./player.js";
import { makeGrass, project } from "./grass.js";

const CLIPS = [
  { name: "attack", title: "Open play" },
];
const MARGIN = 4;                                   // meters of grass drawn around the pitch
const TRAIL = 5;                                    // seconds of trail behind the player you follow
const A = 0, B = 1, REF = 2;
const css = getComputedStyle(document.documentElement);
const ink = css.getPropertyValue("--ink").trim();
const COLOR = { [REF]: css.getPropertyValue("--ref").trim(), 3: "#b8bdbf" };
const SMALL = matchMedia("(max-width: 56rem)");       // phones: the footage is cropped to follow the play
const $ = (id) => document.getElementById(id);
const video = $("video"), over = $("over"), map = $("map"), strip = $("strip"), follow = $("follow"), grass = $("grass"), paint = makeGrass(grass);

let clip = null, chosen = null, shape = "space";

// Values at a fractional frame: straight between the two frames around it, or the nearer one if a side is missing.
function at(arr, f) {
  const k = Math.floor(f), w = f - k, p = arr[k], q = arr[k + 1];
  if (p == null) return w > 0.5 && q != null ? q : null;
  if (q == null) return w < 0.5 ? p : null;
  return p + (q - p) * w;
}

function prepare(c) {
  // Each team in its own shirt color, as make_demo.py measured it.
  for (const t of [A, B]) {
    COLOR[t] = c.colors[t];
    $(t === A ? "name-a" : "name-b").textContent = c.teams[t];
    document.querySelector(t === A ? ".dot.a" : ".dot.b").style.background = COLOR[t];
  }
  const count = { [A]: 0, [B]: 0, [REF]: 0, 3: 0 };
  for (const p of c.people) {
    p.label = p.team === REF ? "Referee" : p.team > REF ? `Unsure ${++count[3]}` : `${c.teams[p.team]} ${++count[p.team]}`;
    p.dist = new Float32Array(c.frames);              // meters run up to each frame, while seen
    for (let i = 1; i < c.frames; i++) {
      const ok = p.x[i] != null && p.x[i - 1] != null;
      p.dist[i] = p.dist[i - 1] + (ok ? Math.hypot(p.x[i] - p.x[i - 1], p.y[i] - p.y[i - 1]) / 10 : 0);
    }
  }
  c.byId = new Map(c.people.map((p) => [p.id, p]));
  return c;
}

function fit(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  if (canvas.width !== Math.round(r.width * dpr) || canvas.height !== Math.round(r.height * dpr)) {
    canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr); return true;
  }
  return false;
}

// ---- the map ----
const toMap = (s, x, y) => [(x / 10 + MARGIN) * s, (y / 10 + MARGIN) * s];

function drawPitch(g, s) {
  const [L, W] = clip.pitch;
  g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = Math.max(1, s * 0.15);
  const P = (x, y) => [(x + MARGIN) * s, (y + MARGIN) * s];
  const rect = (x0, y0, x1, y1) => { const [a, b] = P(x0, y0), [c, d] = P(x1, y1); g.strokeRect(a, b, c - a, d - b); };
  rect(0, 0, L, W);
  g.beginPath(); g.moveTo(...P(L / 2, 0)); g.lineTo(...P(L / 2, W)); g.stroke();
  g.beginPath(); g.arc(...P(L / 2, W / 2), 9.15 * s, 0, 7); g.stroke();
  for (const [x0, dir] of [[0, 1], [L, -1]]) {
    rect(Math.min(x0, x0 + dir * 16.5), W / 2 - 20.16, Math.max(x0, x0 + dir * 16.5), W / 2 + 20.16);
    rect(Math.min(x0, x0 + dir * 5.5), W / 2 - 9.16, Math.max(x0, x0 + dir * 5.5), W / 2 + 9.16);
    g.beginPath(); g.arc(...P(x0 + dir * 11, W / 2), 9.15 * s, dir > 0 ? -0.93 : Math.PI - 0.93, dir > 0 ? 0.93 : Math.PI + 0.93); g.stroke();
  }
}

// A keeper: the one of a team nearest its own goal, by a clear 4 m, and within 20 m of it.
function isKeeper(q, field) {
  const goal = clip.defends[q.team] * 10, d = Math.abs(q.x - goal);
  return d < 200 && field.every((o) => o === q || o.team !== q.team || Math.abs(o.x - goal) - d > 40);
}
const outfield = (team, field) => field.filter((q) => q.team === team && !isKeeper(q, field));

// The four deepest outfield players of a team, keeper left out, from one touchline side to the other.
function backLine(team, field) {
  const goal = clip.defends[team] * 10, mine = outfield(team, field).sort((a, b) => Math.abs(a.x - goal) - Math.abs(b.x - goal));
  return mine.length >= 4 ? mine.slice(0, 4).sort((a, b) => a.y - b.y) : [];
}

function hull(pts) {                                  // convex hull, Andrew's monotone chain
  const p = [...pts].sort((a, b) => a.x - b.x || a.y - b.y);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const half = (list) => { const h = []; for (const q of list) { while (h.length >= 2 && cross(h[h.length - 2], h[h.length - 1], q) <= 0) h.pop(); h.push(q); } h.pop(); return h; };
  return [...half(p), ...half([...p].reverse())];
}

// On a phone the footage is shown larger than the stage and slides sideways to keep the play in view.
const pan = { x: 0, f: -9 };
function followPlay(pts, ball, f) {
  const wide = $("stage").clientWidth, shown = video.getBoundingClientRect().width;
  if (!SMALL.matches || shown <= wide + 1) { pan.f = -9; video.style.transform = over.style.transform = grass.style.transform = ""; return; }
  const p = chosen != null && pts.find((q) => q.p.id === chosen && q.u != null);
  const us = pts.filter((q) => q.u != null).map((q) => q.u);
  const aim = p ? p.u : ball.u != null ? ball.u : us.length ? us.reduce((m, u) => m + u / us.length, 0) : clip.size[0] / 2;
  const want = Math.min(0, Math.max(wide - shown, wide / 2 - aim / clip.size[0] * shown));
  pan.x = Math.abs(f - pan.f) > 2 ? want : pan.x + (want - pan.x) * 0.08;   // a jump (seek) moves at once
  pan.f = f;
  video.style.transform = over.style.transform = grass.style.transform = `translateX(${pan.x.toFixed(1)}px)`;
}

function draw(t) {
  if (!clip) return;
  const f = Math.min(t * clip.fps, clip.frames - 1.001), i = Math.round(f);
  const pts = [];
  for (const p of clip.people) {
    const a = at(p.a, f), x = at(p.x, f);
    if (!a || x == null) continue;                    // between two frames, someone just coming or going has no place yet
    pts.push({ p, team: p.team, a, x, y: at(p.y, f), u: at(p.u, f), v: at(p.v, f), h: at(p.h, f) });
  }
  const b = clip.ball, ball = { x: at(b.x, f), y: at(b.y, f), z: at(b.z, f), u: at(b.u, f), v: at(b.v, f), gu: at(b.gu, f), gv: at(b.gv, f), seen: b.seen[i] };
  const owner = clip.owner[i];
  followPlay(pts, ball, f);
  const field = pts.filter((q) => q.team === A || q.team === B), movers = field.map((q) => moving(q, f));
  const last = shape === "line" ? offside(field, ball) : null;
  drawMap(f, pts, ball, owner, movers, last);
  if (paint) { fit(grass); paint(video, { ground: clip.ground[Math.floor(f)].map((v, k) => v + (clip.ground[Math.floor(f) + 1][k] - v) * (f % 1)), players: movers, colors: [COLOR[A], COLOR[B]], pitch: clip.pitch, space: shape === "space", offside: last?.x }); }
  drawOver(pts, ball, owner, f, field);
  drawStrip(t);
  readings(i, pts, ball, owner);
}

// Where a player is and how fast they move, in meters: the speed is taken over 0.8 seconds around now.
function moving(q, f) {
  const k = clip.fps * 0.4, a = Math.max(0, f - k), b = Math.min(clip.frames - 1.001, f + k), p = q.p;
  const x0 = at(p.x, a), x1 = at(p.x, b), known = x0 != null && x1 != null, d = (b - a) / clip.fps * 10;
  return { x: q.x / 10, y: q.y / 10, vx: known ? (x1 - x0) / d : 0, vy: known ? (at(p.y, b) - at(p.y, a)) / d : 0, team: q.team, late: 1.2 * (1 - q.a) };
}

// The offside line of the team defending the half where the players are: its deepest outfield player, or the ball if that is deeper.
function defending(field) {
  const goal = field.reduce((m, q) => m + q.x / field.length, 0) < clip.pitch[0] * 5 ? 0 : clip.pitch[0];
  return field.length ? { goal, team: [A, B].find((t) => clip.defends[t] === goal) } : {};
}
function offside(field, ball) {
  const { goal, team } = defending(field), line = team == null ? [] : backLine(team, field);
  if (!line.length) return null;
  const xs = line.map((q) => q.x / 10).concat(ball.x == null ? [] : ball.x / 10);
  return { x: goal === 0 ? Math.min(...xs) : Math.max(...xs), team };
}

// Who would reach each 2 m square in view first; the same rule as in grass.js.
const small = document.createElement("canvas");
function drawSpace(g, s, movers, view) {
  const [L, W] = clip.pitch, w = Math.ceil(L / 2), h = Math.ceil(W / 2), one = rgb(COLOR[A]), two = rgb(COLOR[B]);
  small.width = w; small.height = h;
  const c = small.getContext("2d"), area = new Path2D(), img = c.createImageData(w, h);
  for (let k = 0; k < view.length; k += 2) area.lineTo(view[k] / 20, view[k + 1] / 20);
  let mine = 0, all = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 99, b = 99;
    for (const p of movers) {
      const t = Math.hypot(p.x + p.vx * 0.7 - x * 2 - 1, p.y + p.vy * 0.7 - y * 2 - 1) / 7 + p.late;
      if (p.team === A) { if (t < a) a = t; } else if (t < b) b = t;
    }
    const j = (y * w + x) * 4, inView = c.isPointInPath(area, x + 0.5, y + 0.5);
    if (inView) { all++; if (a < b) mine++; }
    img.data.set([...(a < b ? one : two), inView ? 135 : 0], j);
  }
  c.putImageData(img, 0, 0);
  g.drawImage(small, MARGIN * s, MARGIN * s, w * 2 * s, h * 2 * s);
  return all ? mine / all : null;
}
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

// A light shirt color is outlined in black so it shows on white and on grass.
const light = (hex) => { const n = parseInt(hex.slice(1), 16); return 0.3 * (n >> 16) + 0.59 * ((n >> 8) & 255) + 0.11 * (n & 255) > 200; };
let share = null;
function drawMap(f, pts, ball, owner, movers, last) {
  fit(map);
  const s = map.width / (clip.pitch[0] + 2 * MARGIN), g = map.getContext("2d");
  g.fillStyle = css.getPropertyValue("--pitch"); g.fillRect(0, 0, map.width, map.height);
  const view = clip.view[Math.round(f)];
  if (view) {                                         // the part of the pitch the camera sees
    g.fillStyle = css.getPropertyValue("--seen"); g.beginPath();
    for (let k = 0; k < view.length; k += 2) g.lineTo(...toMap(s, view[k], view[k + 1]));
    g.fill();
  }
  share = shape === "space" && view ? drawSpace(g, s, movers, view) : null;
  drawPitch(g, s);
  const field = pts.filter((q) => q.team === A || q.team === B);
  if (last) { g.fillStyle = "#ffdb1a"; g.fillRect((last.x + MARGIN) * s - 1, MARGIN * s, Math.max(2, s * 0.3), clip.pitch[1] * s); }
  if (shape === "hull" || shape === "line") {
    for (const team of [A, B]) {
      const line = shape === "hull" ? hull(outfield(team, field)) : backLine(team, field);
      if (line.length < 2) continue;
      g.beginPath();
      for (const q of line) g.lineTo(...toMap(s, q.x, q.y));
      g.strokeStyle = COLOR[team]; g.lineWidth = Math.max(1.5, s * 0.25);
      if (shape === "hull") { g.closePath(); g.globalAlpha = 0.12; g.fillStyle = g.strokeStyle; g.fill(); g.globalAlpha = 1; }
      g.stroke();
    }
  }
  if (chosen != null) {                               // the trail of the player you follow
    const p = clip.byId.get(chosen);
    g.beginPath(); g.strokeStyle = COLOR[p.team]; g.lineWidth = Math.max(1.5, s * 0.3); g.globalAlpha = 0.6;
    for (let k = Math.max(0, Math.floor(f - TRAIL * clip.fps)); k <= f; k++) {
      if (p.x[k] == null) { g.stroke(); g.beginPath(); continue; }
      g.lineTo(...toMap(s, p.x[k], p.y[k]));
    }
    g.stroke(); g.globalAlpha = 1;
  }
  const r = Math.max(3.5, s * 0.9);
  for (const q of pts) {
    const [x, y] = toMap(s, q.x, q.y);
    g.globalAlpha = q.a;
    g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = COLOR[q.team]; g.fill();
    g.lineWidth = Math.max(1, s * 0.15); g.strokeStyle = light(COLOR[q.team]) ? ink : "#fff"; g.stroke();
    if (q.p.id === chosen || q.p.id === owner) {
      g.beginPath(); g.arc(x, y, r * 1.9, 0, 7); g.strokeStyle = "#fff"; g.lineWidth = q.p.id === chosen ? 2.5 : 1.5;
      g.setLineDash(q.p.id === chosen ? [] : [3, 3]); g.stroke(); g.setLineDash([]);
    }
  }
  g.globalAlpha = 1;
  if (ball.x != null) {
    const [x, y] = toMap(s, ball.x, ball.y), up = (ball.z || 0) / 10 * s * 0.6;
    if (up > 1) {                                     // in the air: a shadow on the grass, the ball above it
      g.beginPath(); g.ellipse(x, y, r * 0.7, r * 0.35, 0, 0, 7); g.fillStyle = "rgba(0,0,0,.25)"; g.fill();
      g.beginPath(); g.moveTo(x, y); g.lineTo(x, y - up); g.strokeStyle = "rgba(0,0,0,.35)"; g.lineWidth = 1; g.stroke();
    }
    g.beginPath(); g.arc(x, y - up, r * 0.65, 0, 7); g.fillStyle = "#fff"; g.fill();
    g.lineWidth = Math.max(1.5, s * 0.2); g.strokeStyle = ink; g.setLineDash(ball.seen ? [] : [2, 2]); g.stroke(); g.setLineDash([]);
  }
}

function drawOver(pts, ball, owner, f, field) {
  fit(over);
  const g = over.getContext("2d"), k = over.width / clip.size[0], dpr = devicePixelRatio || 1, labels = [];
  g.clearRect(0, 0, over.width, over.height);
  if (shape === "hull") for (const team of [A, B]) {   // the team's outline, laid on the grass
    const m = clip.ground[Math.round(f)];
    g.beginPath();
    for (const q of hull(outfield(team, field))) { const [u, v] = project(m, q.x / 10, q.y / 10); g.lineTo(u * over.width, v * over.width); }
    g.closePath(); g.strokeStyle = g.fillStyle = COLOR[team]; g.lineWidth = 2 * dpr; g.stroke(); g.globalAlpha = 0.18; g.fill(); g.globalAlpha = 1;
  }
  for (const q of pts) {
    if (q.u == null) continue;
    const w = Math.max(5, (q.h || 40) * 0.28) * k, mine = q.p.id === chosen;
    g.globalAlpha = q.a;
    g.beginPath(); g.ellipse(q.u * k, q.v * k, w, w * 0.32, 0, 0, 7);
    if (mine) { g.lineWidth = 6 * dpr; g.strokeStyle = ink; g.stroke(); }
    g.strokeStyle = COLOR[q.team]; g.lineWidth = (mine ? 3.5 : 2) * dpr; g.stroke();
    if (mine) labels.unshift({ q, text: q.p.label + (q.p.id === owner ? ", on the ball" : "") });
    else if (q.p.id === owner) labels.push({ q, text: `${q.p.label}, on the ball` });
  }
  // Labels above the heads; one that would cover another moves up until it does not.
  g.globalAlpha = 1; g.font = `600 ${13 * dpr}px Mona, sans-serif`; g.textAlign = "center"; g.textBaseline = "alphabetic";
  const placed = [], tall = 17 * dpr;
  for (const { q, text } of labels) {
    const half = g.measureText(text).width / 2 + 4 * dpr, x = Math.min(Math.max(q.u * k, half), over.width - half);
    let y = (q.v - (q.h || 40) * 1.08) * k;
    while (placed.some((o) => Math.abs(o.x - x) < o.half + half && Math.abs(o.y - y) < tall)) y -= tall / 2;
    placed.push({ x, y, half });
    g.lineWidth = 3 * dpr; g.strokeStyle = "rgba(255,255,255,.9)"; g.strokeText(text, x, y);
    g.fillStyle = ink; g.fillText(text, x, y);
  }
  g.globalAlpha = 1;
  if (ball.u != null) {
    if ((ball.z || 0) > 5 && ball.gu != null) {      // above half a meter: a line down to the spot on the grass under it
      g.beginPath(); g.moveTo(ball.u * k, ball.v * k); g.lineTo(ball.gu * k, ball.gv * k);
      g.strokeStyle = "rgba(255,255,255,.7)"; g.lineWidth = 1.5 * dpr; g.setLineDash([3 * dpr, 3 * dpr]); g.stroke(); g.setLineDash([]);
      g.beginPath(); g.ellipse(ball.gu * k, ball.gv * k, 6 * dpr, 2.5 * dpr, 0, 0, 7); g.fillStyle = "rgba(0,0,0,.35)"; g.fill();
    }
    g.beginPath(); g.arc(ball.u * k, ball.v * k, 9 * dpr, 0, 7);
    g.strokeStyle = "#fff"; g.lineWidth = 2 * dpr; g.setLineDash(ball.seen ? [] : [3 * dpr, 3 * dpr]); g.stroke(); g.setLineDash([]);
  }
}

// Which team had the ball through the clip, as a strip under the controls; painted again only when its size changes.
let stripFor = null;
function drawStrip(t) {
  const g = strip.getContext("2d"), n = clip.frames;
  if (fit(strip) || stripFor !== clip) {
    stripFor = clip;
    g.fillStyle = getComputedStyle(strip).getPropertyValue("--shade"); g.fillRect(0, 0, strip.width, strip.height);
    for (let i = 0; i < n; i++) {
      const p = clip.byId.get(clip.owner[i]);
      if (!p || p.team > B) continue;
      g.fillStyle = COLOR[p.team];
      g.fillRect(Math.floor(i / n * strip.width), 0, Math.ceil(strip.width / n) + 1, strip.height);
    }
    strip.base = strip.base || document.createElement("canvas");
    strip.base.width = strip.width; strip.base.height = strip.height;
    strip.base.getContext("2d").drawImage(strip, 0, 0);
  } else g.drawImage(strip.base, 0, 0);
  const dpr = devicePixelRatio || 1, x = Math.round(t * clip.fps / n * strip.width);
  g.fillStyle = css.getPropertyValue("--bright"); g.fillRect(x - 1.5 * dpr, 0, 3 * dpr, strip.height);
}

const SAYS = {
  space: (a, b) => `The grass is painted ${a.toLowerCase()} or ${b.toLowerCase()}, for the team that would reach each spot first from where its players are and how they are moving. Watch a pass open up space.`,
  line: () => "The yellow line runs through the deepest defender, or the ball when it is deeper. Treat a close one as undecided.",
  hull: () => "Each outline runs around a team's outfield players. A tight shape leaves few gaps to pass through.",
  none: () => "A ring marks each player, in the color of their team.",
};
let shownText = {};
function say(id, text) { if (shownText[id] !== text) { $(id).textContent = text; shownText[id] = text; } }

function readings(i, pts, ball, owner) {
  const z = (ball.z || 0) / 10;
  say("now", SAYS[shape](clip.teams[A], clip.teams[B]));
  say("owner", owner >= 0 && clip.byId.has(owner) ? clip.byId.get(owner).label
    : ball.x == null ? "Ball not in view" : z > 1.5 ? `Nobody, ball ${z.toFixed(1)} m up` : "Nobody");
  // The back line of the team defending the half where the players are: how far apart its deepest and highest are.
  const field = pts.filter((q) => q.team === A || q.team === B);
  const { goal: end, team } = defending(field), goal = end * 10;
  const line = team == null ? [] : backLine(team, field), depth = line.map((q) => Math.abs(q.x - goal) / 10);
  say("line-who", team == null ? "Back line" : `${clip.teams[team]} back line`);
  say("line", line.length ? `${(Math.max(...depth) - Math.min(...depth)).toFixed(1)} m deep, ${Math.round(Math.min(...depth))} m from goal` : "Not all four in view");
  say("space", share == null ? "Choose “Space”" : `${clip.teams[A]} ${Math.round(share * 100)}%, ${clip.teams[B]} ${Math.round(100 - share * 100)}%`);
  const p = chosen != null && clip.byId.get(chosen);
  say("who", p ? `Following ${p.label}` : "Following");
  if (!p) { say("speed", "Click a player"); say("run", "–"); return; }
  // Speed over a whole second around now, and only where the player was tracked all through it: far-off spots wobble.
  const k = Math.max(1, Math.round(clip.fps * 0.5)), a = i - k, b = i + k;
  let whole = a >= 0 && b < clip.frames;
  for (let j = a; whole && j <= b; j++) whole = p.x[j] != null && p.a[j] === 1;
  say("speed", p.x[i] == null ? "Out of view" : whole ? `${Math.round(Math.hypot(p.x[b] - p.x[a], p.y[b] - p.y[a]) / 10 / ((b - a) / clip.fps) * 3.6)} km/h` : "Measuring");
  say("run", `${Math.round(p.dist[i])} m`);
}

// ---- picking a player ----
function pick(id) {
  chosen = id;
  follow.value = id == null ? "" : String(id);
  shownText = {};
}

function nearest(f, test) {
  let best = null, bestD = Infinity;
  for (const p of clip.people) {
    if (!at(p.a, f)) continue;
    const d = test(p);
    if (d != null && d < bestD) { bestD = d; best = p.id; }
  }
  return best;
}

over.addEventListener("click", (e) => {
  if (!clip) return;
  const r = over.getBoundingClientRect(), k = clip.size[0] / r.width, x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k, f = player.time * clip.fps;
  pick(nearest(f, (p) => {
    const u = at(p.u, f), v = at(p.v, f), h = at(p.h, f) || 40;
    if (u == null) return null;
    const d = Math.hypot((x - u) / (h * 0.6), (y - (v - h / 2)) / h);
    return d < 1.8 ? d : null;
  }));
});

map.addEventListener("click", (e) => {
  if (!clip) return;
  const r = map.getBoundingClientRect(), s = r.width / (clip.pitch[0] + 2 * MARGIN), f = player.time * clip.fps;
  const x = ((e.clientX - r.left) / s - MARGIN) * 10, y = ((e.clientY - r.top) / s - MARGIN) * 10;
  pick(nearest(f, (p) => { const d = Math.hypot(at(p.x, f) - x, at(p.y, f) - y); return d < 70 ? d : null; }));
});

strip.addEventListener("click", (e) => {
  if (!clip) return;
  const r = strip.getBoundingClientRect();
  video.pause(); player.seek((e.clientX - r.left) / r.width * clip.frames / clip.fps);
});

follow.addEventListener("change", () => pick(follow.value === "" ? null : +follow.value));

$("shape").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  shape = b.dataset.shape;
  for (const o of $("shape").children) o.setAttribute("aria-pressed", o === b);
});

// ---- clips ----
const player = makePlayer({ video, controls: $("controls"), fps: 30, draw });

async function choose(name) {
  for (const b of $("clips").querySelectorAll("button")) b.setAttribute("aria-pressed", b.dataset.name === name);
  clip = null; pick(null);
  const data = fetch(`clips/${name}.json`).then((r) => r.json());
  const ok = await player.load(`clips/${name}.mp4`, { fps: (await data).fps, play: true });
  if (!ok) return;                                    // another clip was chosen meanwhile
  clip = prepare(await data);
  follow.length = 1;
  for (const p of [...clip.people].sort((a, b) => a.team - b.team || a.label.localeCompare(b.label, "en", { numeric: true }))) {
    if (p.team === A || p.team === B) follow.add(new Option(p.label, p.id));
  }
}

$("clips").hidden = CLIPS.length < 2;
$("clips").innerHTML = CLIPS.map((c) => `<li><button type="button" data-name="${c.name}" aria-pressed="false"><img src="clips/${c.name}.jpg" alt="" width="320" height="180">${c.title}</button></li>`).join("");
$("clips").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) choose(b.dataset.name); });
choose(CLIPS[0].name);
