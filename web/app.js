// The page: plays a clip full screen, tips it over into the map, and makes the map for a visitor's own clip.
import { NO_PITCH, UNCLEAR } from "./calibrate.js";
import { HIDE } from "./people.js";
import { Stage, TRAIL } from "./stage.js";

const $ = id => document.getElementById(id);
const FILES = { "ort/webgpu.wasm.gz": 7101248, "ort/cpu.wasm.gz": 3792479, "models/detector.onnx": 21127999, "models/pitchnet.onnx": 3096132 };
const WIDE = 1280, RUN = 10, NET_EVERY = 1 / 6;     // longest side in pixels, frames a thread gets at a time, seconds between looks of the pitch network
const phone = matchMedia("(pointer: coarse)").matches && Math.min(screen.width, screen.height) < 820;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

const video = $("video"), stage = new Stage($("gl"), $("ink"), video);
let src = null, result = null, job = null, threads = null, picks = 0, tip = 0, aim = null, fresh = true, held = false;

// ---------- reading a clip ----------

const wait = ms => new Promise(ok => setTimeout(ok, ms));
const once = (el, name, ms = 15000) => new Promise((ok, no) => {
  const stop = () => { clearTimeout(timer); el.removeEventListener(name, good); el.removeEventListener("error", bad); };
  const good = () => { stop(); ok(); }, bad = () => { stop(); no(new Error("unreadable")); }, timer = setTimeout(bad, ms);
  el.addEventListener(name, good); el.addEventListener("error", bad);
});

async function open(url) {
  video.loop = false; video.preload = "auto"; video.src = url; video.load();
  const loaded = once(video, "loadeddata", 20000), nudge = video.play().then(() => video.pause(), e => { if (e.name === "NotSupportedError") video.dispatchEvent(new Event("error")); });
  await loaded;                                     // Safari may not load a file before it is asked to play it
  await Promise.race([nudge, wait(1000)]);
  video.pause(); video.currentTime = 0;
  if (!isFinite(video.duration)) { video.currentTime = 1e7; await once(video, "seeked").catch(() => {}); }        // some recorders leave the length out
  if (!video.videoWidth) throw new Error("unreadable");
  return { url, w: video.videoWidth, h: video.videoHeight, duration: isFinite(video.duration) ? video.duration : video.currentTime };
}

/** Frames per second, and when a frame starts, from playing a moment of it. */
async function rhythm(from) {
  if (!("requestVideoFrameCallback" in video)) return { fps: 25, phase: 0 };
  const t = [];
  video.currentTime = from;
  await once(video, "seeked");
  const heard = new Promise(ok => { const next = (_, m) => { t.push(m.mediaTime); t.length < 14 ? video.requestVideoFrameCallback(next) : ok(); }; video.requestVideoFrameCallback(next); });
  try { video.playbackRate = 0.5; await video.play(); await Promise.race([heard, wait(2500)]); } catch { /* not allowed to play: use the usual rate */ }
  video.pause(); video.playbackRate = 1;
  const gaps = t.slice(1).map((v, i) => v - t[i]).filter(g => g > 0.004).sort((a, b) => a - b), gap = gaps[gaps.length >> 2];      // a slow device skips some
  const fps = gap ? [24, 25, 30, 48, 50, 60, 1 / gap].find(f => Math.abs(1 / f - gap) < 0.0009 || f === 1 / gap) : 25;
  return { fps: fps < 20 ? 25 : Math.min(120, fps), phase: t[0] ?? 0 };      // under 20 means the browser skipped frames, not a slow video
}

const sheet = document.createElement("canvas"), pen = sheet.getContext("2d");
/** The picture at time t, drawn on `sheet`. */
async function grab(t) {
  const shown = "requestVideoFrameCallback" in video ? new Promise(ok => video.requestVideoFrameCallback(ok)) : null, there = once(video, "seeked");
  video.currentTime = Math.min(t, video.duration - 0.001);
  await there;
  if (shown) await Promise.race([shown, wait(150)]);         // the new frame can arrive a moment after "seeked"
  pen.drawImage(video, 0, 0, sheet.width, sheet.height);
}

// ---------- threads ----------

class Thread {
  constructor() {
    this.worker = new Worker("worker.js", { type: "module" }); this.waiting = [];
    this.worker.onmessage = ({ data }) => { if ("tell" in data) return this.waiting[0]?.tell?.(data.tell); const w = this.waiting.shift(); "fail" in data ? w?.no(new Error(data.fail)) : w?.ok(data.ok); };
    this.worker.onerror = () => { for (const w of this.waiting.splice(0)) w.no(new Error("broken")); };
  }
  ask(message, move = [], tell) { return new Promise((ok, no) => { this.waiting.push({ ok, no, tell }); this.worker.postMessage(message, move); }); }
  end() { this.worker.terminate(); for (const w of this.waiting.splice(0)) w.no(new Error("stopped")); }
}

async function engine(cpuOnly = new URLSearchParams(location.search).has("cpu")) {
  if (threads) return;
  const net = new Thread();
  threads = { net, eyes: [], solver: null, gpu: false };
  try {
    threads.gpu = (await net.ask({ job: "load", cpuOnly, sizes: FILES }, [], share => progress(0.05 * share, "Loading the networks, about 30 MB."))).gpu;
  } catch (e) {
    quit();
    if (cpuOnly || e.message === "stopped") throw e;
    return engine(true);                            // some graphics drivers load a network and then fail to run it
  }
  const spare = Math.max(1, Math.min(phone ? 2 : 6, (navigator.hardwareConcurrency || 4) - (threads.gpu ? 2 : 4)));
  threads.eyes = Array.from({ length: spare }, () => new Thread());
  threads.solver = new Thread();
}
function quit() { if (threads) for (const t of [threads.net, threads.solver, ...threads.eyes]) t?.end(); threads = null; }

// ---------- making the map ----------

const message = $("message"), intro = message.textContent;
function say(text = intro) {
  if (message.textContent !== text) message.textContent = text;
}
function progress(share, text) {
  $("bar").hidden = false;
  $("bar").firstElementChild.style.transform = `scaleX(${share})`;
  $("bar").setAttribute("aria-valuenow", Math.round(100 * share));
  say(text);
}
const left = s => s > 90 ? `about ${Math.round(s / 60)} minutes left` : s > 8 ? `about ${Math.ceil(s / 5) * 5} seconds left` : "almost there";

async function run(start, seconds) {
  const mine = job = { stop: false };
  video.pause(); result = null; setTip(0, false);
  $("here").hidden = true;
  document.body.classList.add("busy");
  try {
    progress(0, "Getting ready.");
    await engine();
    const { net, eyes, solver, gpu } = threads, beat = await rhythm(start);
    // half the frames are enough to follow people; slow devices also get smaller pictures
    const step = Math.max(1, Math.round(beat.fps / (gpu && !phone ? 25 : 12.5))), fps = beat.fps / step, k = Math.min(1, (phone ? 960 : WIDE) / Math.max(src.w, src.h));
    const size = [Math.round(src.w * k), Math.round(src.h * k)], first = Math.ceil((start - beat.phase) * beat.fps - 0.01), time = i => beat.phase + (first + i * step + 0.5) / beat.fps;
    let n = 0;
    while (n < seconds * fps && time(n) < src.duration) n++;
    if (n < 3) throw new Error("short");
    [sheet.width, sheet.height] = size;
    const got = Array(n), kps = new Map(), every = Math.max(1, Math.round(NET_EVERY * fps)), began = performance.now(), open = new Set();
    let done = 0, failed = null;
    const eye = i => eyes[Math.floor(i / RUN) % eyes.length];
    for (let i = 0; i < n && !mine.stop; i++) {
      try { await grab(time(i)); } catch (e) { if (i < 3) throw e; n = got.length = i; break; }       // the file breaks off here: map what came before
      if (!i && !pen.getImageData(0, 0, 1, 1).data[3]) throw new Error("unreadable");      // nothing drawn: the workers would reuse the last clip
      const [a, b, c] = await Promise.all([createImageBitmap(sheet), createImageBitmap(sheet), (i + 1) % RUN === 0 && eye(i + 1) !== eye(i) ? createImageBitmap(sheet) : null]);
      const one = (async () => {
        const found = await net.ask({ job: "detect", im: a }, [a]), withNet = i % every === 0;
        const seen = eye(i).ask({ job: "look", im: b, people: found.people, first: i === 0, withNet }, [b]);
        if (c) eye(i + 1).ask({ job: "look", im: c, people: found.people, warm: true }, [c]).catch(() => {});
        const r = await seen;
        if (r.net) { const marks = await net.ask({ job: "landmarks", x: r.net, size }, [r.net.buffer]); if (marks) kps.set(i, marks); }
        got[i] = { ...r, net: null, ...found };
        done++;
        if (!mine.stop) { progress(0.05 + 0.75 * done / n, `Finding the players, ${left((performance.now() - began) / done * n * (1 - done / n) / 1000 / 0.8)}.`); fresh = true; draw(); }
      })().catch(e => { failed ??= e; }).finally(() => open.delete(one));
      open.add(one);
      while (open.size > eyes.length + 2) await Promise.race(open);         // don't pile up frames in memory
      if (failed) throw failed;
    }
    if (mine.stop) return;
    await Promise.all(open);
    if (failed) throw failed;
    const cuts = [0, ...got.flatMap((g, i) => g.cut ? [i] : []), n], shots = cuts.slice(1).map((b, j) => {
      const a = cuts[j], part = got.slice(a, b);
      return { a, b, tops: part.map(g => g.top), flows: part.slice(1).map(g => g.flow), kps: new Map([...kps].filter(([i]) => i >= a && i < b).map(([i, v]) => [i - a, v])), frames: part.map(({ people, kits, balls }) => ({ people, kits, balls })) };
    });
    const move = got.flatMap(g => [g.top.at.buffer, g.top.v.buffer]), crowd = got.reduce((s, g) => s + g.people.filter(p => p[4] > 0.5).length, 0) / n;
    const expect = n * 11 / 25 + 300;               // how often the solver reports back on a typical shot
    const r = await solver.ask({ job: "solve", shots, size, fps }, move, k => progress(0.8 + 0.2 * (1 - Math.exp(-1.5 * k / expect)), "Fitting the camera."));
    if (mine.stop) return;
    r.start = time(0);
    show(r, crowd);
  } catch (e) {
    if (mine.stop || e.message === "stopped") return;
    mine.stop = true;
    if (e.message === "unreadable") return unreadable();
    say(e.message === "short" ? start ? "That part is too short. Start earlier in the clip." : "That clip is too short. Choose a longer one." : "The mapping broke off. Reload the page to try again.");
  } finally {
    if (job === mine) { job = null; document.body.classList.remove("busy"); $("bar").hidden = true; $("here").hidden = !src; }
  }
}

/** Put a result on screen, or say in one sentence what to film instead. */
function show(r, crowd) {
  result = r;
  const good = r.shots.filter(s => s.S).reduce((n, s) => n + s.b - s.a, 0);
  const why = r.shots.find(s => !s.S)?.why;
  say(good ? "Drag to move between the camera and the map." : crowd < 3 || why === NO_PITCH ? "Film from higher up, with more of the pitch in view." : why === UNCLEAR ? "Film a moment with a penalty box or the center circle in view." : "Film a stretch with more of the pitch lines in view.");
  if (video.error) video.load();                     // the end of a broken file stops the player
  video.currentTime = r.start; video.loop = false;
  video.play().catch(() => {});
  if (good) setTip(1, true);
}

// ---------- the picture ----------

const shotAt = i => result?.shots.find(s => i >= s.a && i < s.b);
const frameAt = t => Math.round((t - result.start) * result.fps);

function draw() {
  const size = result?.size ?? [video.videoWidth || 16, video.videoHeight || 9];
  let cam = null, frame = null, past = null;
  if (result && !job) {
    const i = Math.min(result.frames.length - 1, Math.max(0, frameAt(video.currentTime))), shot = shotAt(i);
    if (shot?.S && shot.doubt[i - shot.a] < HIDE) {
      cam = { s: shot.S[i - shot.a], g: shot.g }; frame = result.frames[i]; past = new Map(); past.ball = [];
      for (let j = Math.max(shot.a, i - Math.round(TRAIL * result.fps)); j <= i; j++) {
        for (const [id, , x, y] of result.frames[j].people) past.set(id, [...past.get(id) ?? [], [x, y]]);
        const b = result.frames[j].ball; if (b && !b[3]) past.ball.push(b);
      }
    }
  }
  $("view").setAttribute("aria-disabled", String(!cam));
  stage.draw({ cam, t: tip, frame, past, size, teams: result?.teams ?? ["#d8453c", "#3c6fd8"], fresh });
  fresh = false;
}

/** Blend between the camera's view (0) and the map from above (1). Moves there smoothly unless told to jump. */
function setTip(to, glide) {
  aim = glide && !still ? { from: tip, to, at: performance.now() } : null;
  if (!aim) move(to);
}
function move(value) {
  tip = value;
  track.style.setProperty("--tip", 100 * tip + "%");
  view.setAttribute("aria-valuenow", Math.round(100 * tip));
}
function frame(now) {
  if (aim) {
    const k = Math.min(1, (now - aim.at) / 2400);
    move(aim.from + (aim.to - aim.from) * k);
    if (k === 1) aim = null;
  }
  draw();
  requestAnimationFrame(frame);
}
if ("requestVideoFrameCallback" in video) { const seen = () => { fresh = true; video.requestVideoFrameCallback(seen); }; video.requestVideoFrameCallback(seen); }
else video.addEventListener("timeupdate", () => { fresh = true; });
requestAnimationFrame(t => { fresh = true; frame(t); });

const view = $("view"), track = $("track");
let autoTip;
view.addEventListener("pointerdown", e => {
  if (job || !e.isPrimary) return;
  clearTimeout(autoTip);
  const line = $("slider").contains(e.target) ? track.getBoundingClientRect() : null;
  held = { y: e.clientY, x: e.clientX, from: tip, line }; aim = null; view.setPointerCapture(e.pointerId);
  if (line && Math.abs(e.clientX - line.left - tip * line.width) > 12) {
    held.from = Math.min(1, Math.max(0, (e.clientX - line.left) / line.width));
    move(held.from);
  }
});
view.addEventListener("pointermove", e => {
  if (!held || !e.isPrimary) return;
  const dx = e.clientX - held.x;
  const d = held.line ? dx / held.line.width : 1.6 * (innerHeight > innerWidth ? dx / innerWidth : (held.y - e.clientY) / innerHeight);
  setTip(Math.min(1, Math.max(0, held.from + d)), false);
});
const drop = () => { if (held && !aim) setTip(tip > 0.5 ? 1 : 0, true); held = null; };
view.addEventListener("pointerup", drop); view.addEventListener("pointercancel", drop);
view.addEventListener("keydown", e => {
  const d = { ArrowUp: 0.1, ArrowRight: 0.1, ArrowDown: -0.1, ArrowLeft: -0.1, PageUp: 1, PageDown: -1, Home: -1, End: 1 }[e.key];
  if (d === undefined) { if (e.key === " ") { e.preventDefault(); video.paused ? video.play() : video.pause(); } return; }
  clearTimeout(autoTip);
  e.preventDefault(); setTip(Math.min(1, Math.max(0, tip + d)), false);
});

// ---------- a visitor's clip ----------

async function take(file) {
  if (!file) return;
  stop();
  if (src) URL.revokeObjectURL(src.url);
  result = null; src = null; setTip(0, false); say("Opening the clip.");
  $("here").hidden = true; view.style.backgroundImage = "none";
  const url = URL.createObjectURL(file), mine = ++picks;
  let clip = null;
  try { clip = await open(url); } catch { /* said below */ }
  if (mine !== picks) return URL.revokeObjectURL(url);                // another file was chosen while this one opened
  src = clip;
  if (!src) { URL.revokeObjectURL(url); return unreadable(); }
  run(0, phone ? 5 : 10);
}
function stop() { if (!job) return; job.stop = true; job = null; quit(); document.body.classList.remove("busy"); $("bar").hidden = true; }

$("pick").onchange = e => { take(e.target.files[0]); e.target.value = ""; };
addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("drop"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("drop"); });
addEventListener("drop", e => { e.preventDefault(); document.body.classList.remove("drop"); take(e.dataTransfer.files[0]); });
$("stop").onclick = () => { stop(); say(); $("here").hidden = !src; video.play().catch(() => {}); };
$("here").onclick = () => { if (src && !job) run(video.currentTime, phone ? 5 : 10); };

// ---------- the sample ----------

function unreadable() {
  if (src) URL.revokeObjectURL(src.url);
  src = null;
  view.style.backgroundImage = "";
  say("This browser can't read that file. Try an MP4.");
  sample();
}

async function sample() {
  const mine = picks;
  try {
    const [r, clip] = await Promise.all([fetch("sample/result.json").then(r => r.json()), fetch("sample/corner.mp4").then(r => r.blob())]);      // the whole clip: Safari won't play from a server that can't send parts of it
    if (mine !== picks) return;
    video.loop = true; video.src = URL.createObjectURL(clip);
    await video.play().catch(() => {});
    if (mine !== picks) return;
    result = r;
    if (still) setTip(1, false); else autoTip = setTimeout(() => { if (result === r && !held) setTip(1, true); }, 2600);
  } catch { if (mine === picks) say("The sample didn't load. Choose your own clip."); }
}
sample();
