// One file, three jobs, each in its own thread: the two networks, the pixel work, and the camera fit.
import { calibrateShot, landmarks } from "./calibrate.js";
import { look } from "./look.js";
import { locatePeople, merge, report } from "./people.js";

const SIDE = 640, OVERLAP = 0.12;                   // the detector always looks at a square this big
let ort, finder, pitch, gpu = false, before = null;
const square = new OffscreenCanvas(SIDE, SIDE), brush = square.getContext("2d", { willReadFrequently: true });
let sheet = null;

/** Download with progress. Kept in the browser's cache, so a second visit does not download again. */
async function get(url, onBytes) {
  const store = await self.caches?.open("soccermap-1").catch(() => null), hit = await store?.match(url);
  const res = hit ?? await fetch(url);
  if (!res.ok) throw new Error(`could not download ${url}`);
  const parts = [], reader = res.body.getReader();
  for (let r; !(r = await reader.read()).done;) { parts.push(r.value); onBytes(r.value.length); }
  const blob = new Blob(parts);
  if (!hit) await store?.put(url, new Response(blob)).catch(() => {});          // a full disk must not stop the tool
  return blob;
}

/** Can a thread start its own threads here? In some embedded browsers it can't, and the runtime would wait forever. */
const canSplit = () => new Promise(ok => {
  const helper = new Worker(import.meta.url, { type: "module" }), end = yes => { clearTimeout(timer); helper.terminate(); ok(yes); }, timer = setTimeout(end, 5000, false);
  helper.onerror = () => end(false); helper.onmessage = () => end(true);
  helper.postMessage({ job: "hello" });
});

async function load({ cpuOnly, sizes }) {
  const adapter = cpuOnly ? null : await navigator.gpu?.requestAdapter().catch(() => null);
  gpu = !!adapter && !adapter.info?.isFallbackAdapter;
  const engine = gpu ? "webgpu" : "cpu", names = [`ort/${engine}.wasm.gz`, "models/detector.onnx", "models/pitchnet.onnx"], total = names.reduce((s, n) => s + sizes[n], 0);
  let done = 0;
  const [wasm, a, b] = await Promise.all(names.map(n => get(n, c => postMessage({ tell: Math.min(1, (done += c) / total) }))));
  ort = await import(`./ort/${engine}.js`);
  ort.env.wasm.wasmBinary = await new Response(wasm.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  ort.env.wasm.wasmPaths = { mjs: new URL(`ort/${engine}.glue.js`, import.meta.url).href };
  ort.env.wasm.numThreads = self.crossOriginIsolated && await canSplit() ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  ort.env.logLevel = "error";
  finder = await ort.InferenceSession.create(await a.arrayBuffer(), { executionProviders: [gpu ? "webgpu" : "wasm"], logSeverityLevel: 3 });
  pitch = await ort.InferenceSession.create(await b.arrayBuffer(), { executionProviders: ["wasm"], logSeverityLevel: 3 });
  if (gpu) await detect(new ImageData(64, 36));     // some graphics drivers load a network and then fail to run it
  return { gpu };
}

/** People [x0, y0, x1, y1, score] and balls [x, y, score] in a picture, which is looked at in two overlapping halves. */
async function detect(im) {
  const w = im.width, h = im.height, tw = Math.trunc(w / (2 - OVERLAP)), found = [[], []];
  const bitmap = im instanceof ImageData ? await createImageBitmap(im) : im;
  for (const x0 of [0, w - tw]) {
    brush.drawImage(bitmap, x0, 0, tw, h, 0, 0, SIDE, SIDE);
    const d = brush.getImageData(0, 0, SIDE, SIDE).data, n = SIDE * SIDE, x = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) { x[i] = d[j] / 255; x[n + i] = d[j + 1] / 255; x[2 * n + i] = d[j + 2] / 255; }
    const t = new ort.Tensor("float32", x, [1, 3, SIDE, SIDE]), out = await finder.run({ picture: t }), s = out.scores.data, b = out.boxes.data;
    for (let i = 0; i < b.length / 4; i++) {
      const [cx, cy, bw, bh] = b.subarray(4 * i, 4 * i + 4), box = [(cx - bw / 2) * tw + x0, (cy - bh / 2) * h, (cx + bw / 2) * tw + x0, (cy + bh / 2) * h];
      const half = box[0] < x0 + 2 && x0 > 0 || box[2] > x0 + tw - 2 && x0 + tw < w - 2 ? 0.5 : 1;      // a box cut by the inner edge is seen whole in the other half
      for (const k of [0, 1]) if (s[2 * i + k] * half > 0.05) found[k].push([...box, s[2 * i + k] * half]);
    }
    t.dispose(); out.scores.dispose(); out.boxes.dispose();
  }
  return { people: merge(found[0]).filter(b => b[4] > 0.1), balls: merge(found[1]).map(b => [(b[0] + b[2]) / 2, b[3], b[4]]) };
}

const jobs = {
  load,
  hello() {},
  async detect({ im }) { const r = await detect(im); im.close(); return r; },
  async landmarks({ x, size }) {
    const out = await pitch.run({ picture: new ort.Tensor("float32", x, [1, 2, 180, 320]) });
    return landmarks(Object.values(out)[0].data, size);
  },
  /** One frame's pixel work. first: there is no frame before it. warm: only remember it, for the motion to the next one. */
  look({ im, people, first, warm, withNet }) {
    const { width: w, height: h } = im;
    if (sheet?.canvas.width !== w || sheet.canvas.height !== h) sheet = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
    sheet.drawImage(im, 0, 0);
    im.close();
    const r = look(sheet.getImageData(0, 0, w, h).data, w, h, people, first || warm ? null : before, withNet);
    before = r.keep;
    delete r.keep;
    return warm ? null : r;
  },
  /** Fit the camera and follow everyone. */
  async solve({ shots, size, fps }) {
    const out = [];
    let done = 0;
    for (const { a, b, tops, flows, kps, frames } of shots) {
      const c = await calibrateShot(tops, flows, kps, size, async () => postMessage({ tell: ++done }));
      out.push(c.why ? { a, b, why: c.why } : { a, b, c, frames: locatePeople(frames, c, size, fps) });
    }
    return report(out, size, fps);
  },
};

let queue = Promise.resolve();                      // one job at a time
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try { postMessage({ ok: await jobs[data.job](data) }); } catch (e) { postMessage({ fail: String(e?.message ?? e) }); }
  });
};
