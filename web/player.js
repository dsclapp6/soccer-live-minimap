// Plays a clip with drawing on top. Results are worked out beforehand, so playback never waits for them.
//   const player = makePlayer({ video, controls, fps, draw })   draw(seconds) runs on every screen refresh
//   await player.load("clips/one.mp4", { fps: 25 })
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export function makePlayer({ video, controls, fps = 25, draw }) {
  controls.innerHTML = `<button class="btn main play" type="button">Play</button>
    <input type="range" min="0" max="1" step="0.001" value="0" aria-label="Position in the clip">
    <span class="time"></span>
    <span class="tabs" role="group" aria-label="Speed">${[0.25, 0.5, 1].map((r) => `<button type="button" data-rate="${r}" aria-pressed="${r === 1}">${r}×</button>`).join("")}</span>`;
  const [play, bar, time] = controls.children, rates = [...controls.querySelectorAll("[data-rate]")];
  let url, turn = 0, shown = 0, wall = 0, rate = 1;
  video.muted = video.playsInline = video.loop = true;

  // Video time only moves once per film frame; fill in between so drawings glide.
  const now = () => (video.paused || video.seeking ? video.currentTime : Math.min(shown + (Math.min(performance.now() - wall, 100) / 1000) * rate, video.duration));
  // Firefox keeps counting mediaTime up when a clip loops.
  const mark = (_, meta) => { shown = meta.mediaTime < video.duration ? meta.mediaTime : video.currentTime; wall = performance.now(); video.requestVideoFrameCallback(mark); };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(mark);
  (function tick() {
    if (!video.requestVideoFrameCallback) { shown = video.currentTime; wall = performance.now(); }
    if (video.readyState > 1) {
      const t = now();
      if (document.activeElement !== bar || !video.paused) bar.value = t;
      time.textContent = `${clock(t)} / ${clock(video.duration)}`;
      draw(t);
    }
    requestAnimationFrame(tick);
  })();

  const label = () => { play.textContent = video.paused ? "Play" : "Pause"; };
  video.addEventListener("play", label);
  video.addEventListener("pause", label);
  const toggle = () => (video.paused ? video.play().catch(label) : video.pause());
  play.onclick = toggle;
  const seek = (t) => { video.currentTime = shown = Math.max(0, Math.min(t, video.duration - 0.5 / fps)); wall = performance.now(); };
  bar.oninput = () => { video.pause(); seek(+bar.value); };
  const speed = (r) => { rate = video.playbackRate = video.defaultPlaybackRate = r; rates.forEach((b) => b.setAttribute("aria-pressed", +b.dataset.rate === r)); };
  rates.forEach((b) => (b.onclick = () => speed(+b.dataset.rate)));
  const step = (n) => { video.pause(); seek((Math.floor(video.currentTime * fps + 0.01) + n + 0.5) / fps); };
  // Left and right step one film frame; space plays, unless a control has the focus.
  addEventListener("keydown", (e) => {
    if (e.target.closest("input:not([type=range]), textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); step(e.key === "ArrowLeft" ? -1 : 1); }
    if (e.key === " " && !e.target.closest("button, a, summary")) { e.preventDefault(); toggle(); }
  });

  return {
    video, seek, step, speed, toggle, get time() { return now(); },
    // Whole file first: the host does not serve parts of files, and without that Safari can't play and Chrome can't seek.
    async load(src, options = {}) {
      const mine = ++turn;
      video.pause();
      const got = await fetch(src);
      if (!got.ok) throw Error(`${src}: ${got.status}`);
      const file = await got.blob();
      if (mine !== turn) return false; // another clip was chosen meanwhile
      if (url) URL.revokeObjectURL(url);
      fps = options.fps ?? fps;
      video.src = url = URL.createObjectURL(file);
      await new Promise((ok, no) => { video.onloadeddata = ok; video.onerror = () => no(Error(`${src} will not play`)); video.load(); });
      if (mine !== turn) return false;
      video.playbackRate = rate; bar.max = video.duration; bar.step = 1 / fps; shown = 0;
      if (options.play !== false && !matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(label);
      label();
      return true;
    },
  };
}
