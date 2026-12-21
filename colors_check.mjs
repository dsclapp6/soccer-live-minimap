// The two teams' dots must stay apart, for color-blind eyes too:  node colors_check.mjs
import assert from "node:assert";
import { dotColors } from "./web/people.js";

const linear = v => v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92;
const rgb = hex => [1, 3, 5].map(i => linear(parseInt(hex.slice(i, i + 2), 16) / 255));
function lab(c) {
  const f = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116, [r, g, b] = c.map(v => Math.min(1, Math.max(0, v)));
  const [x, y, z] = [(0.4125 * r + 0.3576 * g + 0.1804 * b) / 0.9505, 0.2127 * r + 0.7152 * g + 0.0722 * b, (0.0193 * r + 0.1192 * g + 0.9502 * b) / 1.0888].map(f);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}
// full-strength color blindness, Machado et al. 2009
const EYES = {
  usual: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  protan: [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  deutan: [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.01182, 0.04294, 0.968881]],
  tritan: [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.3039]],
};
const seen = (hex, eye) => { const c = rgb(hex); return lab(EYES[eye].map(m => m[0] * c[0] + m[1] * c[1] + m[2] * c[2])); };
const apart = (a, b, eye) => Math.hypot(...seen(a, eye).map((v, k) => v - seen(b, eye)[k]));

const kits = { "the sample as filmed": ["#b08474", "#86a5ae"], "red, blue": ["#a83030", "#3050a0"], "white, black": ["#dddddd", "#202020"], "sky, white": ["#8fb8d8", "#e0e0e0"],
  "yellow, green": ["#d8c840", "#308040"], "red, orange": ["#b03030", "#d08030"], "navy, black": ["#202848", "#181818"], "same red": ["#a83030", "#a83232"] };
for (const [name, pair] of Object.entries(kits)) {
  const dots = dotColors(pair.map(k => seen(k, "usual")).map(([l, a, b]) => [l * 2.55 * 0.35, a, b]));
  const gaps = Object.keys(EYES).map(eye => [eye, Math.round(apart(...dots, eye))]);
  console.log(name.padEnd(22), dots.join(" "), gaps.map(g => g.join(" ")).join(", "));
  for (const [eye, gap] of gaps) assert(gap >= 30, `${name}: only ${gap} apart (${eye})`);
}
