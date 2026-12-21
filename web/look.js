// Everything that needs the pixels of one frame, once the detector has found the people in it. Runs in a worker.
import { pack } from "./calibrate.js";
import { kit } from "./people.js";
import { flow, greyStack, netInput, paintImage } from "./vision.js";

/** How the picture's colors are spread: 12 brightness steps of red, green and blue. */
function colors(rgba) {
  const out = new Float32Array(36), one = 16 / rgba.length;
  for (let i = 0; i < rgba.length; i += 16) for (let k = 0; k < 3; k++) out[12 * k + Math.floor(rgba[i + k] * 12 / 256)] += one / 3;
  return out;
}
const unlike = (a, b) => Math.sqrt(Math.max(0, 1 - a.reduce((s, v, i) => s + Math.sqrt(v * b[i]), 0)));

/** people: [x0, y0, x1, y1, score] in this picture's pixels. before: what look() returned for the frame before, if any.
 *  Returns the paint, the kits, the motion since that frame (and whether the film was cut there) and, when asked, the
 *  picture for the pitch network. */
export function look(rgba, w, h, people, before, withNet) {
  const sure = people.filter(b => b[4] > 0.3), top = paintImage(rgba, w, h, sure), grey = greyStack(rgba, w, h), hist = colors(rgba);
  const move = before && flow(before.grey, grey, before.sure);
  return { top: pack(top), kits: people.map(b => kit(rgba, w, h, b)), net: withNet ? netInput(rgba, w, h, top) : null,
    flow: move, cut: !!move && !move[0].length && unlike(before.hist, hist) > 0.3, keep: { grey, hist, sure } };
}
