// Paints on the grass of the footage, under the players: who would reach each spot first, and the offside line.
// The mapping between picture and pitch comes from ground.py. Only grass-colored pixels are painted.
const MOST = 30;
const SHADER = `precision highp float;
uniform sampler2D film; uniform mat3 toPitch; uniform vec4 who[${MOST}]; uniform vec2 side[${MOST}]; uniform int count;
uniform vec3 one, two; uniform vec2 pitch; uniform float space, offside; varying vec2 at;
void main() {
  vec3 c = texture2D(film, vec2(at.x, at.y)).rgb;
  vec3 q = toPitch * vec3(at.x, at.y * 0.5625, 1.0); vec2 p = q.xy / q.z * 100.0;
  float grass = smoothstep(0.02, 0.10, c.g - max(c.r, c.b) + 0.01) * smoothstep(0.12, 0.25, c.g);
  float in_ = step(0.0, p.x) * step(p.x, pitch.x) * step(0.0, p.y) * step(p.y, pitch.y);
  float a = 99.0, b = 99.0;
  for (int i = 0; i < ${MOST}; i++) {
    if (i >= count) break;
    float t = distance(who[i].xy + who[i].zw * 0.7, p) / 7.0 + side[i].y;
    if (side[i].x < 0.5) a = min(a, t); else b = min(b, t);
  }
  float lead = b - a, edge = 1.0 - smoothstep(0.0, 0.05, abs(lead));
  vec4 paint = vec4(mix(two, one, smoothstep(-0.06, 0.06, lead)), space * (0.34 + 0.2 * smoothstep(0.0, 1.2, abs(lead))));
  paint = mix(paint, vec4(1.0), edge * space * 0.75);
  if (offside >= 0.0) paint = mix(paint, vec4(1.0, 0.86, 0.1, 1.0), 0.95 * (1.0 - smoothstep(0.10, 0.22, abs(p.x - offside))));
  float light = dot(c, vec3(0.3, 0.59, 0.11));                 // keep the grass's own light and shade in the paint
  vec3 tint = mix(paint.rgb, paint.rgb * light * 1.9, 0.75);
  gl_FragColor = vec4(mix(c, tint, paint.a * grass * in_), 1.0);  // film and paint together, so neither runs ahead
}`;

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

export function invert(m) {                            // 3x3, row by row
  const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, n = a * A + b * B + c * C;
  return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map((v) => v / n);
}
export const project = (m, x, y) => {                  // pitch meters to picture widths
  const w = m[6] * x / 100 + m[7] * y / 100 + m[8];
  return [(m[0] * x / 100 + m[1] * y / 100 + m[2]) / w, (m[3] * x / 100 + m[4] * y / 100 + m[5]) / w];
};

export function makeGrass(canvas) {
  const gl = canvas.getContext("webgl", { premultipliedAlpha: true });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [kind, text] of [[gl.VERTEX_SHADER, "attribute vec2 p; varying vec2 at; void main() { at = vec2(p.x, 1.0 - p.y); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }"], [gl.FRAGMENT_SHADER, SHADER]]) {
    const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(program, s);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  const u = Object.fromEntries(["toPitch", "who", "side", "count", "one", "two", "pitch", "space", "offside"].map((n) => [n, gl.getUniformLocation(program, n)]));
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.bindAttribLocation(program, 0, "p"); gl.vertexAttribPointer(gl.getAttribLocation(program, "p"), 2, gl.FLOAT, false, 0, 0);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  const who = new Float32Array(MOST * 4), side = new Float32Array(MOST * 2);
  return (video, { ground, players, colors, pitch, space, offside }) => {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    if (!space && offside == null) return;
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
    const m = invert(ground);
    gl.uniformMatrix3fv(u.toPitch, false, [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]);
    players.slice(0, MOST).forEach((p, i) => { who.set([p.x, p.y, p.vx, p.vy], i * 4); side.set([p.team, p.late], i * 2); });
    gl.uniform4fv(u.who, who); gl.uniform2fv(u.side, side); gl.uniform1i(u.count, Math.min(players.length, MOST));
    gl.uniform3fv(u.one, rgb(colors[0])); gl.uniform3fv(u.two, rgb(colors[1])); gl.uniform2fv(u.pitch, pitch);
    gl.uniform1f(u.space, space ? 1 : 0); gl.uniform1f(u.offside, offside ?? -1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
}
