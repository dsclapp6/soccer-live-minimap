"""Train the small network that says roughly which part of the pitch the camera sees.

    python train_pitchnet.py            ->  models/pitchnet.onnx      (needs: pip install torch onnx)

It never sees a photo. Its input is the white-paint picture from paint.py plus a grass mask, and both can be drawn:
pick a random camera, project the pitch lines, add worn paint, players, crowd and advertising boards. The answer for
every patch of grass is known exactly, so no labelled footage is needed.
"""
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

import pitch

WIDTH, HEIGHT, GX, GY = 320, 180, 20, 12        # input size, and the grid of patches it answers for
X, _, LID = pitch.lines(1.0)


def cells(size):
    """Centres of the grid patches in pixels of a picture of this size, row by row."""
    u, v = np.meshgrid((np.arange(GX) + 0.5) / GX * size[0], (np.arange(GY) + 0.5) / GY * size[1])
    return np.c_[u.ravel(), v.ravel()]


def camera(rng):
    """A random place in the stands, looking at a random spot on the pitch."""
    while True:
        aspect = rng.choice([16 / 9, rng.uniform(1.3, 2.4), 9 / 16], p=[0.7, 0.25, 0.05])
        size = (1280, int(1280 / aspect))
        if rng.random() < 0.6:      # the main stand
            c = [rng.normal(52.5, 12), 68 + np.exp(rng.uniform(np.log(6), np.log(95))), 0]
        else:                       # anywhere else on the near side
            a = rng.uniform(-0.15, np.pi + 0.15)
            c = [52.5 + (52.5 + rng.uniform(5, 60)) * np.cos(a), 34 + (34 + rng.uniform(5, 70)) * np.sin(a), 0]
        away = np.hypot(max(0, -c[0], c[0] - 105), max(0, c[1] - 68)) + 1
        c[2] = -rng.uniform(0.12, 0.75) * away - rng.uniform(3, 9)
        aim = np.array([rng.uniform(0, 105), np.clip(rng.normal(34, 16), 0, 66), rng.uniform(-6, 2)])
        d = aim - c
        s = np.array([np.arctan2(d[0], -d[1]), np.arctan2(d[2], np.hypot(d[0], d[1])), np.radians(rng.normal(0, 1.5)),
                      np.log(size[0] / 2 / np.tan(np.radians(np.exp(rng.uniform(np.log(12), np.log(80)))) / 2))])
        g = np.array([*c, rng.normal(0, 0.03)])
        uv, z = pitch.project(s, g, X, size)
        seen = (z > 1) & (uv > 0).all(1) & (uv < size).all(1)
        if seen.sum() > 25 and len(np.unique(LID[seen])) >= 3:
            return s, g, size


def sample(rng):
    """(2, HEIGHT, WIDTH) picture, (GY*GX, 2) pitch metres per patch, (GY*GX,) whether the patch shows the pitch."""
    s, g, size = camera(rng)
    W, H = 2 * WIDTH, 2 * HEIGHT
    scale = np.array([W / size[0], H / size[1]])
    px = lambda p: pitch.project(s, g, p, size)
    vv, uu = np.mgrid[0:HEIGHT:2, 0:WIDTH:2]
    ground = pitch.to_pitch(s, g, (np.c_[uu.ravel(), vv.ravel()] + 1.0) * np.array(size) / [WIDTH, HEIGHT], size)
    m = rng.uniform(1, 9, 4)
    with np.errstate(invalid='ignore'):
        grass = ((ground > -m[:2]) & (ground < m[2:] + [105, 68])).all(1).reshape(HEIGHT // 2, WIDTH // 2)
    grass = cv2.resize(grass.astype(np.uint8), (WIDTH, HEIGHT)) > 0
    full = cv2.resize(grass.astype(np.uint8), (W, H))

    strength, strokes = rng.uniform(0.25, 1.3), []                  # strokes: rows of x0 y0 x1 y1 (metres), brightness
    def stroke(pts, value):
        strokes.append(np.c_[pts[:-1], pts[1:], np.broadcast_to(value, len(pts) - 1)])
    for j in np.unique(LID):
        if rng.random() < 0.04:
            continue
        P = X[LID == j]
        worn = np.convolve(rng.random(len(P) + 7) < rng.uniform(0, 0.25), np.ones(9), 'valid') > 3
        stroke(P, strength * rng.uniform(0.6, 1.2) * ~worn)
    if rng.random() < 0.6:                                          # dashed coaching areas by a touchline
        for y in ([69.5, 71, 73] if rng.random() < 0.7 else [-1.5, -3]):
            x0 = np.arange(rng.uniform(20, 45), 85, 2)
            strokes.append(np.c_[x0, 0 * x0 + y, x0 + 1.1, 0 * x0 + y, 0 * x0 + strength])
    for _ in range(rng.integers(0, 4)):                             # cables, shadow edges, other sports' lines
        stroke(np.linspace(*rng.uniform([-5, -5], [110, 75], (2, 2)), 25), strength * rng.uniform(0.2, 0.7))
    strokes = np.vstack(strokes)
    (p, zp), (q, zq) = px(strokes[:, :2]), px(strokes[:, 2:4])
    p, q = p * scale, q * scale
    show = (np.minimum(zp, zq) > 1) & (np.maximum(p, q) > 0).all(1) & (np.minimum(p, q) < [W, H]).all(1) & (np.abs(np.c_[p, q]) < 4000).all(1)
    wide = np.exp(s[3]) * 0.12 / np.maximum(zp, 1) * scale[0]       # thin lines are faint, not narrower than a pixel
    paint = np.zeros((H, W), np.float32)
    ends = np.round(np.c_[p, q][show] * 16).astype(int).tolist()
    for (x0, y0, x1, y1), w, v in zip(ends, wide[show].tolist(), strokes[show, 4].tolist()):
        cv2.line(paint, (x0, y0), (x1, y1), v * min(1, w * 1.2), max(1, round(w)), cv2.LINE_AA, 4)
    paint *= full                                                   # paint only counts on grass

    feet = np.c_[rng.uniform(-2, 107, 26), rng.uniform(-2, 70, 26)]
    if rng.random() < 0.4:
        feet[:20] = feet[0] + rng.normal(0, 8, (20, 2))             # a corner or free kick
    a, za = px(feet)
    b, _ = px(np.c_[feet, np.full(26, -1.8)])
    for p, q, z in zip(a, b, za):
        if z < 2:
            continue
        h = abs(p[1] - q[1])
        box = [int(v) for v in ((p[0] - h * .22) * scale[0], (p[1] - h) * scale[1], (p[0] + h * .22) * scale[0], p[1] * scale[1])]
        if rng.random() < 0.85:                                     # the detector found this player: blanked out
            cv2.rectangle(paint, tuple(box[:2]), tuple(box[2:]), 0, -1)
        else:
            cv2.ellipse(paint, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), (max(1, (box[2] - box[0]) // 3), max(1, (box[3] - box[1]) // 2)),
                        0, 0, 360, float(rng.uniform(0.3, 1.2)), -1)
    # crowd, boards and structures: patchy white clutter wherever there is no grass
    noise = cv2.resize(rng.random((H // 4, W // 4)).astype(np.float32), (W, H))
    patch = cv2.resize(rng.random((5, 8)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    crowd = np.where((noise > rng.uniform(0.5, 0.95)) & (patch > rng.uniform(0.1, 0.9)), rng.uniform(0.2, 1.3), 0)
    paint = np.where(full > 0, paint, crowd.astype(np.float32))
    if rng.random() < 0.5:                                          # a phone held up, a head, a score graphic
        x, y, w, h = rng.uniform(0, 0.9), rng.choice([0, rng.uniform(0.6, 1)]), rng.uniform(0.05, 0.3), rng.uniform(0.05, 0.2)
        cv2.rectangle(paint, (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H)), 0, -1)
        cv2.rectangle(gm := grass.astype(np.uint8), (int(x * WIDTH), int(y * HEIGHT)), (int((x + w) * WIDTH), int((y + h) * HEIGHT)), 0, -1)
        grass = gm > 0
    grass = grass ^ (cv2.resize(rng.random((23, 40)).astype(np.float32), (WIDTH, HEIGHT)) > rng.uniform(0.9, 1.05))
    paint = paint.reshape(HEIGHT, 2, WIDTH, 2).max((1, 3))
    blades = rng.standard_exponential((HEIGHT, WIDTH), np.float32) * rng.uniform(0.01, 0.12)      # grass texture
    paint = np.minimum(np.maximum(paint, blades * grass), 1)

    at = pitch.to_pitch(s, g, cells(size), size)
    with np.errstate(invalid='ignore'):
        ok = ((at > [-3, -3]) & (at < [108, 71])).all(1)
    return np.stack([paint, grass]).astype(np.float32), np.nan_to_num(at).astype(np.float32), ok


class PitchNet(nn.Module):
    """Picture -> (metres x, metres y, log error in metres, on-pitch score) for each of the GY x GX patches."""

    def __init__(self, dims=(24, 48, 96, 160), depth=3):
        super().__init__()
        conv = lambda a, b, s: nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
        layers, c = [], 2
        for d in dims:
            layers += [conv(c, d, 2), conv(d, d, 1), conv(d, d, 1)]
            c = d
        self.body = nn.Sequential(*layers)                          # 320x180 -> 20x12
        self.where = nn.Parameter(torch.randn(1, GX * GY, c) * 0.02)
        block = nn.TransformerEncoderLayer(c, 4, 2 * c, 0, 'gelu', batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(block, depth, enable_nested_tensor=False)     # every patch sees the whole picture
        self.head = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 4))

    def forward(self, x):
        h = self.body(x).flatten(2).transpose(1, 2) + self.where
        o = self.head(self.mix(h))
        return torch.cat([o[..., :2] * 30 + x.new_tensor([52.5, 34.0]), o[..., 2:]], -1)


def loss_of(out, at, ok):
    err = (out[..., :2] - at).abs().sum(-1)
    log_s = out[..., 2].clamp(-3, 5)
    fit = (err * torch.exp(-log_s) + log_s)[ok].mean()              # Laplace likelihood: it must also know its error
    return fit + nn.functional.binary_cross_entropy_with_logits(out[..., 3], ok.float()), err[ok]


class Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        cv2.setNumThreads(1)
        rng = np.random.default_rng()
        while True:
            yield sample(rng)


def main(steps=30000, batch=48):
    dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    net = PitchNet().to(dev)
    print(f'{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights on {dev}', flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.08)
    data = iter(torch.utils.data.DataLoader(Stream(), batch, num_workers=4, prefetch_factor=4, persistent_workers=True))
    seen = []
    for i in range(steps):
        x, at, ok = (v.to(dev) for v in next(data))
        loss, err = loss_of(net(x), at, ok)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); plan.step()
        if i % 20 == 0:
            seen.append(err.median().item())
        if i % 500 == 499:
            print(f'step {i + 1}: median error {np.mean(seen[-25:]):.2f} m on fresh synthetic views', flush=True)
            torch.save(net.state_dict(), 'models/pitchnet.pt')
    export(net)


def export(net):
    net = net.cpu().eval()
    torch.onnx.export(net, (torch.zeros(1, 2, HEIGHT, WIDTH),), 'models/pitchnet.onnx', input_names=['picture'],
                      output_names=['patches'], opset_version=17, dynamo=False)


if __name__ == '__main__':
    main(*map(int, sys.argv[1:]))
