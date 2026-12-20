"""Film a synthetic pitch with a known panning, zooming camera, calibrate it blind, report the error in metres.

The camera starts on the left box, pans to midfield, zooms in on empty grass where NO line is visible, then pans
to the right box. The solver gets only the pictures and the player boxes: where the camera stands, where it looks and
the lens distortion are for it to find. Then the players are followed across the pitch and their tracks checked.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import calibrate
import detect
import people
import pitch

SIZE, N, SS = (1280, 720), 240, 2
G = np.array([50.0, 112.0, -17.0, -0.012])
PPM, PAD = 20, 14.0       # texture pixels per metre, metres of surround


def truth():
    """Camera states: (frame, pan target x, y, log f) key poses, smoothly joined, plus operator wobble."""
    keys = np.array([[0, 14, 36, 1900], [60, 26, 36, 2100], [100, 31, 33, 6500], [140, 33, 34, 6500],
                     [185, 72, 36, 2300], [239, 91, 34, 2000]], float)
    i = np.arange(N)
    u = np.searchsorted(keys[1:, 0], i, 'left').clip(0, len(keys) - 2)
    a = (i - keys[u, 0]) / (keys[u + 1, 0] - keys[u, 0])
    a = a * a * (3 - 2 * a)
    v = keys[u, 1:] * (1 - a[:, None]) + keys[u + 1, 1:] * a[:, None]
    d = np.c_[v[:, :2], np.zeros(N)] - G[:3]
    return np.c_[np.arctan2(d[:, 0], -d[:, 1]) + 4e-4 * np.sin(i / 3), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
                 + 4e-4 * np.cos(i / 4), np.radians(0.4) + 1e-3 * np.sin(i / 30), np.log(v[:, 2])]


def textures():
    rng = np.random.default_rng(1)
    w, h = int((pitch.L + 2 * PAD) * PPM), int((pitch.W + 2 * PAD) * PPM)
    coarse = cv2.resize(rng.normal(0, 1, (h // 10, w // 10)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    shade = 1 + 0.05 * coarse + 0.07 * rng.normal(0, 1, (h, w)) + 0.06 * np.sign(np.sin(np.arange(w) / PPM * np.pi / 5.5))
    ground = np.float32([55, 130, 70]) * shade[..., None].astype(np.float32)
    X, _, lid = pitch.lines(0.05)
    for j in np.unique(lid):
        cv2.polylines(ground, [np.round((X[lid == j] + PAD) * PPM * 16 - 8).astype(np.int32)], False, (225, 230, 228),
                      int(0.12 * PPM), cv2.LINE_AA, 4)
    for x in (pitch.SPOT, pitch.L - pitch.SPOT):
        cv2.circle(ground, (int((x + PAD) * PPM), int((34 + PAD) * PPM)), 2, (225, 230, 228), -1)
    crowd = cv2.resize(rng.integers(20, 200, (100, 700, 3)).astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    return ground, crowd


def undistorted():
    """Every (super-sampled) pixel with the lens distortion removed, relative to the image centre."""
    u, v = np.meshgrid((np.arange(SIZE[0] * SS) + 0.5) / SS - 0.5, (np.arange(SIZE[1] * SS) + 0.5) / SS - 0.5)
    return pitch.px_to_rays(np.zeros(4), G, np.c_[u.ravel(), v.ravel()], SIZE)[:, [0, 2]].astype(np.float32)


def players(i):
    rng = np.random.default_rng(7)
    p0, v = rng.uniform([2, 3], [103, 65], (40, 2)), rng.normal(0, 2.5, (40, 2))
    return p0 + v * np.sin(i / 25 + np.arange(40))[:, None]


def boxes(i, s):
    """Player boxes, and which pitch position each belongs to."""
    P = players(i)
    foot, z = pitch.project(s, G, P, SIZE)
    head, _ = pitch.project(s, G, np.c_[P, np.full(len(P), -1.8)], SIZE)
    h = foot[:, 1] - head[:, 1]
    B = np.c_[foot[:, 0] - 0.2 * h, head[:, 1], foot[:, 0] + 0.2 * h, foot[:, 1]]
    ok = (z > 1) & (foot > 0).all(1) & (foot < SIZE).all(1)
    return B[ok], P[ok]


def render(i, s, ground, crowd, norm):
    w, h = SIZE[0] * SS, SIZE[1] * SS
    r, dn, fw = pitch.axes(s)
    d = norm / np.float32(np.exp(s[3])) @ np.float32([r, dn]) + np.float32(fw)
    t = -G[2] / np.where(d[:, 2] > 1e-4, d[:, 2], 1e-4)
    X = G[:2] + d[:, :2] * t[:, None]
    at = lambda a: a.reshape(h, w).astype(np.float32)
    img = cv2.remap(ground, at((X[:, 0] + PAD) * PPM - 0.5), at((X[:, 1] + PAD) * PPM - 0.5), cv2.INTER_LINEAR, borderValue=(90, 90, 90))
    tw = (-8 - G[1]) / np.minimum(d[:, 1], -1e-4)                  # crowd stand: a wall 8 m behind the far line
    wall = cv2.remap(crowd, at((G[0] + d[:, 0] * tw + 80) * 10), at((G[2] + d[:, 2] * tw + 40) * 10), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img = np.where((X[:, 1].reshape(h, w) < -8)[..., None] | (d[:, 2].reshape(h, w) <= 1e-4)[..., None], wall, img)
    img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    for j, (x0, y0, x1, y1) in enumerate(boxes(i, s)[0]):
        cv2.ellipse(img, (int((x0 + x1) / 2), int((y0 + y1) / 2)), (int((x1 - x0) / 3), int((y1 - y0) / 2)), 0, 0, 360,
                    (240, 240, 240) if j % 2 else (40, 40, 200), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0) + np.random.default_rng(i).normal(0, 5, img.shape)
    return cv2.imdecode(cv2.imencode('.jpg', img.clip(0, 255).astype(np.uint8), [1, 80])[1], 1)


def main():
    S = truth()
    ground, crowd = textures()
    norm = undistorted()
    with ThreadPoolExecutor(2) as ex:
        frames = list(ex.map(lambda i: render(i, S[i], ground, crowd, norm), range(N)))
    cv2.imwrite(str(Path(__file__).parent / 'docs' / 'synthetic.jpg'), np.vstack([np.hstack([frames[0], frames[70]]), np.hstack([frames[120], frames[-1]])]))
    bx = [boxes(i, S[i])[0] for i in range(N)]
    with ThreadPoolExecutor(3) as ex:
        tops = list(ex.map(calibrate.paint_image, frames, bx))
        grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
        flows = list(ex.map(calibrate.flow, grey, grey[1:], bx))
    net = detect.session('pitchnet.onnx')
    marks = {i: calibrate.landmarks(net.run(None, {'picture': calibrate.net_input(frames[i], tops[i])[None]})[0][0], SIZE) for i in range(0, N, 5)}
    marks = {i: m for i, m in marks.items() if m}
    off = [np.linalg.norm(pitch.to_pitch(S[i], G, uv, SIZE) - X, axis=1) for i, (X, uv, _) in marks.items()]
    print(f"pitch net: made sense of {len(marks)} of {len(range(0, N, 5))} pictures, {np.median(np.concatenate(off)):.1f} m off before fitting")
    c = calibrate.calibrate_shot([cv2.imencode('.png', t)[1] for t in tops], flows, marks, SIZE)
    assert c, 'no calibration'
    print(f"camera position error {np.linalg.norm(c['g'][:3] - G[:3]):.2f} m, distortion {c['g'][3]:.4f} (true {G[3]})")

    rng = np.random.default_rng(5)
    rows = []
    for i in range(N):
        B, P = boxes(i, S[i])
        if not len(B):
            continue
        foot = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3]]
        cam = np.linalg.norm(pitch.to_pitch(c['S'][i], c['g'], foot, SIZE) - P, axis=1)
        noisy = foot + rng.normal(0, 2, foot.shape)
        tot = np.linalg.norm(pitch.to_pitch(c['S'][i], c['g'], noisy, SIZE) - P, axis=1)
        sig = pitch.pitch_sigma(c['S'][i], c['g'], c['cov'][i], foot, SIZE, np.hypot(2, c['misfit'][i]))
        rows += [(i, a, b, e, c['support'][i]) for a, b, e in zip(cam, tot, sig)]
    r = np.array(rows)
    _, _, vis = zip(*[(0, 0, calibrate.find_paint(S[i], G, np.zeros(SIZE[::-1], np.uint8), SIZE, 3)[0]) for i in range(N)])
    bare = np.array([len(v) < 8 for v in vis])
    no_lines = bare[r[:, 0].astype(int)]
    print(f"{bare.sum()} of {N} frames show no line at all")
    print(f"{'':28}{'median':>8}{'95%':>8}{'worst':>8}   metres")
    for name, sel, col in [('camera only, lines visible', ~no_lines, 1), ('camera only, carried', no_lines, 1),
                           ('with 2 px foot noise, all', no_lines | True, 2)]:
        e = r[sel, col]
        print(f"{name:28}{np.median(e):8.3f}{np.percentile(e, 95):8.3f}{e.max():8.3f}")
    inside = np.mean(r[:, 2] < 2 * r[:, 3])
    print(f"error within 2x the predicted sigma: {inside:.0%} of positions (about 87-95% is right)")
    assert bare.sum() > 10, 'the no-lines stretch is missing from the test'
    assert np.percentile(r[~no_lines, 1], 95) < 0.3 and np.percentile(r[no_lines, 1], 95) < 1.0
    assert inside > 0.85, 'the uncertainty is too optimistic'

    dets, own = [], []
    for i in range(N):
        B, P = boxes(i, S[i])
        foot = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3]] + rng.normal(0, 2, (len(B), 2))
        keep = rng.random(len(B)) > 0.1                             # the detector misses one in ten
        xy = pitch.to_pitch(c['S'][i], c['g'], foot, SIZE)[keep]
        cov = pitch.pitch_cov(c['S'][i], c['g'], c['cov'][i], foot, SIZE, np.hypot(2, c['misfit'][i]))[keep]
        dets.append((xy, cov, np.full(len(xy), 0.8), np.full((len(xy), 6), np.nan)))
        own.append([int(np.abs(players(i) - p).sum(1).argmin()) for p in P[keep]])
    holds = {}                                                      # track number -> the real players it was put on
    for ids, real in zip(people.track(dets, 25), own):
        for t, p in zip(ids, real):
            holds.setdefault(t, []).append(p)
    right = sum(max(map(v.count, set(v))) for t, v in holds.items() if t > 0) / sum(map(len, own))
    print(f"tracking without any shirt colors: {right:.0%} of sightings on the right track")
    assert right > 0.9
    print('OK')


if __name__ == '__main__':
    sys.exit(main())
