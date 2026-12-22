"""Broadcast soccer clip in, the same clip with a synced top-down minimap out.

    python minimap.py data/08fd33_0.mp4            ->  out/08fd33_0.mp4, out/08fd33_0.csv

Pass 1 looks at pixels (detectors, paint, background motion) and is remembered in out/ under a key made from the
video, the settings and the models, so it is redone when any of them changes. Then each shot is calibrated as a whole, people are mapped to the pitch, and pass 2 draws.
"""
import argparse
import csv
import hashlib
import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import calibrate
import detect
import people
import pitch
from people import REFEREE, TEAM_A, TEAM_B, UNKNOWN

HERE = Path(__file__).parent
NET_EVERY = 5                   # run the pitch net every 5th frame; paint and motion do the rest
EDGE = 1.0                      # metres outside the lines that still count as on the pitch
SOLID, HIDE = 1.0, 3.0          # metres of 1-sigma error: above SOLID is low confidence, above HIDE is not shown
FLOOR, WIDEN = 0.4, 1.5         # real clips miss by more than the fit can know of
SIZE_DOUBT = 0.6                # metres: what not knowing the size of the pitch adds (see BUILD_LOG.md)
BALL_SCORE = 0.5                # detector score below which a ball is more likely something else
JITTER_PX = 10.0                # how much that wanders from one frame to the next
TWIN = 0.4                      # boxes that overlap more than this show the same person
FOOT_PX = 2.0                   # how well a box bottom marks the feet (at 1920 px wide)
COL = {TEAM_A: (60, 60, 235), TEAM_B: (235, 150, 40), REFEREE: (40, 215, 245), UNKNOWN: (170, 170, 170)}
NAME = {TEAM_A: 'team A', TEAM_B: 'team B', REFEREE: 'referee', UNKNOWN: 'unknown'}


def frames_of(path, limit=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f'cannot open {path}')
    i = 0
    while limit is None or i < limit:
        ok, f = cap.read()
        if not ok:
            return
        if f.shape[1] > 1920:
            f = cv2.resize(f, None, fx=1920 / f.shape[1], fy=1920 / f.shape[1], interpolation=cv2.INTER_AREA)
        yield f
        i += 1


def look(path, limit):
    """Pass 1: everything that needs pixels, for every frame."""
    finder, where = detect.session('detector.onnx'), detect.session('pitchnet.onnx')
    fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 25.0
    out = dict(fps=fps, people=[], ball=[], kps={}, tops=[], flows=[], cut=[], size=None)
    prev = None
    for i, f in enumerate(frames_of(path, limit)):
        size = out['size'] = f.shape[1::-1]
        boxes, ball = detect.detect(finder, f)
        boxes = boxes[boxes[:, 4] > 0.1]
        out['people'].append((boxes, np.array([people.kit(f, b[:4]) for b in boxes]).reshape(-1, 9)))
        out['ball'].append(np.c_[(ball[:, 0] + ball[:, 2]) / 2, ball[:, 3:]])
        boxes = boxes[boxes[:, 4] > 0.3, :4]
        top = calibrate.paint_image(f, boxes)
        if i % NET_EVERY == 0:
            seen = calibrate.landmarks(where.run(None, {'picture': calibrate.net_input(f, top)[None]})[0][0], size)
            if seen:
                out['kps'][i] = seen
        out['tops'].append(cv2.imencode('.png', top)[1])
        grey = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 2], None, [24, 16], [0, 180, 0, 256])
        hist = cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)
        if prev:
            pq = calibrate.flow(prev[0], grey, prev[1])
            out['flows'].append(pq)
            out['cut'].append(not len(pq[0]) and cv2.compareHist(prev[2], hist, cv2.HISTCMP_BHATTACHARYYA) > 0.3)
        prev = grey, boxes, hist
        if i % 50 == 0:
            print(f'  frame {i}', flush=True)
    return out


def fingerprint(path, limit):
    """Short code that changes with the video's content, the settings and the models."""
    files = sorted(path.parent.glob(f'*{path.suffix}')) if '%' in path.name else [path]
    h = hashlib.sha256(repr((limit, NET_EVERY, detect.TILES, detect.OVERLAP)).encode())
    for f in files + [detect.MODELS / 'detector.onnx', detect.MODELS / 'pitchnet.onnx']:
        with open(f, 'rb') as fh:
            h.update(hashlib.file_digest(fh, 'sha256').digest())
    return h.hexdigest()[:12]


def first_pass(path, limit, name):
    """look(), remembered in out/<name>_<fingerprint>.pkl."""
    if not path.parent.is_dir() or '%' not in path.name and not path.is_file():
        raise SystemExit(f'cannot open {path}')
    cache = HERE / 'out' / f'{name}_{fingerprint(path, limit)}.pkl'
    if cache.exists():
        print(f'using cached detections {cache.name}')
        return pickle.loads(cache.read_bytes())
    print('looking at every frame')
    d = look(path, limit)
    if not d['tops']:
        raise SystemExit(f'no frames in {path}')
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(pickle.dumps(d))
    return d


def calibrate_all(d):
    """Calibrate shot by shot. Returns [(first frame, last frame + 1, calibration or None, why there is none)]."""
    n, cuts = len(d['tops']), [0] + [i + 1 for i, c in enumerate(d['cut']) if c] + [len(d['tops'])]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        kps = {i - a: k for i, k in d['kps'].items() if a <= i < b}
        c, why = calibrate.calibrate_shot(d['tops'][a:b], d['flows'][a:b - 1], kps, d['size'])
        out.append((a, b, c, why))
        if c is None:
            print(f'  frames {a}-{b - 1}: no map. {why}')
        else:
            g, lined = c['g'], c['fitted']
            print(f"  frames {a}-{b - 1}: camera at x {g[0]:.0f} m, {g[1] - pitch.W:.0f} m behind the near touchline, "
                  f"{-g[2]:.0f} m up; lines fitted in {lined.mean():.0%} of frames, "
                  f"median paint misfit {np.median(c['misfit']):.2f} px")
    return out


def honest(sigma):
    """The 1-sigma error to state, from the one the fit works out. Set on six labeled clips, where 92% of positions
    then lie within twice this, and widened for the size of the pitch if nobody gave it: those clips can't show that
    part, because their labels assume the standard size too."""
    return np.hypot(FLOOR if pitch.known else np.hypot(FLOOR, SIZE_DOUBT), WIDEN * sigma)


def place(c, i, foot, size):
    """Where feet (N,2 px) of the shot's frame i stand on the pitch, and the error to state, in meters."""
    px = np.hypot(FOOT_PX * size[0] / 1920, c['misfit'][i])
    return pitch.to_pitch(c['S'][i], c['g'], foot, size), honest(pitch.pitch_sigma(c['S'][i], c['g'], c['cov'][i], foot, size, px))


def smooth(t, xy, fps):
    """Local straight-line fit over +/-0.3 s: foot boxes jitter, people don't."""
    out = np.empty_like(xy)
    for i, ti in enumerate(t):
        w = np.exp(-0.5 * ((t - ti) / (0.15 * fps)) ** 2)
        A = np.c_[np.ones(len(t)), t - ti]
        out[i] = np.linalg.lstsq(A.T * w @ A + np.eye(2) * 1e-6, A.T * w @ xy, rcond=None)[0][0]
    return out


def likely_balls(cands, found, c, size):
    """Ball candidates that can be trusted: without the weak ones, hands and heads, the three painted spots, and the
    ball-like things that sit at the edge of the pitch for much of the shot. found: the people in each frame."""
    def on_body(q, B):
        x0, y0, x1, y1 = B[B[:, 4] > 0.3, :4].T
        u, v = q[:, :1], q[:, 1:2]
        return ((u > x0 - 4) & (u < x1 + 4) & (v > y0 - 4) & (v < y0 + 0.7 * (y1 - y0))).any(1)

    cands = [q[(q[:, 2] > BALL_SCORE) & ~on_body(q, B)] for q, (B, _) in zip(cands, found)]
    spot = [pitch.to_pitch(c['S'][i], c['g'], q[:, :2], size) if len(q) else np.zeros((0, 2)) for i, q in enumerate(cands)]
    edge = [(np.minimum(p, [pitch.L, pitch.W] - p) < 3).any(1) for p in spot]
    cells = {}
    for p, e in zip(spot, edge):
        for k in {(x, y) for x, y in np.round(p[e].clip(-500, 500) / 2).astype(int).tolist()}:
            cells[k] = cells.get(k, 0) + 1
    near = lambda p: sum(cells.get((round(p[0] / 2) + i, round(p[1] / 2) + j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1))
    paint = lambda p: min(np.hypot(p[0] - x, p[1] - pitch.W / 2) for x in (pitch.SPOT, pitch.L / 2, pitch.L - pitch.SPOT)) < 0.8
    return [q[[not (paint(p) or e and near(p) > 0.2 * len(cands)) for p, e in zip(ps.clip(-500, 500), es)]] if len(q) else q
            for q, ps, es in zip(cands, spot, edge)]


def ball_sightings(d, a, b, c):
    """The ball's pixel position in each frame of the shot a..b-1, or nan: one path through the likely candidates."""
    size = d['size']

    def shift(i, uv):
        return pitch.rays_to_px(c['S'][i + 1], c['g'], pitch.px_to_rays(c['S'][i], c['g'], uv, size), size)[0]

    return people.ball_path(likely_balls(d['ball'][a:b], d['people'][a:b], c, size), size, d['fps'], shift)


def twins(B):
    """Which boxes are second guesses: they overlap a better-scored box too much to be another person."""
    I = np.array([detect.overlap(b, B) for b in B]).reshape(len(B), len(B))
    return (I * (B[:, 4] > B[:, 4:])).max(1, initial=0) > TWIN


def locate_people(d, shots):
    """Map feet and ball to the pitch and follow them. Returns per frame [(id, team, x, y, sigma, box)], and the ball."""
    n, size, fps = len(d['tops']), d['size'], d['fps']
    rows, balls, last_id = [[] for _ in range(n)], [None] * n, 0
    for a, b, c, _ in shots:
        if c is None:
            continue
        dets, kept, sigma = [], [], []
        colors = people.same_light(np.vstack([k for _, k in d['people'][a:b]]))
        colors = np.split(colors, np.cumsum([len(k) for _, k in d['people'][a:b]])[:-1])
        for i in range(a, b):
            B, kits = d['people'][i][0], colors[i - a]
            foot = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3]]
            xy, err = place(c, i - a, foot, size)
            # from frame to frame the camera's error hardly changes, so following people only has to allow for the feet
            jitter = pitch.pitch_cov(c['S'][i - a], c['g'], np.zeros((4, 4)), foot, size, JITTER_PX * size[0] / 1920)
            with np.errstate(invalid='ignore'):     # coaches, ball kids and the crowd are not on the pitch
                ok = ~twins(B) & (foot[:, 1] < size[1] - 3) & ((xy > -EDGE) & (xy < [pitch.L + EDGE, pitch.W + EDGE])).all(1) & (err < HIDE)
            dets.append((xy[ok], jitter[ok], B[ok, 4], kits[ok]))
            sigma.append(err[ok])
            kept.append(B[ok, :4])
        ids, seen = people.track(dets, fps), {}
        for i, own in enumerate(ids):
            for j, t in enumerate(own):
                if t > 0:
                    seen.setdefault(t, []).append((i, j))
        about = {}
        for t, at in seen.items():
            xy = np.array([dets[i][0][j] for i, j in at])
            color = np.nanmedian([dets[i][3][j] for i, j in at], 0)
            if len(at) >= 0.4 * fps:
                about[t] = dict(kit=color, n=len(at), x=np.median(xy[:, 0]), y=np.median(xy[:, 1]),
                                sigma=np.median([sigma[i][j] for i, j in at]))
        team = people.assign_teams(about)
        for t, q in about.items():
            inside = min(q['x'], pitch.L - q['x'], q['y'], pitch.W - q['y'])
            if team[t] in (REFEREE, UNKNOWN) and q['sigma'] > SOLID and inside < 3:
                continue                            # in no team's kit and maybe not on the pitch: staff beside it
            f, xy = np.array([i for i, _ in seen[t]]), np.array([dets[i][0][j] for i, j in seen[t]])
            for (i, j), q in zip(seen[t], smooth(f.astype(float), xy, fps)):
                rows[a + i].append((last_id + t, team[t], *q, sigma[i][j], kept[i][j]))
        last_id += max(seen, default=0)

        uv = ball_sightings(d, a, b, c)
        ok = np.isfinite(uv[:, 0])
        xy, sig = np.full((b - a, 2), np.nan), np.full(b - a, np.inf)
        for j in np.flatnonzero(ok):
            xy[j], sig[j] = (v[0] for v in place(c, j, uv[j:j + 1], size))
        k = max(1, round(fps * 0.1))
        for j in np.flatnonzero(ok & (sig < HIDE)):
            lo, hi = max(0, j - k), min(b - a - 1, j + k)
            v = np.linalg.norm(xy[hi] - xy[lo]) / (hi - lo) * fps if hi > lo else 0
            off = not (-2 < xy[j, 0] < pitch.L + 2 and -2 < xy[j, 1] < pitch.W + 2)
            # a ball in the air lands too far away when mapped as if on the grass: it seems to fly off or race
            balls[a + j] = (*xy[j], sig[j], bool(off or v > 33), *uv[j])
    return rows, balls


VIDEO, PANEL, HIGH = 1280, 640, 720         # output layout, px: the clip on the left, the map on the right
M, MX, MY = 5.7, 21, 150                    # map: pixels per metre (main() fits it), and where the pitch corner sits
INK, DIM, BACK = (246, 240, 240), (160, 150, 145), (23, 17, 13)
GOOD, WARN, BAD = (120, 220, 120), (60, 190, 250), (90, 90, 240)
FONTS = {}


def text(img, xy, s, size=15, color=INK, anchor='ls'):
    """Write on a picture with Pillow's own font. anchor as in Pillow: 'ls' left baseline, 'mm' centred."""
    font = FONTS.setdefault(size, ImageFont.load_default(size))
    x0, y0, x1, y1 = (int(v) for v in font.getbbox(s, anchor=anchor))
    x0, y0, x1, y1 = x0 + int(xy[0]) - 1, y0 + int(xy[1]) - 1, x1 + int(xy[0]) + 2, y1 + int(xy[1]) + 2
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
        return
    part = Image.fromarray(img[y0:y1, x0:x1])
    ImageDraw.Draw(part).text((int(xy[0]) - x0, int(xy[1]) - y0), s, color, font, anchor)
    img[y0:y1, x0:x1] = part


def on_map(xy):
    """Pitch metres -> panel pixels in 1/16 px, as OpenCV's drawing functions take them."""
    return np.round((np.asarray(xy) * M + [MX, MY]) * 16).astype(np.int32)


def resize(length, width):
    """Map a pitch of this size from here on."""
    global M
    pitch.resize(length, width)
    M = min(5.7, (PANEL - 2 * MX) / length, (HIGH - MY - 90) / width)


def blank_panel():
    p = np.full((HIGH, PANEL, 3), BACK, np.uint8)
    cv2.rectangle(p, (0, MY - 18), (PANEL, MY + int(pitch.W * M) + 18), (58, 84, 47), -1)
    for k in range(0, 18, 2):                                       # mown stripes
        x = int(MX + k * pitch.L / 18 * M)
        cv2.rectangle(p, (x, MY - 18), (int(x + pitch.L / 18 * M), MY + int(pitch.W * M) + 18), (62, 91, 51), -1)
    for j in np.unique(pitch.LID):
        cv2.polylines(p, [on_map(pitch.LX[pitch.LID == j])], False, (196, 208, 192), 1, cv2.LINE_AA, 4)
    for x in (pitch.SPOT, pitch.L / 2, pitch.L - pitch.SPOT):
        cv2.circle(p, on_map([x, pitch.W / 2]), 32, (196, 208, 192), -1, cv2.LINE_AA, 4)
    text(p, (MX, 48), 'Live minimap', 28)
    y = MY + int(pitch.W * M) + 52
    for x, t in ((MX + 6, TEAM_A), (MX + 106, TEAM_B), (MX + 206, REFEREE)):
        cv2.circle(p, (x, y - 5), 7, COL[t], -1, cv2.LINE_AA)
        text(p, (x + 14, y), NAME[t][0].upper() + NAME[t][1:])
    cv2.circle(p, (MX + 316, y - 5), 5, (255, 255, 255), -1, cv2.LINE_AA)
    text(p, (MX + 328, y), 'Ball')
    cv2.circle(p, (MX + 386, y - 5), 5, (255, 255, 255), 1, cv2.LINE_AA)
    text(p, (MX + 398, y), 'Ball in the air: spot is off', color=DIM)
    text(p, (MX, y + 30), f'Hollow dot: position uncertain by more than {SOLID:.0f} m. Bright area: what the camera sees.', color=DIM)
    return p


def view(c, i, size):
    """The part of the pitch in the picture, as a polygon in metres."""
    w, h = size
    border = np.r_[np.c_[np.linspace(0, w, 40), np.full(40, h - 1)], np.c_[np.full(40, w - 1), np.linspace(h, 0, 40)],
                   np.c_[np.linspace(w, 0, 40), np.zeros(40)], np.c_[np.zeros(40), np.linspace(0, h, 40)]]
    d = pitch.px_to_rays(c['S'][i], c['g'], border, size)
    d[:, 2] = np.maximum(d[:, 2], 0.02 * np.linalg.norm(d, axis=1))             # above the horizon: far away
    return (c['g'][:2] - d[:, :2] * c['g'][2] / d[:, 2:]).clip(-200, 300)


def draw_video(v, c, i, size, people, ball):
    """Project the pitch lines back into the picture (they must sit on the real ones) and mark who was found."""
    sc = v.shape[1] / size[0]
    uv, z = pitch.project(c['S'][i], c['g'], pitch.LX, size)
    uv = uv * sc
    ok = (z > 1) & (np.abs(uv) < 4000).all(1)
    over = v.copy()
    for j in np.flatnonzero(ok[:-1] & ok[1:] & (np.diff(pitch.LID) == 0)):
        cv2.line(over, np.int32(uv[j] * 16), np.int32(uv[j + 1] * 16), (255, 225, 70), 2, cv2.LINE_AA, 4)
    cv2.addWeighted(over, 0.6, v, 0.4, 0, v)
    for _, team, *_, b in people:
        x0, _, x1, y1 = b * sc
        cv2.ellipse(v, (int((x0 + x1) / 2), int(y1)), (max(7, int((x1 - x0) * 0.6)), max(3, int((x1 - x0) * 0.2))),
                    0, -40, 220, COL[team], 2, cv2.LINE_AA)
    if ball:
        q = np.int32([ball[4] * sc, ball[5] * sc])
        cv2.drawContours(v, [np.array([q + [0, -16], q + [-7, -28], q + [7, -28]])], -1, (255, 255, 255), -1, cv2.LINE_AA)


def draw(d, shots, rows, balls, path, dest, limit):
    n, size, fps = len(d['tops']), d['size'], d['fps']
    fit = min(VIDEO / size[0], HIGH / size[1])
    w, h = round(size[0] * fit), round(size[1] * fit)
    x0, y0 = (VIDEO - w) // 2, (HIGH - h) // 2
    vw = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*'avc1'), fps, (VIDEO + PANEL, HIGH))
    if not vw.isOpened():
        raise SystemExit(f'cannot write {dest}')
    base, trail = blank_panel(), int(fps * 1.5)
    shot_of = np.concatenate([[k] * (b - a) for k, (a, b, *_) in enumerate(shots)])
    where = {(i, r[0]): r for i in range(n) for r in rows[i]}
    off = lambda x, y: not (-3 < x < pitch.L + 3 and -3 < y < pitch.W + 3)
    for i, f in enumerate(frames_of(path, limit)):
        a, _, c, why = shots[shot_of[i]]
        v, p = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), base.copy()
        text(p, (PANEL - MX, 48), f'{i / fps:.1f} s', 18, DIM, 'rs')
        if c is None:
            msg, col = why, BAD
        else:
            draw_video(v, c, i - a, size, rows[i], balls[i])
            lit = p.copy()
            cv2.fillPoly(lit, [on_map(view(c, i - a, size))], (255, 255, 255), cv2.LINE_AA, 4)
            lit[:MY - 18] = p[:MY - 18]; lit[MY + int(pitch.W * M) + 18:] = p[MY + int(pitch.W * M) + 18:]
            p = cv2.addWeighted(lit, 0.16, p, 0.84, 0)
            s = honest(pitch.pitch_sigma(c['S'][i - a], c['g'], c['cov'][i - a], np.array([[size[0] / 2, size[1] * 0.6]]), size, c['misfit'][i - a])[0])
            if s > HIDE:
                msg, col = 'Lost the pitch: positions hidden', BAD
            elif c['fitted'][i - a] and s < SOLID:
                msg, col = f'Locked to the pitch lines, within about {2 * s:.1f} m', GOOD
            else:
                msg, col = f'Few lines in view: following camera motion, within about {2 * s:.1f} m', WARN
        cv2.circle(p, (MX + 6, 80), 5, col, -1, cv2.LINE_AA)
        text(p, (MX + 20, 85), msg, color=col)
        for tid, team, *_ in rows[i]:                               # trails first, then dots on top
            t = [where[j, tid][2:4] for j in range(max(a, i - trail), i + 1) if (j, tid) in where]
            cv2.polylines(p, [on_map(t)], False, COL[team], 1, cv2.LINE_AA, 4)
        for tid, team, x, y, s, _ in rows[i]:
            if not off(x, y):
                cv2.circle(p, on_map([x, y]), 7 * 16, (20, 20, 20) if s < SOLID else COL[team], -1 if s < SOLID else 2, cv2.LINE_AA, 4)
                if s < SOLID:
                    cv2.circle(p, on_map([x, y]), 6 * 16, COL[team], -1, cv2.LINE_AA, 4)
        bt = [balls[j][:2] for j in range(max(a, i - trail), i + 1) if balls[j] and not balls[j][3]]
        if bt:
            cv2.polylines(p, [on_map(bt)], False, (255, 255, 255), 1, cv2.LINE_AA, 4)
        if balls[i] and not off(*balls[i][:2]):
            cv2.circle(p, on_map(balls[i][:2]), 5 * 16, (255, 255, 255), 1 if balls[i][3] else -1, cv2.LINE_AA, 4)
        canvas = np.full((HIGH, VIDEO + PANEL, 3), BACK, np.uint8)
        canvas[y0:y0 + h, x0:x0 + w] = v
        canvas[:, VIDEO:] = p
        vw.write(canvas)
    vw.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video', type=Path)
    ap.add_argument('--frames', type=int, help='only the first N frames')
    ap.add_argument('--pitch', metavar='LxW', help='size of the pitch in meters, such as 100x64; without it 105x68 is assumed')
    a = ap.parse_args()
    if a.frames is not None and a.frames < 1:
        ap.error('--frames must be 1 or more')
    if a.pitch:
        try:
            length, width = (float(v) for v in a.pitch.lower().split('x'))
        except ValueError:
            ap.error('--pitch takes length x width in meters, such as 100x64')
        if not (90 <= length <= 120 and 45 <= width <= 90):
            ap.error('--pitch: the laws of the game allow 90-120 m by 45-90 m')
        resize(length, width)
    name = a.video.stem + (f'_{a.frames}' if a.frames else '')
    stem, d = HERE / 'out' / name, first_pass(a.video, a.frames, name)
    print('calibrating')
    shots = calibrate_all(d)
    rows, balls = locate_people(d, shots)
    with open(stem.with_suffix('.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['frame', 'seconds', 'id', 'who', 'x_m', 'y_m', 'sigma_m', 'note'])
        for i in range(len(rows)):
            for tid, team, x, y, s, _ in rows[i]:
                w.writerow([i, f"{i / d['fps']:.2f}", tid, NAME[team], f'{x:.2f}', f'{y:.2f}', f'{s:.2f}', 'low confidence' if s > SOLID else ''])
            if balls[i]:
                x, y, s, air = balls[i][:4]
                w.writerow([i, f"{i / d['fps']:.2f}", '', 'ball', f'{x:.2f}', f'{y:.2f}', f'{s:.2f}', 'probably in the air' if air else ''])
    print('drawing')
    draw(d, shots, rows, balls, a.video, stem.with_suffix('.mp4'), a.frames)
    print(f"wrote {stem.with_suffix('.mp4')} and .csv; ball placed in {np.mean([b is not None for b in balls]):.0%} of frames")


if __name__ == '__main__':
    main()
