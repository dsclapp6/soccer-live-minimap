"""Draws the README's pictures and the website's four steps from what minimap.py really computes on the demo clip.

  .venv/bin/python docs/figures.py        (looks at every frame first, unless `minimap.py demo/corner.mp4` already did)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import minimap  # noqa: E402
import pitch  # noqa: E402

CLIP, MOMENT = ROOT / 'demo/corner.mp4', 130                # the frame shown in the four steps
LOOP = range(0, 240, 3)                                     # the part of the clip in the moving picture, 10 frames a second
THEMES = dict(light=dict(paper='#ffffff', ink='#1f2328', mute='#59636e', accent='#9a6700'),
              dark=dict(paper='#0d1117', ink='#f0f6fc', mute='#9198a1', accent='#d29922'))
NAMES = 'Find people', 'Find the paint', 'Fit the camera', 'Draw the map'
CYAN, SNOW, DARK = (255, 225, 70), (240, 246, 240), (24, 24, 20)
GRASS = (58, 84, 47), (64, 93, 53)


def compute():
    d = minimap.first_pass(CLIP, None, CLIP.stem)
    shots = minimap.calibrate_all(d)
    rows, balls = minimap.locate_people(d, shots)
    assert len(shots) == 1 and shots[0][2], 'the demo clip should be one shot with a map'
    return d, shots[0][2], rows, balls


def lines(img, c, i, size, width):
    """The pitch lines as the fitted camera sees them, drawn over the picture."""
    k = img.shape[1] / size[0]
    uv, z = pitch.project(c['S'][i], c['g'], pitch.LX, size)
    ok = (z > 1) & (np.abs(uv) < 4000).all(1)
    for j in np.flatnonzero(ok[:-1] & ok[1:] & (np.diff(pitch.LID) == 0)):
        cv2.line(img, np.int32(uv[j] * k * 16), np.int32(uv[j + 1] * k * 16), CYAN, width, cv2.LINE_AA, 4)


def ground(w, h, m, left, top):
    """A plain pitch from above: m pixels to the meter, its corner at (left, top)."""
    X, Y = np.meshgrid((np.arange(w) + .5 - left) / m, (np.arange(h) + .5 - top) / m)
    img = np.where((np.floor(X * 18 / pitch.L) % 2 == 0)[..., None], GRASS[0], GRASS[1]).astype(np.uint8)
    return img, X, Y


def people_map(w, h, m, left, top, c, i, size, rows, ball, r, frame=None):
    """The map, drawn at twice its size. With a frame, the grass the camera saw is laid flat on it."""
    w, h, m, left, top, r = 2 * w, 2 * h, 2 * m, 2 * left, 2 * top, 2 * r
    img, X, Y = ground(w, h, m, left, top)
    spot = lambda p: np.int32(np.round((np.asarray(p) * m + [left, top]) * 16))
    seen = np.zeros((h, w), np.uint8)
    cv2.fillPoly(seen, [spot(minimap.view(c, i, size))], 255, cv2.LINE_AA, 4)
    if frame is None:
        over = np.full_like(img, 255)
        a = .16
    else:
        uv, _ = pitch.project(c['S'][i], c['g'], np.c_[X.ravel(), Y.ravel()], size)
        uv = (uv * frame.shape[1] / size[0]).astype(np.float32).reshape(h, w, 2)
        over = cv2.remap(frame, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = .8 * ((X > 0) & (X < pitch.L) & (Y > 0) & (Y < pitch.W))[..., None]
    a = a * (seen / 255)[..., None]
    img = np.uint8(img * (1 - a) + over * a)
    for j in np.unique(pitch.LID):
        cv2.polylines(img, [spot(pitch.LX[pitch.LID == j])], False, SNOW, 3, cv2.LINE_AA, 4)
    for x in (pitch.SPOT, pitch.L / 2, pitch.L - pitch.SPOT):
        cv2.circle(img, spot([x, pitch.W / 2]), 5 * 16, SNOW, -1, cv2.LINE_AA, 4)
    for _, team, x, y, s, _ in rows:
        if s < minimap.SOLID:
            cv2.circle(img, spot([x, y]), (r + 4) * 16, DARK, -1, cv2.LINE_AA, 4)
            cv2.circle(img, spot([x, y]), r * 16, minimap.COL[team], -1, cv2.LINE_AA, 4)
        else:
            cv2.circle(img, spot([x, y]), (r - 1) * 16, minimap.COL[team], 5, cv2.LINE_AA, 4)
    if ball:
        cv2.circle(img, spot(ball[:2]), (r - 4) * 16, (255, 255, 255), 4 if ball[3] else -1, cv2.LINE_AA, 4)
    return cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)


def moving(d, c, rows, balls):
    """demo/demo.webp: the clip, and beside it the half of the map where the play is."""
    W, H, SIDE, m, size = 960, 540, 440, 7.3, d['size']
    out = []
    for i, f in enumerate(minimap.frames_of(CLIP)):
        if i not in LOOP:
            continue
        v = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        over = v.copy()
        lines(over, c, i, size, 2)
        v = cv2.addWeighted(over, .7, v, .3, 0)
        for _, team, *_, b in rows[i]:
            x0, _, x1, y1 = b * W / size[0]
            cv2.ellipse(v, (int((x0 + x1) / 2), int(y1)), (max(7, int((x1 - x0) * .6)), max(3, int((x1 - x0) * .2))),
                        0, -40, 220, minimap.COL[team], 2, cv2.LINE_AA)
        p = people_map(SIDE, H, m, 24, (H - pitch.W * m) / 2, c, i, size, rows[i], balls[i], 7)
        out.append(Image.fromarray(np.hstack([v, p])[:, :, ::-1]))
    out[0].save(ROOT / 'demo/demo.webp', save_all=True, append_images=out[1:], duration=100, loop=0, quality=60, method=6)


def steps(d, c, rows, balls):
    """The same moment four times, each as an 860 x 484 picture."""
    W, H, i, size = 860, 484, MOMENT, d['size']
    assert c['fitted'][i], 'the demo clip is no longer fitted at this frame: pick another'
    frame = next(f for j, f in enumerate(minimap.frames_of(CLIP)) if j == i)
    small, k = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), W / size[0]

    found = small.copy()
    B = d['people'][i][0]
    for x0, y0, x1, y1 in B[B[:, 4] > .5, :4] * k:
        cv2.rectangle(found, (int(x0), int(y0)), (int(x1), int(y1)), (80, 225, 255), 2, cv2.LINE_AA)

    top = cv2.imdecode(d['tops'][i], 0)
    paint = cv2.resize(cv2.convertScaleAbs(cv2.dilate(top, np.ones((3, 3))), alpha=4), (W, H), interpolation=cv2.INTER_AREA)

    fitted = small.copy()
    lines(fitted, c, i, size, 3)

    m = H / 72
    flat = people_map(W, H, m, (W - pitch.L * m) / 2, (H - pitch.W * m) / 2, c, i, size, rows[i], balls[i], 8, frame)
    return [Image.fromarray(cv2.cvtColor(paint, cv2.COLOR_GRAY2RGB) if x is paint else x[:, :, ::-1]) for x in (found, paint, fitted, flat)]


def font(size, bold=True):
    return ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc', size, index=int(bold))


def sheet(pics, phone, theme):
    """The four steps on the page's own background, two across or stacked. Twice the size they are shown at."""
    t, (w, h), gap, head = THEMES[theme], pics[0].size, 40, 72
    if phone:
        w, h, gap, head = 720, 405, 36, 58
        pics = [p.resize((w, h), Image.LANCZOS) for p in pics]
    across = 1 if phone else 2
    down = 4 // across
    img = Image.new('RGB', (across * w + (across - 1) * gap, down * (h + head) + (down - 1) * gap), t['paper'])
    pen, size = ImageDraw.Draw(img), 30 if phone else 34
    for n, (p, name) in enumerate(zip(pics, NAMES)):
        x, y = n % across * (w + gap), n // across * (h + head + gap)
        pen.text((x, y + head - 24), str(n + 1), t['accent'], font(size), anchor='ls')
        pen.text((x + 34, y + head - 24), name, t['ink'], font(size), anchor='ls')
        img.paste(p, (x, y + head))
    img.save(ROOT / f"docs/how-it-works-{'phone-' if phone else ''}{theme}.webp", quality=84, method=6)


if __name__ == '__main__':
    d, c, rows, balls = compute()
    pics = steps(d, c, rows, balls)
    (ROOT / 'web/steps').mkdir(exist_ok=True)
    for p, name in zip(pics, ('find', 'lines', 'camera', 'map')):
        p.resize((640, 360), Image.LANCZOS).save(ROOT / f'web/steps/{name}.jpg', quality=82, optimize=True)
    for theme in THEMES:
        for phone in (False, True):
            sheet(pics, phone, theme)
    moving(d, c, rows, balls)
