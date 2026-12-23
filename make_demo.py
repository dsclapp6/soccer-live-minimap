"""Make the website's demo files: run the whole program on each stock clip, finish the tracks with the whole clip
known (replay.py), and write what the page plays back.

    python make_demo.py            every clip in CLIPS -> web/clips/<name>.mp4, .json, .jpg
    python make_demo.py attack     one of them

The source videos are downloaded from Wikimedia Commons into data/ the first time. Needs ffmpeg (requirements-demo.txt).
"""
import colorsys
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

import calibrate
import ground
import minimap
import pitch
import replay

HERE = Path(__file__).parent
WEB = HERE / 'web' / 'clips'
WIDE, HIGH = 960, 540            # the video on the page; positions in the files are in its pixels
COMMONS = 'https://upload.wikimedia.org/wikipedia/commons/'
CLIPS = {
    # name: (title on the page, source file on Commons, start and end in seconds, frames per second)
    'attack': ('Open play', 'a/a3/Tizenegyes.ogv', 0, 17, 25),
}


def source(name):
    """The clip at 1920 x 1080 and its own frame rate, cut to its part: what the program reads."""
    title, path, start, end, fps = CLIPS[name]
    cut = HERE / 'out' / f'{name}.mp4'
    if cut.exists():
        return cut
    raw = HERE / 'data' / urllib.parse.unquote(Path(path).name)
    if not raw.exists():
        raw.parent.mkdir(exist_ok=True)
        print(f'downloading {raw.name}')
        subprocess.run(['curl', '-fsSL', '-A', 'minimap-research/1.0', '-o', raw, COMMONS + path], check=True)
    cut.parent.mkdir(exist_ok=True)
    ffmpeg('-ss', start, '-t', end - start, '-i', raw, '-vf', f'scale=1920:1080:flags=area,fps={fps}',
           '-an', '-c:v', 'libx264', '-crf', '14', '-preset', 'fast', '-pix_fmt', 'yuv420p', cut)
    return cut


def ffmpeg(*args):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-nostdin', *map(str, args)], check=True)


def for_web(cut, name):
    """The page's copy: smaller, no sound, a full picture every 10 frames so stepping and seeking are quick."""
    ffmpeg('-i', cut, '-vf', f'scale={WIDE}:{HIGH}:flags=area', '-an', '-c:v', 'libx264', '-profile:v', 'high',
           '-crf', '28', '-preset', 'slow', '-g', '10', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', WEB / f'{name}.mp4')
    ffmpeg('-i', cut, '-vf', 'scale=320:180:flags=area', '-frames:v', '1', '-q:v', '4', WEB / f'{name}.jpg')


HUES = ((15, 'red'), (40, 'orange'), (70, 'yellow'), (165, 'green'), (200, 'light blue'), (255, 'blue'), (290, 'purple'),
        (335, 'pink'), (360, 'red'))     # names of shirt colors by the upper end of their hue, in degrees


def kits(cut, rows, fps):
    """Each team's shirt: its color in words and a color to draw it in. Read from the shirts of the people the program
    put in each team, once a second: the most common strong hue among their shirt pixels, so that numbers, arms and
    grass at the edges do not shift it; a team with little strong color wears white, grey or black. The drawing color
    is that hue made strong enough to read on grass and on white."""
    px, turf = {0: [], 1: []}, []
    for i, img in enumerate(minimap.frames_of(cut)):
        if i % round(fps):
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV_FULL)
        turf.append(np.median(hsv[..., 0][calibrate.grass_mask(img) > 0]) * 360 / 255)
        for _, team, *_, box in rows[i]:
            x0, y0, x1, y1 = np.maximum(box[:4], 0)     # boxes can start off the picture
            if team in px and y1 - y0 > 20:
                w, h = x1 - x0, y1 - y0
                c = img[int(y0 + 0.2 * h):int(y0 + 0.45 * h), int(x0 + 0.25 * w):int(x1 - 0.25 * w)]
                px[team].append(cv2.cvtColor(c, cv2.COLOR_BGR2HSV_FULL).reshape(-1, 3))
    names, colors = [], []
    for team in (0, 1):
        hsv = np.concatenate(px[team] or [np.zeros((1, 3), np.uint8)]).astype(float) / [255 / 360, 255, 255]
        hue, sat, val = hsv.T
        strong = (sat > 0.35) & (val > 0.25) & (np.abs((hue - np.median(turf) + 180) % 360 - 180) > 20)   # not grass
        if strong.mean() < 0.25:
            v = np.median(val)
            names.append('white' if v > 0.6 else 'black' if v < 0.3 else 'grey')
            colors.append({'white': '#ffffff', 'black': '#17191a', 'grey': '#6b7175'}[names[-1]])
            continue
        count = np.bincount((hue[strong] // 10).astype(int) % 36, minlength=36)
        top = (count + np.roll(count, 1) + np.roll(count, -1)).argmax()       # the busiest 30 degrees
        near = strong & (np.abs((hue - top * 10 - 5 + 180) % 360 - 180) < 15)
        h = np.angle(np.exp(1j * np.radians(hue[near])).mean(), deg=True) % 360
        names.append(next(n for top, n in HUES if h < top))
        r, g, b = colorsys.hsv_to_rgb(h / 360, max(np.median(sat[near]), 0.7), 0.92 if 35 < h < 75 else min(max(np.median(val[near]), 0.72), 0.85))
        colors.append('#%02x%02x%02x' % (round(r * 255), round(g * 255), round(b * 255)))
    if names[0] == names[1]:
        names = [names[0] + ' 1', names[1] + ' 2']
    return [n.capitalize() for n in names], colors


def defends(players, n):
    """Which goal each team defends (its x, 0 or the far end): the team whose deepest players are nearer an end."""
    side = {}
    for team in (0, 1):
        X = np.array([p['x'] for p in players.values() if p['team'] == team]).reshape(-1, n)
        side[team] = (np.nanmedian(np.nanmin(X, 0)) if len(X) else np.nan, np.nanmedian(np.nanmax(X, 0)) if len(X) else np.nan)
    s = side[0][0] - side[1][0] + side[0][1] - side[1][1]
    return {0: 0.0, 1: pitch.L} if s < 0 else {0: pitch.L, 1: 0.0}


def on_pitch(players):
    """Leave out people who stay off the pitch (staff, substitutes warming up): feet more than a meter beyond a line in
    most frames. Someone who stays just outside a touchline, running along it, is an assistant referee."""
    out = {}
    for k, p in players.items():
        x, y = p['x'][np.isfinite(p['x'])], p['y'][np.isfinite(p['y'])]
        beyond = np.maximum.reduce([-x, x - pitch.L, -y, y - pitch.W])
        if (beyond > 1).mean() > 0.5:
            continue
        if (beyond > 0).mean() > 0.5 and np.median(np.minimum(np.abs(y), np.abs(y - pitch.W))) < 2:
            p = dict(p, team=replay.REFEREE)
        out[k] = p
    return out


def make(name):
    cut = source(name)
    title, *_ = CLIPS[name]
    d = minimap.first_pass(cut, None, name)
    n, size, fps = len(d['tops']), d['size'], d['fps']
    shots = minimap.calibrate_all(d)
    rows, _ = minimap.locate_people(d, shots)
    ball, seen = np.full((n, 3), np.nan), np.zeros(n, bool)
    view, cams = [None] * n, [None] * n
    for a, b, c, _ in shots:
        if c is None:
            continue
        uv = minimap.ball_sightings(d, a, b, c)
        ok = np.flatnonzero(np.isfinite(uv[:, 0]))
        ball[a:b], seen[a:b] = replay.ball_path(c, ok, uv[ok], size, fps)
        for i in range(a, b):
            view[i] = minimap.view(c, i - a, size)
            cams[i] = (c, i - a)
    players = replay.finish_people(rows, n, fps, view)
    players = on_pitch(players)
    owner = replay.possession(players, ball, seen, fps)
    names, colors = kits(cut, rows, fps)
    scale = WIDE / size[0]

    def px(i, X):
        c, j = cams[i]
        uv, z = pitch.project(c['S'][j], c['g'], np.atleast_2d(X), size)
        return np.where(z[:, None] > 1, uv * scale, np.nan)

    people = []
    for k, p in players.items():
        u = np.full(n, np.nan); v = np.full(n, np.nan)
        for i in np.flatnonzero(p['alpha'] > 0):
            if cams[i]:
                u[i], v[i] = px(i, [p['x'][i], p['y'][i]])[0]
        people.append(dict(id=int(k), team=p['team'], x=dm(p['x']), y=dm(p['y']), u=whole(u), v=whole(v),
                           a=[round(float(q), 2) for q in p['alpha']], h=whole(p['h'] * scale)))
    bu = np.full(n, np.nan); bv = np.full(n, np.nan); gu = np.full(n, np.nan); gv = np.full(n, np.nan)
    for i in np.flatnonzero(np.isfinite(ball[:, 0])):
        if cams[i]:
            bu[i], bv[i] = px(i, ball[i])[0]
            gu[i], gv[i] = px(i, ball[i, :2])[0]               # the spot on the grass under it
    clip = dict(title=title, fps=fps, frames=n, size=[WIDE, HIGH], pitch=[pitch.L, pitch.W], defends=defends(players, n),
                teams=names, colors=colors,
                people=people,
                ball=dict(x=dm(ball[:, 0]), y=dm(ball[:, 1]), z=dm(-ball[:, 2]), u=whole(bu), v=whole(bv), gu=whole(gu),
                          gv=whole(gv), seen=seen.astype(int).tolist()),
                owner=owner.tolist(),
                view=[None if q is None else dm(simplify(q)) for q in view])
    WEB.mkdir(parents=True, exist_ok=True)
    clip['ground'] = ground.rows(ground.solve(clip)[0])   # lets the page paint on the grass
    (WEB / f'{name}.json').write_text(json.dumps(clip, separators=(',', ':')))
    for_web(cut, name)
    shown = np.isfinite(ball[:, 0])
    print(f'{name}: {len(people)} people, ball shown in {shown.mean():.0%} of frames ({seen.mean():.0%} seen), '
          f'in the air in {(shown & (-ball[:, 2] > 0.5)).mean():.0%}')


def dm(a):
    """Metres -> whole decimetres, None where unknown: small files, still 10 cm steps."""
    return [None if not np.isfinite(q) else int(round(q * 10)) for q in np.ravel(a)]


def whole(a):
    return [None if not np.isfinite(q) else int(round(q)) for q in np.ravel(a)]


def simplify(poly):
    """The view polygon with fewer corners, clipped to near the pitch."""
    p = cv2.approxPolyDP(np.float32(poly.clip([-10, -10], [pitch.L + 10, pitch.W + 10])), 0.5, True)[:, 0]
    return p


if __name__ == '__main__':
    for name in sys.argv[1:] or CLIPS:
        make(name)
