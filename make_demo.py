"""Make the website's demo files: run the whole program on each stock clip, finish the tracks with the whole clip
known (replay.py), and write what the page plays back.

    python make_demo.py            every clip in CLIPS -> web/clips/<name>.mp4, .json, .jpg
    python make_demo.py corner     one of them

The source videos are downloaded from Wikimedia Commons into data/ the first time. Needs ffmpeg (requirements-demo.txt).
"""
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

import minimap
import pitch
import replay

HERE = Path(__file__).parent
WEB = HERE / 'web' / 'clips'
WIDE, HIGH = 960, 540            # the video on the page; positions in the files are in its pixels
COMMONS = 'https://upload.wikimedia.org/wikipedia/commons/'
CLIPS = {
    # name: (title on the page, source file on Commons, start and end in seconds, frames per second)
    'corner': ('Corner and goal', '4/46/Samsunspor-Trabzonspor_ma%C3%A7%C4%B1_%284.1.25%29_ikinci_gol.webm', 0, 15.4, 30),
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


HUES = ((20, 'red'), (45, 'orange'), (70, 'yellow'), (160, 'green'), (210, 'light blue'), (255, 'blue'), (300, 'purple'),
        (340, 'pink'), (360, 'red'))     # names of shirt colors by the upper end of their hue, in degrees


def kit_names(d, rows):
    """The shirt color of each team in words, from the typical shirt of the people the program put in it. Shirts look
    paler from far away, so a little color is enough to name it."""
    shirts = {0: [], 1: []}
    for i, r in enumerate(rows):
        boxes, kits = d['people'][i]
        for _, team, *_, box in r:
            if team in shirts and len(boxes):
                shirts[team].append(kits[np.abs(boxes[:, :4] - box[:4]).sum(1).argmin(), :3])
    names = []
    for team in (0, 1):
        k = np.array(shirts[team]).reshape(-1, 3)
        b, g, r = np.nanmedian(k, 0) if np.isfinite(k).all(1).any() else (128, 128, 128)
        hi, lo = max(b, g, r), min(b, g, r)
        if hi - lo < 0.15 * hi:
            names.append('white' if hi > 170 else 'black' if hi < 70 else 'grey')
            continue
        hue = (60 * ((g - b) / (hi - lo) if hi == r else 2 + (b - r) / (hi - lo) if hi == g else 4 + (r - g) / (hi - lo))) % 360
        names.append(next(n for top, n in HUES if hue < top))
    if names[0] == names[1]:
        names = [names[0] + ' 1', names[1] + ' 2']
    return [n.capitalize() for n in names]


def defends(players, n):
    """Which goal each team defends (its x, 0 or the far end): the team whose deepest players are nearer an end."""
    side = {}
    for team in (0, 1):
        X = np.array([p['x'] for p in players.values() if p['team'] == team]).reshape(-1, n)
        side[team] = (np.nanmedian(np.nanmin(X, 0)) if len(X) else np.nan, np.nanmedian(np.nanmax(X, 0)) if len(X) else np.nan)
    s = side[0][0] - side[1][0] + side[0][1] - side[1][1]
    return {0: 0.0, 1: pitch.L} if s < 0 else {0: pitch.L, 1: 0.0}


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
    owner = replay.possession(players, ball, fps)
    scale = WIDE / size[0]

    def px(i, X):
        c, j = cams[i]
        uv, z = pitch.project(c['S'][j], c['g'], np.atleast_2d(X), size)
        return np.where(z[:, None] > 1, uv * scale, np.nan)

    people = []
    for k, p in players.items():
        if not (-3 < np.nanmedian(p['x']) < pitch.L + 3 and -3 < np.nanmedian(p['y']) < pitch.W + 3):
            continue                                    # staff and substitutes beside the pitch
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
                teams=kit_names(d, rows),
                people=people,
                ball=dict(x=dm(ball[:, 0]), y=dm(ball[:, 1]), z=dm(-ball[:, 2]), u=whole(bu), v=whole(bv), gu=whole(gu),
                          gv=whole(gv), seen=seen.astype(int).tolist()),
                owner=owner.tolist(),
                view=[None if q is None else dm(simplify(q)) for q in view])
    WEB.mkdir(parents=True, exist_ok=True)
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
