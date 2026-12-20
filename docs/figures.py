"""Draws docs/steps.jpg, the README's "how it works" picture, from what minimap.py really computed on the demo clip.

Run after `python minimap.py demo/corner.mp4`:  python docs/figures.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import minimap  # noqa: E402
import pitch  # noqa: E402

CLIP, FRAME = HERE.parent / 'demo' / 'corner.mp4', 130
W, H, GAP = 880, 495, 24


def main():
    d = minimap.first_pass(CLIP, None, CLIP.stem)
    shots = minimap.calibrate_all(d)
    rows, balls = minimap.locate_people(d, shots)
    a, b, c = next(s for s in shots if s[0] <= FRAME < s[1])
    assert c and c['fitted'][FRAME - a], 'the demo clip is no longer fitted at this frame: pick another'
    frame = next(f for i, f in enumerate(minimap.frames_of(CLIP)) if i == FRAME)
    small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    k = W / d['size'][0]

    found = small.copy()
    for x0, y0, x1, y1, _ in d['people'][FRAME][0][d['people'][FRAME][0][:, 4] > 0.5] * [k, k, k, k, 1]:
        cv2.rectangle(found, (int(x0), int(y0)), (int(x1), int(y1)), (80, 225, 255), 2, cv2.LINE_AA)

    top = cv2.imdecode(d['tops'][FRAME], 0)
    paint = cv2.cvtColor(cv2.resize(cv2.convertScaleAbs(cv2.dilate(top, np.ones((3, 3))), alpha=4), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)

    fitted = small.copy()
    size = d['size']
    uv, z = pitch.project(c['S'][FRAME - a], c['g'], minimap.calibrate.LX, size)
    ok = (z > 1) & (np.abs(uv) < 4000).all(1)
    for j in np.flatnonzero(ok[:-1] & ok[1:] & (np.diff(minimap.calibrate.LID) == 0)):
        cv2.line(fitted, np.int32(uv[j] * k * 16), np.int32(uv[j + 1] * k * 16), (255, 225, 70), 3, cv2.LINE_AA, 4)

    p = minimap.blank_panel()
    for _, team, x, y, *_ in rows[FRAME]:
        cv2.circle(p, minimap.on_map([x, y]), 8 * 16, minimap.COL[team], -1, cv2.LINE_AA, 4)
    lo = minimap.MY - 18
    m = p[lo:lo + int(pitch.W * minimap.M) + 36]
    m = cv2.resize(m, (W, int(m.shape[0] * W / m.shape[1])), interpolation=cv2.INTER_CUBIC)
    cut = (m.shape[0] - H) // 2
    m = m[cut:cut + H]

    tiles = []
    for n, (img, name) in enumerate(((found, 'Find people'), (paint, 'Find the paint'), (fitted, 'Fit the camera'), (m, 'Draw the map'))):
        cv2.rectangle(img, (0, 0), (60 + 15 * len(name), 52), (23, 17, 13), -1)
        minimap.text(img, (18, 36), f'{n + 1}  {name}', 27)
        tiles.append(img)
    blank = np.full((H, GAP, 3), 255, np.uint8)
    top_row, low_row = np.hstack([tiles[0], blank, tiles[1]]), np.hstack([tiles[2], blank, tiles[3]])
    cv2.imwrite(str(HERE / 'steps.jpg'), np.vstack([top_row, np.full((GAP, top_row.shape[1], 3), 255, np.uint8), low_row]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == '__main__':
    main()
