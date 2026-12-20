"""Score the minimap against hand-labeled broadcast clips (SoccerNet Game State Reconstruction, labels by SoccerNet).

    python evaluate.py path/to/SNGS-116 path/to/SNGS-120 ...

The clips are for testing only: nothing here was trained on them, and they are not part of this repository.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import detect
from people import REFEREE, TEAM_A, TEAM_B


def truth(folder):
    """Per frame: people [(id, role, side, box, (x, y))] and the ball's box or None. x 0..105, y 0 (far) .. 68."""
    d = json.loads((Path(folder) / 'Labels-GameState.json').read_text())
    frame = {i['image_id']: int(Path(i['file_name']).stem) - 1 for i in d['images']}
    out = [dict(people=[], ball=None, other=[]) for _ in frame]
    for a in d['annotations']:
        if 'bbox_image' not in a:
            continue
        b, g, role = a['bbox_image'], a.get('bbox_pitch'), a['attributes']['role']
        box = np.array([b['x'], b['y'], b['x'] + b['w'], b['y'] + b['h']], float)
        xy = (g['x_bottom_middle'] + 52.5, g['y_bottom_middle'] + 34) if g else (np.nan, np.nan)
        f = out[frame[a['image_id']]]
        if role == 'ball':
            f['ball'] = box
        elif role == 'other':
            f['other'].append(box)
        else:
            f['people'].append((a['track_id'], role, a['attributes']['team'], box, xy))
    return out


def score(gt, rows, balls):
    """rows: per frame [(id, team, x, y, sigma, box)]; balls: per frame None or (x, y, sigma, air, u, v)."""
    match, real, extra = [], 0, 0
    for g, r in zip(gt, rows):
        real += len(g['people'])
        if not r:
            continue
        B = np.array([q[5] for q in r])
        if g['people']:
            iou = np.array([detect.overlap(p[3], B) for p in g['people']])
            for a, b in zip(*linear_sum_assignment(-iou)):
                if iou[a, b] > 0.5:
                    p, q = g['people'][a], r[b]
                    match.append((p[0], q[0], p[1], p[2], q[1], np.hypot(q[2] - p[4][0], q[3] - p[4][1]), q[4]))
        known = np.array([p[3] for p in g['people']] + g['other']).reshape(-1, 4)
        extra += sum(not (detect.overlap(q[5], known) > 0.3).any() for q in r)
    found, total = len(match), sum(len(r) for r in rows)
    err = np.array([m[5] for m in match])
    err = err[np.isfinite(err)]
    # identity F1: the best one-to-one pairing of true and tracked people over the clip
    G, P = ({v: k for k, v in enumerate(sorted({m[i] for m in match}))} for i in (0, 1))
    M = np.zeros((len(G), len(P)))
    for m in match:
        M[G[m[0]], P[m[1]]] += 1
    same = M[linear_sum_assignment(-M)].sum()
    last, switches = {}, 0
    for m in match:
        switches += last.get(m[0], m[1]) != m[1]
        last[m[0]] = m[1]
    ab = {(side, t): sum(m[2] != 'referee' and m[3] == side and m[4] == t for m in match) for side in ('left', 'right') for t in (TEAM_A, TEAM_B)}
    players = sum(m[2] != 'referee' for m in match)
    refs = [m[4] == REFEREE for m in match if m[2] == 'referee']
    seen = [(g['ball'], b) for g, b in zip(gt, balls) if g['ball'] is not None]
    hit = sum(b is not None and np.hypot((g[0] + g[2]) / 2 - b[4], (g[1] + g[3]) / 2 - b[5]) < 20 for g, b in seen)
    return dict(people_found=found / max(real, 1), false_people=extra / max(total, 1), error_median=np.median(err) if len(err) else np.nan,
                error_95=np.percentile(err, 95) if len(err) else np.nan, identity=2 * same / max(real + total, 1), switches=switches,
                team=max(ab['left', TEAM_A] + ab['right', TEAM_B], ab['left', TEAM_B] + ab['right', TEAM_A]) / max(players, 1),
                referee=np.mean(refs) if refs else np.nan, ball_found=hit / max(len(seen), 1),
                ball_wrong=sum(b is not None for _, b in seen) / max(len(seen), 1) - hit / max(len(seen), 1))


def main(folders):
    import minimap
    S = []
    for f in folders:
        d = minimap.first_pass(Path(f) / 'img1' / '%06d.jpg', None, Path(f).name)
        S.append(score(truth(f), *minimap.locate_people(d, minimap.calibrate_all(d))))
        print(Path(f).name, '  '.join(f'{k} {v:.3g}' for k, v in S[-1].items()), flush=True)
    print('mean ', '  '.join(f'{k} {np.nanmean([s[k] for s in S]):.3g}' for k in S[0]))


if __name__ == '__main__':
    main(sys.argv[1:] or sys.exit(__doc__))
