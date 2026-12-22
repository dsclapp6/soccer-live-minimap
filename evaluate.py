"""Score the minimap against hand-labeled broadcast clips (SoccerNet Game State Reconstruction, labels by SoccerNet).

    python evaluate.py path/to/SNGS-116 path/to/SNGS-120 ...             the whole program
    python evaluate.py --boxes path/to/SNGS-116 ...                      the camera alone: people as labeled, not as detected
    python evaluate.py --pieces path/to/SNGS-116 ...                     the clips cut to many short lengths
    python evaluate.py --ball path/to/SNGS-116 ...                       the ball as the website shows it

The clips are for testing only: nothing here was trained on them, and they are not part of this repository.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import detect
import minimap
import pitch
import replay
from people import REFEREE, TEAM_A, TEAM_B


FRAMES = 375           # the first 15 seconds of each clip


def truth(folder):
    """Per frame: people [(id, role, side, box, (x, y))] and the ball's box or None. x 0..105, y 0 (far) .. 68."""
    d = json.loads((Path(folder) / 'Labels-GameState.json').read_text())
    frame = {i['image_id']: int(Path(i['file_name']).stem) - 1 for i in d['images']}
    out = [dict(people=[], ball=None, ball_xy=(np.nan, np.nan), other=[]) for _ in frame]
    for a in d['annotations']:
        if 'bbox_image' not in a:
            continue
        b, g, role = a['bbox_image'], a.get('bbox_pitch'), a['attributes']['role']
        box = np.array([b['x'], b['y'], b['x'] + b['w'], b['y'] + b['h']], float)
        xy = (g['x_bottom_middle'] + 52.5, g['y_bottom_middle'] + 34) if g else (np.nan, np.nan)
        f = out[frame[a['image_id']]]
        if role == 'ball':
            f['ball'], f['ball_xy'] = box, xy
        elif role == 'other':
            f['other'].append(box)
        else:
            f['people'].append((a['track_id'], role, a['attributes']['team'], box, xy))
    return out[:FRAMES]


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
    err, said = np.array([m[5:7] for m in match]).reshape(-1, 2).T
    said, err = said[np.isfinite(err)], err[np.isfinite(err)]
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
                error_95=np.percentile(err, 95) if len(err) else np.nan, inside=np.mean(err < 2 * said) if len(err) else np.nan, identity=2 * same / max(real + total, 1), switches=switches,
                team=max(ab['left', TEAM_A] + ab['right', TEAM_B], ab['left', TEAM_B] + ab['right', TEAM_A]) / max(players, 1),
                referee=np.mean(refs) if refs else np.nan, ball_found=hit / max(len(seen), 1),
                ball_wrong=sum(b is not None for _, b in seen) / max(len(seen), 1) - hit / max(len(seen), 1))


def labeled_feet(gt, d, shots):
    """The camera fit by itself: where the labeled feet land on the map. Errors and stated errors, in meters."""
    err, said = [], []
    for a, b, c, _ in shots:
        for i in range(a, b) if c else ():
            P = [(p[3], p[4]) for p in gt[i]['people'] if np.isfinite(p[4][0]) and p[3][3] < d['size'][1] - 3]
            if P:
                foot = np.array([((q[0] + q[2]) / 2, q[3]) for q, _ in P])
                xy, s = minimap.place(c, i - a, foot, d['size'])
                ok = s < minimap.HIDE
                err += list(np.linalg.norm(xy - [p for _, p in P], axis=1)[ok]); said += list(s[ok])
    return np.array(err), np.array(said)


LENGTHS = {12: 4, 25: 4, 50: 4, 100: 3, 200: 2, 375: 1}         # frames in a piece: how many to cut from each clip


def piece(d, a, b):
    """Frames a to b of a first pass, as if the video had been cut there."""
    return dict(d, people=d['people'][a:b], ball=d['ball'][a:b], tops=d['tops'][a:b], flows=d['flows'][a:b - 1], cut=d['cut'][a:b - 1],
                kps={i - a: k for i, k in d['kps'].items() if a <= i < b})


def pieces(folders):
    """Does a short clip get a right map or none? A wrong map is one that is typically more than 2 m off."""
    got = {n: [] for n in LENGTHS}
    for f in folders:
        d, gt = first_pass(f), truth(f)
        for n, k in LENGTHS.items():
            for a in np.linspace(0, len(gt) - n, k).astype(int):
                cut = piece(d, a, a + n)
                shots = minimap.calibrate_all(cut)
                e, _ = labeled_feet(gt[a:a + n], cut, shots)
                got[n].append(np.median(e) if len(e) else np.nan)
                print(f"{Path(f).name} frames {a}-{a + n - 1}: {'no map' if np.isnan(got[n][-1]) else f'{got[n][-1]:.2f} m off'}", flush=True)
    for n, e in got.items():
        e = np.array(e)
        on = e[np.isfinite(e)]
        print(f'{n} frames: {len(on)} of {len(e)} pieces got a map, {(on > 2).sum()} of them a wrong one' + (f', typically {np.median(on):.2f} m off, worst {on.max():.2f} m' if len(on) else ''))


def ball_score(gt, d, shots):
    """The ball as the website shows it (a path fitted over the whole shot): the share of
    labeled frames where it is within 2 m of the label. Both are where the line of sight to the ball meets the grass,
    as the labels are, so a ball in the air is judged where it appears to be. A frame without our ball is a miss."""
    size, fps = d['size'], d['fps']
    ours = np.full((len(gt), 2), np.nan)
    for a, b, c, _ in shots:
        if c is None:
            continue
        uv = minimap.ball_sightings(d, a, b, c)
        ok = np.flatnonzero(np.isfinite(uv[:, 0]))
        X, _ = replay.ball_path(c, ok, uv[ok], size, fps)
        for j in np.flatnonzero(np.isfinite(X[:, 0])):
            ours[a + j] = pitch.to_pitch(c['S'][j], c['g'], pitch.project(c['S'][j], c['g'], X[j:j + 1], size)[0], size)[0]
    label = np.array([g['ball_xy'] for g in gt], float)
    on = np.isfinite(label[:, 0])
    return dict(ball_within_2m=np.mean(np.linalg.norm(ours[on] - label[on], axis=1) < 2), ball_shown=np.isfinite(ours[on, 0]).mean())


def first_pass(folder):
    return minimap.first_pass(Path(folder) / 'img1' / '%06d.jpg', FRAMES, Path(folder).name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('clips', nargs='+')
    ap.add_argument('--boxes', action='store_true')
    ap.add_argument('--pieces', action='store_true')
    ap.add_argument('--ball', action='store_true')
    a = ap.parse_args()
    if a.pieces:
        return pieces(a.clips)
    S = []
    for f in a.clips:
        d = first_pass(f)
        shots = minimap.calibrate_all(d)
        if a.ball:
            S.append(ball_score(truth(f), d, shots))
        elif a.boxes:
            e, said = labeled_feet(truth(f), d, shots)
            S.append(dict(error_median=np.median(e), error_95=np.percentile(e, 95), inside=np.mean(e < 2 * said)) if len(e) else {})
        else:
            S.append(score(truth(f), *minimap.locate_people(d, shots)))
        print(Path(f).name, '  '.join(f'{k} {v:.3g}' for k, v in S[-1].items()) or 'no map', flush=True)
    print('mean ', '  '.join(f'{k} {np.nanmean([s.get(k, np.nan) for s in S]):.3g}' for k in next((s for s in S if s), {})))


if __name__ == '__main__':
    main()
