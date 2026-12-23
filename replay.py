"""Finish a whole clip for playback: steady tracks for the people and one path for the ball, worked out with the past
and the future both known. minimap.py follows people frame by frame; this looks at the clip as a whole afterwards.
"""
import cv2
import numpy as np

import pitch
from people import REFEREE, UNKNOWN

SHORTEST = 0.8          # s: tracks shorter than this are dropped as false
TWIN_M = 1.0            # m: two tracks of one team this close for most of their overlap are one person
SHADOW_M = 3.0          # m: a "referee" who never gets further than this from one player is that player, seen twice
RUN = 8.0               # m/s: how fast a player can have moved while unseen
REJOIN = 8.0            # s: the longest gap across which one player's track is picked up again
FILL = 2.0              # s: gaps up to this long are filled in; longer ones fade out and in
FADE = 0.3              # s: how long a dot takes to fade in or out
STEADY = 0.2            # s: the smoothing width for people
GRAVITY = 9.81
BALL_PX = 3.0           # how well the detector places the ball, in pixels at 1920 wide
BALL_GAP = 1.5          # s: the longest stretch without a sighting that the ball's path is carried across
BALL_SEG = 4.0          # s: the longest piece of ball path with one motion (rolling, or one flight)
NEW_PIECE, FLIGHT = 12.0, 18.0      # what starting a new piece, or a flight, costs in the path fit (in squared pixel errors)
HOLD, LOOSE = 1.5, 2.5  # m: closer than HOLD a player has the ball; further than LOOSE from them it is loose
CLEAR = 1.0             # m: how much nearer than anyone else the player on the ball must be
GUESS = 0.4             # s: after this long without a sighting of the ball, nobody is said to have it


def in_view(poly, xy, margin=1.0):
    """Whether pitch points (N,2) are inside the camera's view polygon (metres), by at least margin."""
    p = np.float32(poly)
    return np.array([cv2.pointPolygonTest(p, (float(x), float(y)), True) > margin for x, y in xy])


def gather(rows):
    """Per-frame rows (id, team, x, y, sigma, box) -> {id: dict(team, f (N,), xy (N,2), h (N,))}."""
    T = {}
    for i, r in enumerate(rows):
        for tid, team, x, y, _, box in r:
            t = T.setdefault(tid, dict(teams=[], f=[], xy=[], h=[]))
            t['teams'].append(team); t['f'].append(i); t['xy'].append((x, y)); t['h'].append(box[3] - box[1])
    for t in T.values():
        t['team'] = np.bincount(t.pop('teams')).argmax()
        t['f'], t['xy'], t['h'] = np.array(t['f']), np.array(t['xy'], float), np.array(t['h'], float)
    return T


def merge(a, b):
    """One track from two; where both saw the player, the mean."""
    f = np.union1d(a['f'], b['f'])
    xy, h, n = np.zeros((len(f), 2)), np.zeros(len(f)), np.zeros(len(f))
    for t in (a, b):
        k = np.searchsorted(f, t['f'])
        np.add.at(xy, k, t['xy']); np.add.at(h, k, t['h']); np.add.at(n, k, 1)
    team = a['team'] if len(a['f']) >= len(b['f']) else b['team']
    return dict(team=team, f=f, xy=xy / n[:, None], h=h / n)


def drop_twins(T):
    """Two tracks of one team that stay together are the same person seen twice."""
    again = True
    while again:
        again = False
        for a in list(T):
            for b in list(T):
                if a >= b or a not in T or b not in T or T[a]['team'] != T[b]['team']:
                    continue
                both, ia, ib = np.intersect1d(T[a]['f'], T[b]['f'], return_indices=True)
                if len(both) < 0.5 * min(len(T[a]['f']), len(T[b]['f'])):
                    continue
                if np.median(np.linalg.norm(T[a]['xy'][ia] - T[b]['xy'][ib], axis=1)) < TWIN_M:
                    T[a] = merge(T[a], T.pop(b))
                    again = True
    return T


def drop_shadows(T):
    """A second box low on a player can miss the shirt and pass for a referee. It moves with the player all the time."""
    def shadow(a, b):
        both, ia, ib = np.intersect1d(T[a]['f'], T[b]['f'], return_indices=True)
        return (len(both) > 0.9 * len(T[a]['f'])
                and np.percentile(np.linalg.norm(T[a]['xy'][ia] - T[b]['xy'][ib], axis=1), 90) < SHADOW_M)
    return {a: t for a, t in T.items()
            if t['team'] != REFEREE or not any(u['team'] != REFEREE and shadow(a, b) for b, u in T.items())}


def rejoin(T, fps):
    """Pick up a player again after they were lost or left the picture: the end of one track and the start of a later
    one, in the same kit, close enough to have run between them. The closest pairs are joined first."""
    from scipy.optimize import linear_sum_assignment
    while True:
        ids = list(T)
        cost = np.full((len(ids), len(ids)), np.inf)
        for p, a in enumerate(ids):
            A = T[a]
            for q, b in enumerate(ids):
                B = T[b]
                gap = (B['f'][0] - A['f'][-1]) / fps
                if a == b or A['team'] != B['team'] or not 0 < gap <= REJOIN:
                    continue
                miss = np.linalg.norm(B['xy'][:5].mean(0) - A['xy'][-5:].mean(0))
                if miss < 2 + RUN * gap:
                    cost[p, q] = miss / (2 + RUN * gap) + gap / REJOIN
        if not np.isfinite(cost).any():
            return T
        r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
        pairs = sorted((cost[p, q], ids[p], ids[q]) for p, q in zip(r, c) if np.isfinite(cost[p, q]))
        used = set()
        for _, a, b in pairs:
            if a in used or b in used:
                continue
            T[a] = merge(T[a], T.pop(b))
            used |= {a, b}


def steady(f, xy, fps):
    """Smooth and fill: a local straight-line fit, Gaussian-weighted over STEADY seconds, at every frame from the first
    sighting to the last; across longer gaps, a straight line between the smoothed ends. Returns frames (M,) and
    positions (M,2)."""
    every = np.arange(f[0], f[-1] + 1)
    out = np.full((len(every), 2), np.nan)
    for k, i in enumerate(every):
        w = np.exp(-0.5 * ((f - i) / (STEADY * fps)) ** 2)
        if w.sum() > 0.05:
            A = np.c_[np.ones(len(f)), (f - i) / fps]
            out[k] = np.linalg.lstsq(A.T * w @ A + np.eye(2) * 1e-6, A.T * w @ xy, rcond=None)[0][0]
    ok = np.isfinite(out[:, 0])
    for j in (0, 1):
        out[:, j] = np.interp(every, every[ok], out[ok, j])
    return every, out


def fade(shown, fps, first=False, last=False):
    """Opacity per frame: 1 where shown, ramping over FADE seconds at each start and end, so nothing blinks. A track
    that starts with the clip (first) or ends with it (last) is drawn fully there."""
    n, k = len(shown), max(1, round(FADE * fps))
    up = np.zeros(n)
    run = k if first else 0
    for i in range(n):                          # frames since the dot appeared
        run = run + 1 if shown[i] else 0
        up[i] = run
    down = np.zeros(n)
    run = k if last else 0
    for i in range(n - 1, -1, -1):              # frames until it goes
        run = run + 1 if shown[i] else 0
        down[i] = run
    return np.minimum(1, np.minimum(up, down) / k)


def finish_people(rows, n, fps, views):
    """Whole-clip tracks: drop short false ones, merge doubles, pick players up again, fill gaps, smooth. A player is
    hidden only while unseen and outside the camera's view (views[i]: the view polygon of frame i, or None).
    Returns {id: dict(team, x (n,), y (n,), alpha (n,), h (n,))} with nan where the player is not drawn."""
    T = {k: t for k, t in gather(rows).items() if len(t['f']) >= SHORTEST * fps}
    T = rejoin(drop_shadows(drop_twins(T)), fps)
    out = {}
    for k, t in T.items():
        if len(t['f']) < SHORTEST * fps or t['team'] == UNKNOWN and len(t['f']) < 3 * fps:
            continue
        every, xy = steady(t['f'], t['xy'], fps)
        if every[0] <= FILL * fps:                  # seen from near the start: there from the first frame
            xy, every = np.r_[np.repeat(xy[:1], every[0], 0), xy], np.r_[np.arange(every[0]), every]
        if every[-1] >= n - 1 - FILL * fps:         # and to the last
            more = np.arange(every[-1] + 1, n)
            xy, every = np.r_[xy, np.repeat(xy[-1:], len(more), 0)], np.r_[every, more]
        shown = np.ones(len(every), bool)
        for a, g in zip(t['f'][:-1], np.diff(t['f'])):
            for i in range(a + 1, a + g) if g > FILL * fps else ():
                shown[i - every[0]] = views[i] is not None and in_view(views[i], xy[i - every[0]:i - every[0] + 1], -1.0)[0]
        a = np.zeros(n); x = np.full(n, np.nan); y = np.full(n, np.nan); h = np.full(n, np.nan)
        a[every] = fade(shown, fps, every[0] == 0, every[-1] == n - 1)
        x[every], y[every] = xy.T
        h[every] = np.interp(every, t['f'], t['h'])
        x[a == 0] = y[a == 0] = np.nan
        out[k] = dict(team=int(t['team']), x=x, y=y, alpha=a, h=h)
    return out


def rays(c, i, uv, size):
    """Unit rays through pixels uv (M,2) of the shot's frame i."""
    d = pitch.px_to_rays(c['S'][i], c['g'], uv, size)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def ball_terms(c, frames, uv, size, fps, air):
    """For each sighting, the linear least-squares rows that say 'the ball lies on this ray', scaled to pixels.
    Unknowns: position and velocity at time 0, (x, y) each on the grass, (x, y, z) each in the air (z points down)."""
    C = np.asarray(c['g'][:3], float)
    J, Y = [], []
    for i, q in zip(frames, uv):
        d = rays(c, i, q[None], size)[0]
        ground = C - d * C[2] / d[2] if d[2] > 1e-3 else C + d * 80
        rng = np.linalg.norm(ground - C)
        M = (np.eye(3) - np.outer(d, d)) * np.exp(c['S'][i][3]) / rng / (BALL_PX * size[0] / 1920)
        t = i / fps
        if air:
            J.append(np.c_[M, M * t]); Y.append(M @ (C - [0, 0, 0.5 * GRAVITY * t * t]))
        else:
            J.append(np.c_[M[:, :2], M[:, :2] * t]); Y.append(M @ C)
    return np.array(J), np.array(Y)


def ball_path(c, frames, uv, size, fps):
    """One path through the sightings (frames (N,), uv (N,2)) of one shot: pieces that each roll in a straight line or
    fly as a thrown stone does, with the cut points chosen to explain the sightings best (dynamic programming).
    Returns per frame of the shot the ball's world position (x, y, z down) and whether it was seen there, or nan."""
    n = len(c['S'])
    out, seen = np.full((n, 3), np.nan), np.zeros(n, bool)
    if len(frames) < 3:
        return out, seen
    terms = {air: ball_terms(c, frames, uv, size, fps, air) for air in (False, True)}
    pre = {}
    for air, (J, Y) in terms.items():
        N = np.cumsum(np.einsum('nij,nik->njk', J, J), 0)
        r = np.cumsum(np.einsum('nij,ni->nj', J, Y), 0)
        yy = np.cumsum(np.einsum('ni,ni->n', Y, Y))
        pre[air] = (np.r_[np.zeros((1,) + N.shape[1:]), N], np.r_[np.zeros((1, r.shape[1])), r], np.r_[0, yy])

    def fit(p, q, air):
        """Best motion for sightings p..q-1 and its cost, or None if it is not a possible one."""
        N, r, yy = (v[q] - v[p] for v in pre[air])
        try:
            x = np.linalg.solve(N + np.eye(len(N)) * 1e-9, r)
        except np.linalg.LinAlgError:
            return None
        err = max(0.0, x @ N @ x - 2 * x @ r + yy)
        t = frames[p:q] / fps
        if air:
            if q - p < 6:
                return None
            z = x[2] + x[5] * t + 0.5 * GRAVITY * t * t
            top = -z.min()
            if z.max() > 0.3 or top < 0.5 or top > 40 or np.linalg.norm(x[3:5]) > 40:
                return None
            return err + NEW_PIECE + FLIGHT, x
        if np.linalg.norm(x[2:]) > 40:
            return None
        return err + NEW_PIECE, x

    m = len(frames)
    best = np.full(m + 1, np.inf); best[0] = 0
    back = [None] * (m + 1)
    for q in range(1, m + 1):
        for p in range(q - 1, -1, -1):
            if (frames[q - 1] - frames[p]) / fps > BALL_SEG:
                break
            if p < q - 1 and (frames[p + 1] - frames[p]) / fps > BALL_GAP:
                break
            for air in (False, True):
                got = fit(p, q, air)
                if got and best[p] + got[0] < best[q]:
                    best[q], back[q] = best[p] + got[0], (p, air, got[1])
        if not np.isfinite(best[q]):                    # a lone sighting after a long gap starts afresh
            best[q], back[q] = best[q - 1] + NEW_PIECE, (q - 1, False, None)
    pieces, q = [], m
    while q > 0:
        p, air, x = back[q]
        pieces.append((p, q, air, x))
        q = p
    pieces.reverse()

    def at(piece, i):
        p, q, air, x = piece
        t = i / fps
        if x is None:
            return None
        if air:
            return x[:3] + x[3:] * t + [0, 0, 0.5 * GRAVITY * t * t]
        return np.r_[x[:2] + x[2:] * t, 0]

    for k, piece in enumerate(pieces):
        p, q = piece[:2]
        for i in range(frames[p], frames[q - 1] + 1):
            v = at(piece, i)
            if v is not None:
                out[i] = v
        if k + 1 < len(pieces):                         # carry the path across the hidden stretch to the next piece
            a, b = frames[q - 1], frames[pieces[k + 1][0]]
            if 1 < b - a <= BALL_GAP * fps:
                u, w = at(piece, a), at(pieces[k + 1], b)
                if u is not None and w is not None:
                    for i in range(a + 1, b):
                        out[i] = u + (w - u) * (i - a) / (b - a)
    seen[frames] = True
    out[:, 2] = np.minimum(out[:, 2], 0)                # never under the grass
    return out, seen


def possession(players, ball, seen, fps):
    """Who has the ball in each frame (player id or -1): the nearest player within HOLD metres while the ball is low,
    kept until the ball is LOOSE metres from them, and only counted after 0.2 s so a ball passing by is not. Nobody
    has it when another player is nearly as near (CLEAR), or when the ball has not been seen for GUESS seconds."""
    n = len(ball)
    ids = list(players)
    if not ids:
        return np.full(n, -1)
    X = np.array([players[k]['x'] for k in ids]); Y = np.array([players[k]['y'] for k in ids])
    team = np.array([players[k]['team'] for k in ids])
    D = np.hypot(X - ball[:, 0], Y - ball[:, 1])
    D[team == REFEREE] = np.inf
    D = np.nan_to_num(D, nan=np.inf)
    since = np.zeros(n)                                 # frames since the ball was last seen
    for i in range(n):
        since[i] = 0 if seen[i] else since[i - 1] + 1 if i else np.inf
    low = (-ball[:, 2] < 1.5) & (since <= GUESS * fps)
    two = np.sort(D, 0)[:2] if len(ids) > 1 else np.r_[D, np.full((1, n), np.inf)]
    near = np.where(low & np.isfinite(ball[:, 0]) & (two[0] < HOLD) & (two[1] - two[0] > CLEAR), D.argmin(0), -1)
    owner, out, run, cand = -1, np.full(n, -1), 0, -1
    for i in range(n):
        if owner >= 0 and not (D[owner, i] < LOOSE and low[i]):
            owner = -1
        if near[i] >= 0 and near[i] != owner:
            run = run + 1 if near[i] == cand else 1
            cand = near[i]
            if run >= 0.2 * fps:
                owner = cand
        else:
            run, cand = 0, -1
        out[i] = ids[owner] if owner >= 0 else -1
    return out


if __name__ == '__main__':
    # A quick check of the rules above: python replay.py
    assert (fade(np.ones(10, bool), 25, True, True) == 1).all() and fade(np.ones(30, bool), 25)[0] < 1
    n, fps = 50, 25
    one = dict(team=0, x=np.full(n, 10.0), y=np.full(n, 10.0))
    two = dict(team=1, x=np.full(n, 13.0), y=np.full(n, 10.0))
    ball = np.c_[np.full(n, 10.5), np.full(n, 10.0), np.zeros(n)]
    seen = np.ones(n, bool)
    assert (possession({1: one, 2: two}, ball, seen, fps)[10:] == 1).all(), 'a clear owner'
    two['x'][:] = 11.2
    assert (possession({1: one, 2: two}, ball, seen, fps) == -1).all(), 'two players nearly as near: nobody'
    two['x'][:] = 13.0
    seen[20:] = False
    got = possession({1: one, 2: two}, ball, seen, fps)
    assert got[19] == 1 and (got[20 + int(GUESS * fps) + 1:] == -1).all(), 'nobody once the ball is a guess'
    f = np.arange(50)
    walk = np.c_[f * 0.2, np.zeros(50)]
    T = {1: dict(team=0, f=f, xy=walk), 2: dict(team=REFEREE, f=f[10:40], xy=walk[10:40] + [0.5, 2.5]),
         3: dict(team=REFEREE, f=f, xy=walk[::-1] + [0, 1.0])}
    assert set(drop_shadows(T)) == {1, 3}, 'a shadow goes, a referee who runs past stays'
    print('replay: fade, possession and shadow rules hold')
