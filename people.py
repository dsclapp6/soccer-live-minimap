"""Who is who: kit colors, tracks in pitch meters, teams, and the ball's path."""
import warnings
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import pitch

TEAM_A, TEAM_B, REFEREE, UNKNOWN = range(4)
KIT_GAP = 30.0          # two kits further apart than this (Lab units) are different kits
KIT_NOISE = 12.0        # how much one player's measured kit color wanders
ACCEL = 4.0             # m/s^2, how hard people change speed
SURE, FAINT = 0.6, 0.3   # detector scores: enough to start a track, enough to continue one
REACH = 3.0             # s, the longest gap over which two pieces of track are joined
warnings.filterwarnings('ignore', 'Mean of empty slice|All-NaN slice')     # a kit never seen stays nan


def kit(img, box):
    """Typical color of shirt, shorts and the grass at the feet (9 numbers: blue, green, red of each), without the grass
    that shows beside shirt and shorts. nan where too little of them is visible."""
    x0, y0, x1, y1 = (int(v) for v in box)
    w, h = x1 - x0, y1 - y0
    c = img[max(0, y0):y1, max(0, x0):x1]
    out = np.full((3, 3), np.nan)
    if c.shape[0] < 12 or c.shape[1] < 5:
        return out.ravel()
    c = cv2.resize(c, (24, 48))
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    beside = np.median(np.r_[lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)], 0)
    for i, (a, b) in enumerate(((8, 23), (24, 31))):
        p, q = lab[a:b, 6:18].reshape(-1, 3), c[a:b, 6:18].reshape(-1, 3)
        q = q[np.linalg.norm((p - beside) * [0.4, 1, 1], axis=1) > 12]
        if len(q) > 8:
            out[i] = q.mean(0)                      # stripes blend with distance, so blend them up close too
    near = img[max(0, y0 + h // 2):y1 + h // 8, max(0, x0 - w // 2):x1 + w // 2].reshape(-1, 3).astype(np.float32)
    near = near[(near[:, 1] > 1.1 * near[:, 0]) & (near[:, 1] > 1.04 * near[:, 2])]
    if len(near) >= 20:
        out[2] = np.median(near, 0)
    return out.ravel()


def same_light(kits):
    """Kits (N,9) of one shot as Lab colors of shirt and shorts (N,6), brightness weighted down, each as it would look
    on the shot's typical grass: a player in the sun then matches a teammate in the shade."""
    c = kits.reshape(-1, 3, 3)
    light = c[:, 2, 1]                                      # green alone: grass has too little blue to compare
    gain = np.nan_to_num(np.nanmedian(light) / np.maximum(light, 1), nan=1).clip(0.3, 3)
    bgr = np.float32(c[:, :2] * gain[:, None, None] / 255).clip(0, 1)
    lab = cv2.cvtColor(np.nan_to_num(bgr).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 2, 3) * [2.55 * 0.35, 1, 1]
    return np.where(np.isnan(bgr), np.nan, lab).reshape(-1, 6)


def track(dets, fps):
    """Join detections into tracks. dets[i] = (xy (N,2) metres, cov (N,2,2), score (N,), kit (N,6)) for frame i.
    Returns one array of track numbers per frame (-1: not tracked).

    Works on the pitch, not in the picture, so a panning camera changes nothing and a person's speed is a real speed.
    Each track predicts its next position; predictions and detections are paired at the lowest total cost,
    confident detections first. Then broken pieces are joined across gaps."""
    dt = 1 / fps
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
    Q = G @ G.T * ACCEL ** 2 * 3
    live, done, ids = [], [], [np.full(len(d[0]), -1) for d in dets]
    for i, (xy, cov, score, kits) in enumerate(dets):
        for t in live:
            t['x'] = F @ t['x']
            t['P'] = F @ t['P'] @ F.T + Q
        free = np.ones(len(xy), bool)
        for lo, hi in ((SURE, 2), (FAINT, SURE)):
            D = np.flatnonzero(free & (score >= lo) & (score < hi))
            T = [t for t in live if t['last'] < i]
            if not len(D) or not T:
                continue
            S = np.array([t['P'][:2, :2] for t in T])[:, None] + cov[D][None]
            e = xy[D][None] - np.array([t['x'][:2] for t in T])[:, None]
            m = np.einsum('tdi,tdij,tdj->td', e, np.linalg.inv(S), e)
            k = np.nan_to_num(np.sqrt(np.nanmean((np.array([t['kit'] for t in T])[:, None] - kits[D][None]) ** 2, 2) * 3), nan=KIT_NOISE)
            cost = m + np.minimum(k / KIT_NOISE, 4) ** 2 + np.log(np.linalg.det(S))
            cost[(m > 12) | (np.hypot(*np.moveaxis(e, 2, 0)) > 4)] = 1e3
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] > 900:
                    continue
                t, j = T[a], D[b]
                K = t['P'][:, :2] @ np.linalg.inv(S[a, b])
                t['x'] = t['x'] + K @ e[a, b]
                t['P'] = t['P'] - K @ t['P'][:2]
                good = np.isfinite(kits[j])
                t['kit'] = np.where(good, np.where(np.isfinite(t['kit']), 0.9 * t['kit'] + 0.1 * np.nan_to_num(kits[j]), kits[j]), t['kit'])
                t['last'] = i
                t['at'].append((i, j))
                free[j] = False
        for j in np.flatnonzero(free & (score >= SURE)):
            live.append(dict(x=np.r_[xy[j], 0, 0], P=np.diag([*np.diag(cov[j]), 9, 9]), kit=kits[j].copy(), last=i, at=[(i, j)]))
        done += [t for t in live if i - t['last'] >= 0.6 * fps]
        live = [t for t in live if i - t['last'] < 0.6 * fps]
    parts = [t for t in done + live if len(t['at']) >= 3]
    for n, t in enumerate(join(parts, dets, fps)):
        for i, j in t:
            ids[i][j] = n + 1
    return ids


def join(parts, dets, fps):
    """Join pieces of track whose ends fit in place, speed and kit color. Returns lists of (frame, detection)."""
    out = [dict(at=p['at']) for p in parts]
    while len(out) > 1:
        for t in out:
            f = np.array([i for i, _ in t['at']])
            xy = np.array([dets[i][0][j] for i, j in t['at']])
            t['kit'] = np.nanmedian([dets[i][3][j] for i, j in t['at']], 0)
            t['ends'] = []
            for near in (f[0], f[-1]):                                  # position and speed at both ends
                k = np.abs(f - near) <= 0.5 * fps
                v = np.polyfit(f[k] / fps, xy[k], 1)[0] if k.sum() >= 5 else np.zeros(2)
                t['ends'].append((near / fps, np.median(xy[np.abs(f - near) <= 0.1 * fps], 0), np.clip(v, -9, 9)))
        cost = np.full((len(out), len(out)), 1e3)
        for a, A in enumerate(out):
            t0, p0, v0 = A['ends'][1]
            for b, B in enumerate(out):
                t1, p1, v1 = B['ends'][0]
                gap = t1 - t0
                if a == b or not 0 < gap < REACH:
                    continue
                miss = np.linalg.norm(p1 - p0 - (v0 + v1) / 2 * min(gap, 1)) / (0.8 + 1.5 * gap)
                color = np.nan_to_num(np.sqrt(np.nanmean((A['kit'] - B['kit']) ** 2) * 6) / KIT_GAP, nan=0.5)
                if miss < 2.5 and color < 1:
                    cost[a, b] = miss + 2 * color + gap / REACH
        pairs = [(a, b) for a, b in zip(*linear_sum_assignment(cost)) if cost[a, b] < 900]
        if not pairs:
            break
        a, b = min(pairs, key=lambda p: cost[p])
        out[a]['at'] = out[a]['at'] + out[b]['at']
        del out[b]
    return [t['at'] for t in out]


def assign_teams(tracks):
    """tracks: {id: dict(kit (6,), n frames, x, y median position)}. Returns {id: team}.
    The two kits that explain most of the people are the teams. Whoever wears neither is a referee, or a keeper
    if they stay by a goal; a keeper belongs to the team that stands nearer that goal."""
    out = {i: UNKNOWN for i in tracks}
    use = [i for i, t in tracks.items() if np.isfinite(t['kit']).all()]
    if len(use) < 4:
        return out
    K = np.array([tracks[i]['kit'] for i in use])
    seen = np.array([tracks[i]['n'] for i in use], float)
    w = np.minimum(seen, 100)
    d = np.linalg.norm(K[:, None] - K[None], axis=2)
    pair = min(combinations(range(len(use)), 2), key=lambda p: (w * np.minimum(np.minimum(d[p[0]], d[p[1]]), KIT_GAP)).sum())
    C = K[list(pair)]
    for _ in range(10):
        e = np.linalg.norm(K[:, None] - C[None], axis=2)
        who = np.where(e.min(1) > KIT_GAP, REFEREE, e.argmin(1))
        C = np.array([np.average(K[who == k], axis=0, weights=w[who == k]) if (who == k).any() else C[k] for k in (0, 1)])
    if C[0][2] + C[0][5] < C[1][2] + C[1][5]:                      # team B, drawn blue, is the one in the bluer kit
        who = np.array([1, 0, 2])[who]
    out.update(zip(use, (int(k) for k in who)))
    who, x = np.array([out[i] for i in use]), np.array([tracks[i]['x'] for i in use])
    mid = [np.average(x[who == k], weights=seen[who == k]) if (who == k).any() else pitch.L / 2 for k in (0, 1)]
    for goal in (0, pitch.L):
        at_goal = [i for i in use if out[i] == REFEREE and abs(tracks[i]['x'] - goal) < 20 and abs(tracks[i]['y'] - pitch.W / 2) < 18]
        if at_goal:
            # often seen, close to goal, in a kit unlike either team's; other pieces of track in that kit are keeper too
            kit = {i: tracks[i]['kit'] for i in at_goal}
            keeper = max(at_goal, key=lambda i: tracks[i]['n'] * np.linalg.norm(kit[i] - C, axis=1).min() / (5 + abs(tracks[i]['x'] - goal)))
            for i in at_goal:
                if np.linalg.norm(kit[i] - kit[keeper]) < KIT_GAP:
                    out[i] = int(abs(mid[1] - goal) < abs(mid[0] - goal))
    return out


def ball_path(cands, size, fps, shift):
    """Pick one ball per frame, or none. cands[i] = (K,3) of x, y, score. shift(i, uv) moves pixels of frame i to
    frame i+1 with the camera, so the ball's own speed is judged, not the pan. Shortest path over frames."""
    n, gate, miss = len(cands), size[0] / 1920 * 60 * 25 / fps, 1.2
    cost, back = [], []
    for i in range(n):
        c = cands[i]
        own = np.r_[-np.log(np.clip(c[:, 2], 0.02, 1)) * 0.5, miss]         # the last state means "not seen"
        if i == 0:
            cost.append(own); back.append(np.zeros(len(own), int))
        else:
            prev_c = cands[i - 1]
            T = np.full((len(prev_c) + 1, len(c) + 1), 0.3)
            if len(prev_c) and len(c):
                d = np.linalg.norm(shift(i - 1, prev_c[:, :2])[:, None] - c[None, :, :2], axis=2) / gate
                T[:-1, :-1] = np.where(d < 1, d, 1 + 3 * d)
            tot = cost[-1][:, None] + T
            back.append(tot.argmin(0)); cost.append(tot.min(0) + own)
    k, out = int(np.argmin(cost[-1])) if n else 0, np.full((n, 2), np.nan)
    for i in range(n - 1, -1, -1):
        if k < len(cands[i]):
            out[i] = cands[i][k, :2]
        k = back[i][k]
    # drop sightings too brief to trust
    seen = np.isfinite(out[:, 0])
    edges = np.flatnonzero(np.diff(np.r_[0, seen.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 3:
            out[a:b] = np.nan
    return out
