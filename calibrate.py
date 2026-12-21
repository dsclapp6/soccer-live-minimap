"""Camera for every frame of a shot, with an honest uncertainty.

Evidence, combined in one least-squares problem over the whole shot:
  paint     model lines are projected and the white paint is searched along each line's normal
  landmarks rough pitch positions from a small neural net (train_pitchnet.py): weak, they say where we are looking
  motion    background points tracked from frame to frame: carries the camera through frames with no lines
Every frame gets a 4x4 covariance, so a carried frame knows how uncertain it has become.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

import pitch

TOUCH = (0, 1)                                  # line numbers of the far and near touchline
PAINT_PX, FLOW_PX = 1.0, 0.7
CORR = 150.0                                    # px of line counted as ONE independent measurement
DRIFT = np.array([1.5e-4, 1.5e-4, 1e-4, 4e-4])  # per-frame error of the motion link that averaging can't remove
LOST = np.array([0.05, 0.02, 0.01, 0.1])        # same, when tracking between two frames failed
ROLL = np.radians(1.5)                          # broadcast cameras are levelled
NO_PITCH, NO_FIT, UNCLEAR = 'Not enough of the pitch in view', 'The lines here do not fit a soccer pitch', 'More than one camera position fits this view'
KEPT = 0.6                                      # share of a frame's match with the paint that has to survive the motion step
LEAST, MARGIN, APART = 0.1, 0.5, 3.0           # see choose(); set with evaluate.py --pieces on the development clips


def grass_mask(img):
    """Green pixels (255). How strong the green must be follows the turf: artificial pitches can be nearly grey."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    low = hsv[len(hsv) // 3::8, ::8]
    sat = low[..., 1][(low[..., 0] > 28) & (low[..., 0] < 95) & (low[..., 1] > 12)]
    return cv2.inRange(hsv, (28, int(np.clip(0.4 * np.median(sat), 12, 35)) if len(sat) else 35, 30), (95, 255, 255))


def pitch_area(grass):
    """The largest green patch, filled out to a convex shape, as any flat rectangle seen in perspective is.
    It leaves out the crowd, where green and white specks side by side pass for painted lines."""
    h, w = grass.shape
    small = np.uint8(cv2.blur(cv2.resize(grass, (240, round(h * 240 / w)), interpolation=cv2.INTER_AREA), (7, 7)) > 150)
    n, label, stats, _ = cv2.connectedComponentsWithStats(small)
    if n < 2:
        return np.zeros_like(grass)
    blob = np.uint8(label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    hull = cv2.convexHull(np.vstack(cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]))
    cv2.fillConvexPoly(blob, hull, 1)
    return cv2.resize(cv2.dilate(blob, np.ones((5, 5))), (w, h), interpolation=cv2.INTER_NEAREST)


def paint_image(img, boxes):
    """How much each pixel looks like a thin white line on grass (uint8), players blanked out."""
    grass = grass_mask(img)
    # paint is neutral, grass has little blue or red
    v = cv2.min(img[:, :, 0], img[:, :, 2])
    k = max(9, img.shape[1] // 90) | 1
    top = cv2.morphologyEx(cv2.GaussianBlur(v, (3, 3), 0), cv2.MORPH_TOPHAT, np.ones((k, k)))
    # paint has grass on both sides; the foot of an advertising board has it on one
    n = k // 2 + 2
    up, left = np.zeros((2 * n + 1, 1), np.uint8), np.zeros((1, 2 * n + 1), np.uint8)
    up[:n] = 1; left[0, :n] = 1
    side = lambda m: cv2.dilate(grass, m)
    both = (side(up) & side(up[::-1])) | (side(left) & side(left[:, ::-1]))
    top[(both == 0) | (top < 8) | (pitch_area(grass) == 0)] = 0
    for x0, y0, x1, y1 in np.asarray(boxes).reshape(-1, 4).astype(int):
        top[max(0, y0 - 3):max(0, y1 + 4), max(0, x0 - 3):max(0, x1 + 4)] = 0
    return top


NET_IN, GRID = (320, 180), (20, 12)


def net_input(img, top):
    """The picture the pitch net was trained on: white paint and grass, both small, with the turf's own texture
    taken out (real turf is streakier than the drawn one, and that alone tripled the net's error)."""
    half = cv2.resize(np.minimum(top / 60, 1).astype(np.float32), (2 * NET_IN[0], 2 * NET_IN[1]), interpolation=cv2.INTER_AREA)
    paint = half.reshape(NET_IN[1], 2, NET_IN[0], 2).max((1, 3))
    grass = np.float32(cv2.medianBlur(grass_mask(cv2.resize(img, NET_IN, interpolation=cv2.INTER_AREA)), 5) > 0)
    texture = 2 * cv2.blur(np.minimum(paint, 0.35), (21, 21)) * grass
    return np.stack([((paint - texture) / (1 - np.minimum(texture, 0.5))).clip(0, 1), grass])


def landmarks(out, size):
    """Net output (patches, 4) -> pitch points, their pixels and their error in pixels; or None if it makes no sense."""
    u, v = np.meshgrid((np.arange(GRID[0]) + 0.5) / GRID[0] * size[0], (np.arange(GRID[1]) + 0.5) / GRID[1] * size[1])
    uv = np.c_[u.ravel(), v.ravel()]
    X, err, on = out[:, :2].astype(float), np.exp(np.clip(out[:, 2], -3, 5)).astype(float), out[:, 3] > 0
    if on.sum() < 12:
        return None
    X, uv, err = X[on], uv[on], err[on]
    # patches of one flat pitch must agree with one homography
    H, ok = cv2.findHomography(X, uv, cv2.RANSAC, size[0] / 40)
    if H is None or ok.sum() < max(12, 0.4 * len(X)):
        return None
    ok = ok.ravel() > 0
    X, uv, err = X[ok], uv[ok], err[ok]
    p = lambda q: cv2.perspectiveTransform(q[:, None].astype(float), H)[:, 0]
    J = np.stack([p(X + [0.5, 0]) - p(X - [0.5, 0]), p(X + [0, 0.5]) - p(X - [0, 0.5])], -1)     # px per metre here
    px = err * np.sqrt(np.abs(np.linalg.det(J)))
    return X, uv, np.maximum(px, size[0] / 250) * np.sqrt(max(1, len(X) / 6))     # neighbours err together


def flow(a, b, boxes):
    """Background points matched between two grey frames: (N,2), (N,2). Empty if tracking failed."""
    none = np.zeros((0, 2)), np.zeros((0, 2))
    sc = 960 / a.shape[1]
    sa, sb = (cv2.resize(i, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) for i in (a, b))
    mask = np.full(sa.shape, 255, np.uint8)
    for x0, y0, x1, y1 in (np.asarray(boxes).reshape(-1, 4) * sc).astype(int):
        mask[max(0, y0 - 4):max(0, y1 + 5), max(0, x0 - 4):max(0, x1 + 5)] = 0
    p = cv2.goodFeaturesToTrack(sa, 400, 0.005, 12, mask=mask)
    if p is None or len(p) < 20:
        return none
    q, ok, _ = cv2.calcOpticalFlowPyrLK(sa, sb, p, None, winSize=(21, 21), maxLevel=4)
    r, ok2, _ = cv2.calcOpticalFlowPyrLK(sb, sa, q, None, winSize=(21, 21), maxLevel=4)
    keep = (ok & ok2).ravel().astype(bool) & (np.abs(r - p).max((1, 2)) < 0.7)
    p, q = p[keep, 0], q[keep, 0]
    if len(p) < 20:
        return none
    # a fixed camera moves the whole background by one homography; logos and people disagree with it
    _, inl = cv2.findHomography(p, q, cv2.RANSAC, 1.5)
    inl = inl.ravel().astype(bool) if inl is not None else np.zeros(len(p), bool)
    if inl.sum() < 20 or inl.mean() < 0.35:
        return none
    off = np.float64(1 / sc)
    return (p[inl] + 0.5) * off - 0.5, (q[inl] + 0.5) * off - 0.5


def step_motion(s, g, pq, size):
    """Change of camera state that explains the tracked points, and its information matrix."""
    p, q = pq
    if not len(p):
        return np.zeros(4), np.diag(1 / LOST ** 2)
    d = pitch.px_to_rays(s, g, p, size)
    fun = lambda x: pitch.rays_to_px(x, g, d, size)[0]
    x = s.copy()
    for _ in range(4):
        r = q - fun(x)
        J = pitch.jac(fun, x)
        w = 1 / (1 + (r ** 2).sum(1) / FLOW_PX ** 2)
        A = np.einsum('n,nki,nkj->ij', w, J, J) + np.diag([1e-3, 1e-3, 1e-3, 1e-3])
        x = x + np.linalg.solve(A, np.einsum('n,nki,nk->i', w, J, r))
    return x - s, np.linalg.inv(np.linalg.inv(A / FLOW_PX ** 2) + np.diag(DRIFT ** 2))


def find_paint(s, g, top, size, reach, drop=()):
    """Match model lines to paint. Returns model points, image normals, signed offsets (px; nan = no paint
    seen there), weights, and line numbers."""
    uv, z = pitch.project(s, g, pitch.LX, size)
    uv2, _ = pitch.project(s, g, pitch.LX + 0.05 * pitch.LT, size)
    ok = ~np.isin(pitch.LID, drop) & (z > 1) & (uv > 8).all(1) & (uv < np.array(size) - 9).all(1)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0, int))
    # thin out so samples sit ~10 px apart in the image
    dist = np.linalg.norm(uv2[idx] - uv[idx], axis=1) * 5     # px per 0.25 m step
    idx = idx[np.floor(np.cumsum(dist) / 10) != np.floor((np.cumsum(dist) - dist) / 10)]
    t = uv2[idx] - uv[idx]
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    n = np.c_[-t[:, 1], t[:, 0]]
    o = np.arange(-reach, reach + 1.0)
    P = uv[idx][:, None] + o[None, :, None] * n[:, None]
    prof = cv2.remap(top, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR).astype(float)
    k = (prof * np.exp(-0.5 * (o / (0.6 * reach)) ** 2)).argmax(1)
    rows = np.arange(len(idx))
    win = np.abs(o[None] - o[k][:, None]) <= 3                  # centroid of the stripe around the peak
    m = prof * win * (prof > 0.4 * prof[rows, k][:, None])
    off = np.where(prof[rows, k] > 10, (m * o).sum(1) / np.maximum(m.sum(1), 1e-9), np.nan)
    return pitch.LX[idx], n, off, np.full(len(idx), 10 / CORR), pitch.LID[idx]


def paint_terms(s, g, top, size, reach):
    """Normal equations of the paint evidence, the share of visible model line that has paint on it, the typical
    miss in px, and how many line samples were matched and how many should have been visible."""
    X, n, off, w, lid = find_paint(s, g, top, size, reach)
    seen = np.isfinite(off)
    support = np.mean(np.abs(np.where(seen, off, 99)) < 3) if len(X) else 0.0
    if seen.sum() < 8 or support < 0.3 and reach <= 8:          # what is there isn't our lines
        return np.zeros((4, 4)), np.zeros(4), support, 0.0, 0, len(X)
    X, n, r, w = X[seen], n[seen], off[seen], w[seen]
    J = np.einsum('nk,nki->ni', n, pitch.jac(lambda q: pitch.project(q, g, X, size)[0], s))
    c = max(1.5, reach / 4)
    w = w / PAINT_PX ** 2 / (1 + (r / c) ** 2) ** 2             # Geman-McClure: far outliers lose all pull
    return (J.T * w) @ J, (J.T * w) @ r, support, float(1.48 * np.median(np.abs(r))), seen.sum(), len(seen)


def kp_terms(s, g, kp, size):
    if kp is None or not len(kp[0]):
        return np.zeros((4, 4)), np.zeros(4)
    X, uv, px = kp
    r = uv - pitch.project(s, g, X, size)[0]
    J = pitch.jac(lambda q: pitch.project(q, g, X, size)[0], s)
    w = 1 / px ** 2 / (1 + (r ** 2).sum(1) / (3 * px) ** 2) ** 2
    return np.einsum('n,nki,nkj->ij', w, J, J), np.einsum('n,nki,nk->i', w, J, r)


def pack(png):
    """PNG -> (positions, values) of the few non-zero pixels: much quicker to expand again than a PNG."""
    flat = cv2.imdecode(png, 0).ravel()
    at = np.flatnonzero(flat).astype(np.int32)
    return at, flat[at]


def unpack(packed, size):
    img = np.zeros(size[0] * size[1], np.uint8)
    img[packed[0]] = packed[1]
    return img.reshape(size[1], size[0])


def without_turf(packed, size):
    """The same picture without the turf's own texture. The fibers of artificial turf look like paint everywhere."""
    top, w = unpack(packed, size), size[0] // 15 | 1
    flat = np.maximum(top - 3 * cv2.blur(np.minimum(top, 30).astype(np.float32), (w, w)), 0).astype(np.uint8).ravel()
    at = np.flatnonzero(flat).astype(np.int32)
    return at, flat[at]


def solve_chain(A, b, D, W):
    """Minimise sum_i (x'A_i x/2 - b_i'x) + sum_i |x_{i+1} - x_i - D_i|^2_{W_i}/2 over a chain of frames.
    Two sweeps (forward, backward) give the solution and each frame's covariance."""
    n = len(A)
    Af, bf, Ab, bb = (np.zeros_like(v) for v in (A, b, A, b))

    def send(S, t, d, w, sign):     # pass what is known about frame i through the link to its neighbour
        M = w - w @ np.linalg.solve(S + w, w)
        M = (M + M.T) / 2
        return M, w @ np.linalg.solve(S + w, t - sign * w @ d) + sign * w @ d

    for i in range(n - 1):
        Af[i + 1], bf[i + 1] = send(A[i] + Af[i], b[i] + bf[i], D[i], W[i], 1)
    for i in range(n - 2, -1, -1):
        Ab[i], bb[i] = send(A[i + 1] + Ab[i + 1], b[i + 1] + bb[i + 1], D[i], W[i], -1)
    cov = np.linalg.inv(A + Af + Ab)
    return np.einsum('nij,nj->ni', cov, b + bf + bb), cov


def first_guess(C, X, uv, size):
    """Camera at C aimed so the landmarks land roughly right."""
    d = np.r_[X.mean(0), 0] - C
    s = np.array([np.arctan2(d[0], -d[1]), np.arctan2(d[2], np.hypot(d[0], d[1])), 0, np.log(size[0])])
    p = pitch.project(s, np.r_[C, 0], X, size)[0]
    s[3] += np.log(np.clip(uv.std(0).sum() / p.std(0).sum(), 0.05, 50))
    off = (uv.mean(0) - np.array(size) / 2) / np.exp(s[3])
    s[0] -= off[0]; s[1] -= off[1]
    return s


def g_prior(g):
    """Broadcast cameras stand 3-60 m up, within ~150 m, and have little distortion. Weak, but a flat telephoto
    view cannot separate distance from zoom by itself."""
    return np.array([np.log(max(-g[2], 0.1) / 15) / 0.7, np.log(np.hypot(g[0] - pitch.L / 2, g[1] - pitch.W / 2) / 80) / 0.5, g[3] / 0.05])


def blocks(per_frame, prior, roll, cols):
    """Residual vector; with cols=True also says which frame each residual belongs to (-1: the globals' prior)."""
    r = np.concatenate(per_frame + [prior, roll])
    if not cols:
        return r
    return r, np.concatenate([np.full(len(p), j) for j, p in enumerate(per_frame)] + [np.full(len(prior), -1), np.arange(len(roll))])


def joint_jac(res, ng):
    """Jacobian of a joint fit: ng shared numbers, then 4 per frame. A frame's state only touches its own
    residuals, so all frames are nudged at once: ng + 4 evaluations instead of one per unknown."""
    def jac(x, *args):
        r0, own = res(x, *args, cols=True)
        J = np.zeros((len(r0), len(x)))
        for c in range(ng):
            e = np.zeros(len(x)); e[c] = 1e-4 if c < 3 else 1e-6
            J[:, c] = (res(x + e, *args) - res(x - e, *args)) / (2 * e[c])
        rows = np.flatnonzero(own >= 0)
        for c in range(4):
            e = np.zeros(len(x)); e[ng + c::4] = 1e-6
            J[rows, ng + c + 4 * own[rows]] = ((res(x + e, *args) - res(x - e, *args)) / 2e-6)[rows]
        return J
    return jac


def possible(g):
    """Can a camera stand there? Not on the pitch, not at grass level, not in the clouds; behind the near touchline or
    behind a goal (the pitch looks the same from the far side, so that case never comes up)."""
    x, y, up = g[0], g[1], -g[2]
    return 2.5 < up < 80 and (y > pitch.W + 1 or y > -20 and not -1 < x < pitch.L + 1)


def aim(g, kps, ids, size):
    """States that fit the landmarks of frames ids best if the camera stands at g, and how badly they still miss."""
    S, cost = {}, 0
    for i in ids:
        X, uv, px = kps[i]
        miss = lambda s: np.r_[((pitch.project(s, g, X, size)[0] - uv) / px[:, None]).ravel(), s[2] / ROLL]
        fit = least_squares(miss, first_guess(g[:3], X, uv, size), loss='cauchy', max_nfev=15, x_scale=[0.05] * 4)
        S[i], cost = fit.x, cost + fit.cost
    return S, cost


def starts(kps, tops, size, n=12):
    """The n likeliest camera positions, none close to another: [(g, {frame: state})]. From each place on a coarse grid
    the landmarks aim the camera and a quick search snaps it to the paint; match() then ranks the place. The landmarks
    alone are too rough for that: they are often wrong by tens of meters where the view is unusual."""
    most = max(len(X) for X, *_ in kps.values())
    ids = [i for i in sorted(kps) if len(kps[i][0]) > 0.75 * most]              # few that agree are often all wrong
    ids = [ids[j] for j in np.unique(np.linspace(0, len(ids) - 1, 8).round().astype(int))]
    L, W, few = pitch.L, pitch.W, ids[::max(1, len(ids) // 2)][:2]
    grid = [np.array([x * L, W + d, -h, 0]) for d in (10, 23, 45, 85) for x in (0, 0.25, 0.5, 0.75, 1) for h in (7, 14, 28)]
    grid += [np.array([x, y * W, -14, 0]) for x in (-30, L + 30) for y in (0.3, 0.7)]
    rank = lambda g: match(g, {i: snap(s, g, unpack(tops[i], size), size, 1)[0] for i, s in aim(g, kps, few, size)[0].items()}, tops, kps, size)
    place = lambda g: np.r_[g[:2] / 12 * 40 / max(30, np.hypot(g[0] - L / 2, g[1] - W / 2)), 3 * np.log(-g[2])]
    out = []
    for g in sorted(grid, key=rank, reverse=True):
        if len(out) < n and all(np.linalg.norm(place(g) - place(o)) > 1 for o in out):
            out.append(g)
    return [(g, aim(g, kps, ids, size)[0]) for g in out], ids


def snap(s, g, top, size, wide, tries=400):
    """Try many aims near s and keep the one whose lines lie best on paint. Returns the state and the share of its
    visible line that has paint on it."""
    q = size[0] / 480
    small = cv2.resize(top, (480, round(size[1] / q)), interpolation=cv2.INTER_AREA)
    near = np.exp(-(cv2.distanceTransform(np.uint8(small < 12), cv2.DIST_L2, 5) / 3) ** 2)
    rng, X = np.random.default_rng(0), pitch.LX[::4]

    def score(S):
        uv, z = pitch.project(S, g, X, size)
        uv = uv / q
        ok = (z > 1) & (uv > 2).all(-1) & (uv < np.array(small.shape[::-1]) - 3).all(-1)
        at = np.where(ok[..., None], uv, 0).astype(int)
        return (near[at[..., 1], at[..., 0]] * ok).sum(1) / np.maximum(ok.sum(1), 40)       # a few lucky points are not enough

    for spread in (wide, wide / 2, wide / 4, wide / 10):
        S = s + rng.normal(0, spread, (tries, 4)) * [100 / np.exp(s[3]), 50 / np.exp(s[3]), 0.01, 0.08]
        S[0] = s
        v = score(S)
        s = S[v.argmax()]
    return s, v.max()


def fit_jointly(S, g, tops, kps, size, reach, drop=()):
    """One round on a few frames {i: state}: match paint, then fit position, distortion and those states together."""
    ids = sorted(S)
    obs = []
    for i in ids:
        X, n, off, w, _ = find_paint(S[i], g, unpack(tops[i], size), size, reach, drop)
        ok = np.isfinite(off)
        uv = pitch.project(S[i], g, X[ok], size)[0] + off[ok, None] * n[ok]
        obs.append((X[ok], n[ok], uv, np.sqrt(w[ok]) / PAINT_PX))

    def res(x, cols=False):
        r = [((pitch.project(x[4 + 4 * j:8 + 4 * j], x[:4], X, size)[0] - uv) * n).sum(1) * w
             for j, (X, n, uv, w) in enumerate(obs)]
        for j, i in enumerate(ids):
            if i in kps:
                e = (pitch.project(x[4 + 4 * j:8 + 4 * j], x[:4], kps[i][0], size)[0] - kps[i][1]) / kps[i][2][:, None]
                r[j] = np.r_[r[j], e.ravel()]
        return blocks(r, g_prior(x), x[6::4] / ROLL, cols)

    x0 = np.concatenate([g] + [S[i] for i in ids])
    sol = least_squares(res, x0, jac=joint_jac(res, 4), loss='cauchy', f_scale=max(1, reach / 8), max_nfev=40,
                        x_scale=np.r_[[10] * 3, 0.02, np.tile([0.01, 0.01, 0.005, 0.02], len(ids))])
    return {i: sol.x[4 + 4 * j:8 + 4 * j] for j, i in enumerate(ids)}, sol.x[:4]


def settle(g, known, tops, kps, size):
    """Position and distortion from a few frames: snap each frame to the paint, fit the shared camera, and repeat,
    because a better camera lets more frames snap. Touchlines join late: dashed coaching lines and advertising strips
    run right beside them and would capture a wide search. Returns g, the states of the frames that fit, and how well."""
    scale, best = size[0] / 1280, None
    for rnd, reaches in enumerate([(28, 24, 20, 16, 12, 9), (24, 16, 12, 9), (16, 12, 9), ()]):
        snapped = {i: snap(s, g, unpack(tops[i], size), size, 1 if rnd == 0 else 0.4) for i, s in known.items()}
        top = max(v for _, v in snapped.values())
        known = {i: s for i, (s, _) in snapped.items()}
        use = {i: s for i, (s, v) in snapped.items() if v > 0.85 * top}         # a wrong aim never matches this well
        score = np.mean([v for _, v in snapped.values()])
        if best is None or score > best[0]:
            best = score, g, use, top
        for reach in reaches:
            use, g = fit_jointly(use, g, tops, kps, size, int(reach * scale), TOUCH if rnd == 0 else ())
        known.update(use)
    _, g, known, top = best
    for reach in (9, 7, 6, 5, 5):
        known, g = fit_jointly(known, g, tops, kps, size, int(reach * scale))
    return g, known, top


def match(g, known, tops, kps, size):
    """How well a camera explains what is seen, 0 to 1: the share of its lines that lie on paint, times the share of the
    paint that lies on its lines, less if the landmarks lie elsewhere. A wrong camera can do well at one, not at all."""
    q, on, lines, told, paint, miss = size[0] / 480, 0, 0, 0, 0, []
    for i, s in known.items():
        small = np.minimum(cv2.resize(unpack(tops[i], size), (480, round(size[1] / q)), interpolation=cv2.INTER_AREA).astype(float), 40)
        uv, z = pitch.project(s, g, pitch.LX, size)
        uv, drawn = np.round(uv / q), np.zeros(small.shape, np.uint8)
        ok = (z > 1) & (uv > 1).all(1) & (uv < np.array(small.shape[::-1]) - 2).all(1)
        for j in np.flatnonzero(ok[:-1] & ok[1:] & (np.diff(pitch.LID) == 0)):
            cv2.line(drawn, uv[j].astype(int).tolist(), uv[j + 1].astype(int).tolist(), 1)
        near = lambda m: cv2.dilate(np.uint8(m), np.ones((3, 3), np.uint8)) > 0
        on += (near(small > 10) & (drawn > 0)).sum(); lines += drawn.sum()
        told += small[near(drawn) & (small > 6)].sum(); paint += small[small > 6].sum()
        X, uv, _ = kps[i]
        miss.append(np.median(np.linalg.norm(pitch.project(s, g, X, size)[0] - uv, axis=1)) / size[0])
    return on / max(lines, 1) * told / max(paint, 1) / (1 + (np.median(miss) / 0.03) ** 2)


def maps_apart(a, b, size):
    """Typical distance in meters between where two cameras (g, states) put the same pixels on the pitch."""
    uv, d = np.array([(x * size[0], y * size[1]) for x in (0.15, 0.4, 0.6, 0.85) for y in (0.45, 0.55, 0.7, 0.85)]), []
    for i in a[1].keys() & b[1].keys():
        p, q = (pitch.to_pitch(S[i], g, uv, size) for g, S, *_ in (a, b))
        on = np.isfinite(p[:, 0]) & (np.abs(p - [pitch.L / 2, pitch.W / 2]) < [pitch.L / 2 + 12, pitch.W / 2 + 12]).all(1)
        d += np.nan_to_num(np.linalg.norm(p - q, axis=1), nan=99)[on].tolist()
    return np.median(d) if d else 99


def choose(tops, kps, size):
    """Fit the camera from many starting points and keep the best. Returns (g, states, top), or a reason why not: when
    even the best matches worse than LEAST, or when another whose map lies more than APART meters away matches MARGIN
    times as well. A short or shaky clip often fits several wrong cameras about equally."""
    found, (tries, ids) = [], starts(kps, tops, size)
    for g, known in tries:
        try:
            g, known, top = settle(g, {i: known[i] for i in ids[::2]}, tops, kps, size)
            rest = aim(g, kps, [i for i in ids[::2] if i not in known], size)[0]        # judge every camera on the same frames
            known |= {i: snap(s, g, unpack(tops[i], size), size, 1)[0] for i, s in rest.items()}
        except (np.linalg.LinAlgError, ValueError, cv2.error):      # ran off to where no line is in view
            continue
        if possible(g):
            found.append((g, known, top, match(g, known, tops, kps, size)))
    if not found:
        return NO_FIT
    best = max(found, key=lambda c: c[3])
    if best[3] < LEAST:
        return NO_FIT
    if any(c[3] > MARGIN * best[3] and maps_apart(best, c, size) > APART for c in found):
        return UNCLEAR
    return settle(best[0], aim(best[0], kps, ids, size)[0], tops, kps, size)        # once more, on all the frames


def rebase(s, g, g2, size):
    """The state that, with globals g2, shows the pitch where s showed it with globals g."""
    u, v = np.meshgrid(np.linspace(0.05, 0.95, 6) * size[0], np.linspace(0.3, 0.95, 5) * size[1])
    uv = np.c_[u.ravel(), v.ravel()]
    X = pitch.to_pitch(s, g, uv, size)
    ok = np.isfinite(X).all(1) & (np.abs(X - [pitch.L / 2, pitch.W / 2]) < [80, 60]).all(1)
    if ok.sum() < 4:
        return s
    fun = lambda x: pitch.project(x, g2, X[ok], size)[0]
    for _ in range(6):
        J = pitch.jac(fun, s).reshape(-1, 4)
        s = s + np.linalg.lstsq(J, (uv[ok] - fun(s)).ravel(), rcond=None)[0]
    return s


def mismatched(support, seen):
    """Frames where plenty of line should be in view but far less of it lies on paint than in the shot's good frames."""
    return (seen >= 30) & (support < 0.6 * np.percentile(support, 80))


def cut_off(poor, strain):
    """Of the frames that match poorly, those that no unbroken run of links ties to a good one. The others are only
    blurred: the motion from their neighbours still holds them in place."""
    tied = ~poor
    for i in range(len(poor) - 1):
        tied[i + 1] |= tied[i] and strain[i] < 6
    for i in range(len(poor) - 2, -1, -1):
        tied[i] |= tied[i + 1] and strain[i] < 6
    return ~tied


def walk(S, g, lost, tops, flows, size, enough):
    """Refit lost frames in place, stepping outwards from the good ones: follow the background motion, then look for
    the paint again, so that one blurred frame can't derail the rest. Aims that match less than enough don't count."""
    n, best = len(S), np.where(lost, 0.0, np.inf)
    for i, j, link in [(i, i + 1, flows[i]) for i in range(n - 1)] + [(i, i - 1, flows[i - 1][::-1]) for i in range(n - 1, 0, -1)]:
        if best[i] > 0 and best[j] < np.inf:
            guess = S[i] + step_motion(S[i], g, link, size)[0]
            s, v = snap(guess, g, unpack(tops[j], size), size, 0.4, 150)
            v = v if v > enough else 0.01
            if v > best[j]:
                S[j], best[j] = s if v > 0.01 else guess, v


def carry(S, g, flows, size):
    """Fill in the unknown (nan) states from their neighbours with the background motion, in place."""
    n = len(S)
    for i in range(n - 1):
        if np.isfinite(S[i, 0]) and np.isnan(S[i + 1, 0]):
            S[i + 1] = S[i] + step_motion(S[i], g, flows[i], size)[0]
    for i in range(n - 1, 0, -1):
        if np.isfinite(S[i, 0]) and np.isnan(S[i - 1, 0]):
            S[i - 1] = S[i] + step_motion(S[i], g, flows[i - 1][::-1], size)[0]


def chain(S, g, tops, flows, kps, size, reaches, refit=()):
    """Fit all frames together: paint and landmarks hold each frame, background motion links it to the next.
    After the rounds in refit, the shared camera is fitted again on the frames with most paint."""
    n, scale = len(S), size[0] / 1280
    for it, reach in enumerate(reaches):
        A, b = np.zeros((n, 4, 4)), np.zeros((n, 4))
        support, resid, hits, seen = np.zeros((4, n))
        for i in range(n):
            A[i], b[i], support[i], resid[i], hits[i], seen[i] = paint_terms(S[i], g, unpack(tops[i], size), size, int(reach * scale))
            A[i] /= max(1, (resid[i] / PAINT_PX) ** 2)      # a visible misfit must cost confidence
            b[i] /= max(1, (resid[i] / PAINT_PX) ** 2)
            Ak, bk = kp_terms(S[i], g, kps.get(i), size)
            A[i] += Ak; b[i] += bk
            A[i][2, 2] += 1 / ROLL ** 2; b[i][2] -= S[i, 2] / ROLL ** 2
            A[i] += np.eye(4) * 1e-2
        if it in (0, len(reaches) - 1) or reach != reaches[it - 1]:     # else nothing has moved enough to matter
            links = [step_motion(S[i], g, flows[i], size) for i in range(n - 1)]
        D = np.array([S[i] + links[i][0] - S[i + 1] for i in range(n - 1)]).reshape(-1, 4)
        W = np.array([l[1] for l in links]).reshape(-1, 4, 4)
        dS, cov = solve_chain(A, b, D, W)
        S = S + np.clip(dS, -0.2, 0.2)
        if it in refit and hits.max() > 40:
            good = np.flatnonzero(hits > np.median(hits) * 0.8)
            pick = good[np.unique(np.linspace(0, len(good) - 1, 16).round().astype(int))]
            g2 = fit_jointly({i: S[i] for i in pick}, g, tops, kps, size, int(reach * scale))[1]
            S = np.array([rebase(s, g, g2, size) for s in S]); g = g2
    strain = np.einsum('ni,nij,nj->n', D, W, D)            # how badly each link to the next frame is broken
    return S, g, cov, support, resid, seen, strain


def calibrate_shot(tops, flows, kps, size):
    """tops: PNG-encoded paint images, flows: matches from frame i to i+1 (len n-1), kps: {frame: landmarks(...)}.
    Returns (dict(g, S, cov, support, misfit, fitted), ''), or (None, why) when no camera can be trusted."""
    if not kps:
        return None, NO_PITCH
    tops = [pack(t) for t in tops]
    c, why = fit_shot(tops, flows, kps, size)
    return fit_shot([without_turf(t, size) for t in tops], flows, kps, size) if why == NO_FIT else (c, why)


def fit_shot(tops, flows, kps, size):
    """One attempt of calibrate_shot(), on packed paint pictures."""
    n, scale = len(tops), size[0] / 1280
    kps = {i: (pitch.from_standard(X), uv, px) for i, (X, uv, px) in kps.items()}
    found = choose(tops, kps, size)
    if isinstance(found, str):
        return None, found
    g, known, top = found
    support_of = lambda i, s, g: paint_terms(s, g, unpack(tops[i], size), size, int(5 * scale))[2]
    before = {i: support_of(i, s, g) for i, s in known.items()}         # placed by the paint alone, before motion had a say
    S = np.full((n, 4), np.nan)
    for i, s in known.items():
        S[i] = s
    carry(S, g, flows, size)
    S, g, cov, support, resid, seen, _ = chain(S, g, tops, flows, kps, size, (12, 8, 6), refit=(1, 2))
    lost = mismatched(support, seen)
    if lost.any() and not lost.all():
        walk(S, g, lost, tops, flows, size, 0.75 * top)
        S, g, *_ = chain(S, g, tops, flows, kps, size, (12, 8, 6))
    S, g, cov, support, resid, seen, strain = chain(S, g, tops, flows, kps, size, (5, 5, 5))
    poor = mismatched(support, seen)
    lost = cut_off(poor, strain) | poor & (support < 0.25 * np.percentile(support, 80))
    # one false motion reading can drag all the frames on one side of it off the lines, so hide what lies nearest to those
    near = np.abs(np.arange(n)[:, None] - list(before)).argmin(1)
    lost |= np.array([support_of(i, S[i], g) < KEPT * v for i, v in before.items()])[near]
    if not possible(g):
        return None, NO_FIT
    cov[lost] += np.eye(4) * 0.01                       # claim nothing there: positions 10 m and more uncertain
    fitted = (support > 0.3) & (resid < 4 * scale) & ~lost
    if not fitted.any():
        return None, NO_FIT
    # typical miss between model and paint, px: a frame without paint gets the shot's median, never less than 1
    misfit = np.maximum(np.where(support > 0.3, resid, np.median(resid[support > 0.3]) if (support > 0.3).any() else 10), 1)
    return dict(g=g, S=S, cov=cov, support=support, misfit=misfit, fitted=fitted), ''
