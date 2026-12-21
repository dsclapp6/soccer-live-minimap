"""Pitch template and camera model.

World frame in metres: x along the pitch (left goal line 0, right goal line L), y across it
(far touchline 0, near touchline W, where the main camera stands), z DOWN (so a camera 20 m up has z = -20).

A broadcast camera stands still and pans, tilts, rolls and zooms. So a shot has one set of globals
g = [Cx, Cy, Cz, k] (position, lens distortion) and each frame has a state s = [pan, tilt, roll, log f].
"""
import numpy as np

STANDARD = 105.0, 68.0                                  # the size professional leagues ask for
L, W = STANDARD
known = False                                            # whether anybody said how large this pitch is
LW = 0.06          # half a 12 cm line: the laws measure to outer edges, we fit line centres
BOX, GOAL_BOX, SPOT, R = 16.5, 5.5, 11.0, 9.15
BOX_H, GOAL_H = 7.32 / 2 + BOX, 7.32 / 2 + GOAL_BOX     # half-widths of penalty and goal areas


def lines(step=0.25):
    """Points every `step` m along every painted line, the unit direction there, and a line number."""
    m, b, g, o = W / 2, BOX_H - LW, GOAL_H - LW, LW
    seg = [((o, o), (L - o, o)), ((o, W - o), (L - o, W - o)), ((L / 2, o), (L / 2, W - o))]
    half = [((o, o), (o, W - o)), ((o, m - b), (BOX - o, m - b)), ((o, m + b), (BOX - o, m + b)),
            ((BOX - o, m - b), (BOX - o, m + b)), ((o, m - g), (GOAL_BOX - o, m - g)),
            ((o, m + g), (GOAL_BOX - o, m + g)), ((GOAL_BOX - o, m - g), (GOAL_BOX - o, m + g))]
    seg += half + [tuple((L - x, y) for x, y in s) for s in half]
    X, T, ID = [], [], []
    for i, (p, q) in enumerate(seg):
        p, q = np.array(p), np.array(q)
        n = int(np.linalg.norm(q - p) / step) + 1
        X.append(np.linspace(p, q, n)); T.append(np.tile((q - p) / np.linalg.norm(q - p), (n, 1))); ID += [i] * n
    r = R - LW
    half_arc = np.arccos((BOX - SPOT) / r)     # the part of the 'D' outside the box
    for i, (cx, a0, a1) in enumerate([(L / 2, 0, 2 * np.pi), (SPOT, -half_arc, half_arc),
                                      (L - SPOT, np.pi - half_arc, np.pi + half_arc)]):
        a = np.linspace(a0, a1, int(r * (a1 - a0) / step))
        X.append(np.c_[cx + r * np.cos(a), m + r * np.sin(a)]); T.append(np.c_[-np.sin(a), np.cos(a)])
        ID += [len(seg) + i] * len(a)
    return np.vstack(X), np.vstack(T), np.array(ID)



LX, LT, LID = lines()


def resize(length, width):
    """Map a pitch of another size from here on. The laws fix everything painted inside it."""
    global L, W, LX, LT, LID, known
    L, W, known = float(length), float(width), True
    LX, LT, LID = lines()


def from_standard(X):
    """Where points of a standard pitch lie on this one: areas and center circle keep their size, the grass between
    them stretches."""
    (l, w), box = STANDARD, BOX_H
    x = np.interp(X[:, 0], [0, BOX, l / 2 - R, l / 2 + R, l - BOX, l], [0, BOX, L / 2 - R, L / 2 + R, L - BOX, L]) + np.minimum(X[:, 0], 0) + np.maximum(X[:, 0] - l, 0)
    y = np.interp(X[:, 1], [0, w / 2 - box, w / 2 + box, w], [0, W / 2 - box, W / 2 + box, W]) + np.minimum(X[:, 1], 0) + np.maximum(X[:, 1] - w, 0)
    return np.c_[x, y]


def axes(s):
    """Camera right, down, forward axes in the world; s is (..., 4)."""
    s = np.asarray(s, float)
    sp, cp, st, ct, sr, cr = (f(s[..., i]) for i in range(3) for f in (np.sin, np.cos))
    z = np.zeros_like(sp)
    right = np.stack([cp, sp, z], -1)
    fwd = np.stack([sp * ct, -cp * ct, st], -1)
    down = np.stack([-sp * st, cp * st, ct], -1)
    cr, sr = cr[..., None], sr[..., None]
    return right * cr + down * sr, down * cr - right * sr, fwd


def project(s, g, X, size):
    """Ground points (M,2) or world points (M,3) -> pixels (..., M, 2), and depth. s is (..., 4)."""
    X = np.asarray(X, float)
    if X.shape[-1] == 2:
        X = np.concatenate([X, np.zeros(X.shape[:-1] + (1,))], -1)
    return rays_to_px(s, g, X - np.asarray(g)[..., None, :3], size)


def rays_to_px(s, g, d, size):
    r, dn, fw = axes(s)
    z = (d @ fw[..., None])[..., 0]
    zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
    f = np.exp(np.asarray(s)[..., 3])[..., None]
    p = np.stack([f * (d @ r[..., None])[..., 0] / zs, f * (d @ dn[..., None])[..., 0] / zs], -1)
    rho2 = (p ** 2).sum(-1, keepdims=True) / (size[0] ** 2 + size[1] ** 2) * 4
    k = np.asarray(g)[..., 3, None, None] if np.ndim(g) > 1 else g[3]
    # rho is capped so points far outside the picture can't fold back into it
    return p * (1 + k * np.minimum(rho2, 4)) + np.array(size) / 2, z


def px_to_rays(s, g, uv, size):
    """Pixels (M,2) -> world ray directions (M,3) for one camera state."""
    q = np.asarray(uv, float) - np.array(size) / 2
    p = q
    for _ in range(6):
        p = q / (1 + g[3] * np.minimum((p ** 2).sum(-1, keepdims=True) / (size[0] ** 2 + size[1] ** 2) * 4, 4))
    r, dn, fw = axes(s)
    p = p / np.exp(s[3])
    return p[:, :1] * r + p[:, 1:] * dn + fw


def to_pitch(s, g, uv, size):
    """Pixels -> pitch metres; nan for pixels at or above the horizon."""
    d = px_to_rays(s, g, uv, size)
    t = np.where(d[:, 2] > 1e-4, -g[2] / np.where(d[:, 2] > 1e-4, d[:, 2], 1), np.nan)
    return g[:2] + d[:, :2] * t[:, None]


EPS = np.array([1e-5, 1e-5, 1e-5, 1e-5])


def jac(fun, s, batch=True):
    """Numeric Jacobian of fun(state) -> (N, 2) with respect to the 4 state numbers: (N, 2, 4).
    batch: fun accepts many states at once, (8, 4) -> (8, N, 2)."""
    q = np.concatenate([s + np.diag(EPS), s - np.diag(EPS)])
    v = fun(q) if batch else np.stack([fun(x) for x in q])
    return np.moveaxis(v[:4] - v[4:], 0, -1) / (2 * EPS)


def pitch_cov(s, g, cov, uv, size, px):
    """2x2 covariance (m^2) of pixels mapped to the pitch: camera uncertainty, plus an error of px pixels that
    averaging cannot remove (where the feet are, and how far the fitted lines visibly miss the paint)."""
    J = jac(lambda q: to_pitch(q, g, uv, size), s, batch=False)
    h = 0.5
    K = np.stack([to_pitch(s, g, uv + h * e, size) - to_pitch(s, g, uv - h * e, size) for e in np.eye(2)], -1) / (2 * h)
    return J @ cov @ J.transpose(0, 2, 1) + K @ K.transpose(0, 2, 1) * px ** 2


def pitch_sigma(s, g, cov, uv, size, px):
    """1-sigma position error (m) of the same."""
    return np.sqrt(np.trace(pitch_cov(s, g, cov, uv, size, px), axis1=1, axis2=2))
