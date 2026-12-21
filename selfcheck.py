"""Film a synthetic pitch with a known panning, zooming camera, calibrate it blind, report the error in metres.

The camera starts on the left box, pans to midfield, zooms in on empty grass where NO line is visible, then pans
to the right box. The solver gets only the pictures and the player boxes: where the camera stands, where it looks and
the lens distortion are for it to find. Then the players are followed across the pitch and their tracks checked.

Before that: the pitch against the laws of the game, views that must be refused, and the whole program on
the real demo clip, where the map is compared with positions measured by hand.

It leaves four of the simulated frames in out/synthetic.jpg. To refresh the picture in docs/, copy that file there.
"""
import csv
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import calibrate
import detect
import evaluate
import minimap
import people
import pitch

SIZE, N, SS = (1280, 720), 240, 2
G = np.array([50.0, 112.0, -17.0, -0.012])
PPM, PAD = 20, 14.0       # texture pixels per metre, metres of surround


def truth():
    """Camera states: (frame, pan target x, y, log f) key poses, smoothly joined, plus operator wobble."""
    keys = np.array([[0, 14, 36, 1900], [60, 26, 36, 2100], [100, 31, 33, 6500], [140, 33, 34, 6500],
                     [185, 72, 36, 2300], [239, 91, 34, 2000]], float)
    i = np.arange(N)
    u = np.searchsorted(keys[1:, 0], i, 'left').clip(0, len(keys) - 2)
    a = (i - keys[u, 0]) / (keys[u + 1, 0] - keys[u, 0])
    a = a * a * (3 - 2 * a)
    v = keys[u, 1:] * (1 - a[:, None]) + keys[u + 1, 1:] * a[:, None]
    d = np.c_[v[:, :2], np.zeros(N)] - G[:3]
    return np.c_[np.arctan2(d[:, 0], -d[:, 1]) + 4e-4 * np.sin(i / 3), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
                 + 4e-4 * np.cos(i / 4), np.radians(0.4) + 1e-3 * np.sin(i / 30), np.log(v[:, 2])]


def textures():
    rng = np.random.default_rng(1)
    w, h = int((pitch.L + 2 * PAD) * PPM), int((pitch.W + 2 * PAD) * PPM)
    coarse = cv2.resize(rng.normal(0, 1, (h // 10, w // 10)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    shade = 1 + 0.05 * coarse + 0.07 * rng.normal(0, 1, (h, w)) + 0.06 * np.sign(np.sin(np.arange(w) / PPM * np.pi / 5.5))
    ground = np.float32([55, 130, 70]) * shade[..., None].astype(np.float32)
    X, _, lid = pitch.lines(0.05)
    for j in np.unique(lid):
        cv2.polylines(ground, [np.round((X[lid == j] + PAD) * PPM * 16 - 8).astype(np.int32)], False, (225, 230, 228),
                      int(0.12 * PPM), cv2.LINE_AA, 4)
    for x in (pitch.SPOT, pitch.L - pitch.SPOT):
        cv2.circle(ground, (int((x + PAD) * PPM), int((34 + PAD) * PPM)), 2, (225, 230, 228), -1)
    crowd = cv2.resize(rng.integers(20, 200, (100, 700, 3)).astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    return ground, crowd


def undistorted():
    """Every (super-sampled) pixel with the lens distortion removed, relative to the image centre."""
    u, v = np.meshgrid((np.arange(SIZE[0] * SS) + 0.5) / SS - 0.5, (np.arange(SIZE[1] * SS) + 0.5) / SS - 0.5)
    return pitch.px_to_rays(np.zeros(4), G, np.c_[u.ravel(), v.ravel()], SIZE)[:, [0, 2]].astype(np.float32)


def players(i):
    rng = np.random.default_rng(7)
    p0, v = rng.uniform([2, 3], [103, 65], (40, 2)), rng.normal(0, 2.5, (40, 2))
    return p0 + v * np.sin(i / 25 + np.arange(40))[:, None]


def boxes(i, s, g=G):
    """Player boxes, which pitch position each belongs to, and which player it is."""
    P = players(i)
    foot, z = pitch.project(s, g, P, SIZE)
    head, _ = pitch.project(s, g, np.c_[P, np.full(len(P), -1.8)], SIZE)
    h = foot[:, 1] - head[:, 1]
    B = np.c_[foot[:, 0] - 0.2 * h, head[:, 1], foot[:, 0] + 0.2 * h, foot[:, 1]]
    ok = (z > 1) & (foot > 0).all(1) & (foot < SIZE).all(1)
    return B[ok], P[ok], np.flatnonzero(ok)


def render(i, s, ground, crowd, norm, G=G):
    w, h = SIZE[0] * SS, SIZE[1] * SS
    r, dn, fw = pitch.axes(s)
    d = norm / np.float32(np.exp(s[3])) @ np.float32([r, dn]) + np.float32(fw)
    t = -G[2] / np.where(d[:, 2] > 1e-4, d[:, 2], 1e-4)
    X = G[:2] + d[:, :2] * t[:, None]
    at = lambda a: a.reshape(h, w).astype(np.float32)
    img = cv2.remap(ground, at((X[:, 0] + PAD) * PPM - 0.5), at((X[:, 1] + PAD) * PPM - 0.5), cv2.INTER_LINEAR, borderValue=(90, 90, 90))
    tw = (-8 - G[1]) / np.minimum(d[:, 1], -1e-4)                  # crowd stand: a wall 8 m behind the far line
    wall = cv2.remap(crowd, at((G[0] + d[:, 0] * tw + 80) * 10), at((G[2] + d[:, 2] * tw + 40) * 10), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img = np.where((X[:, 1].reshape(h, w) < -8)[..., None] | (d[:, 2].reshape(h, w) <= 1e-4)[..., None], wall, img)
    img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    B, _, who = boxes(i, s, G)
    for j, (x0, y0, x1, y1) in zip(who, B):
        cv2.ellipse(img, (int((x0 + x1) / 2), int((y0 + y1) / 2)), (int((x1 - x0) / 3), int((y1 - y0) / 2)), 0, 0, 360,
                    (200, 110, 40) if j % 2 else (40, 40, 200), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0) + np.random.default_rng(i).normal(0, 5, img.shape)
    return cv2.imdecode(cv2.imencode('.jpg', img.clip(0, 255).astype(np.uint8), [1, 80])[1], 1)


def check_pitch():
    """Every size here is written out from the laws of the game, not taken from the code under test."""
    assert (pitch.L, pitch.W) == (105, 68), 'without --pitch the map is not the standard size'
    for size in ((105, 68), (100, 64), (105, 68)):
        pitch.resize(*size)
        l, w = size
        X = pitch.LX
        on = lambda x, y: np.hypot(*(X - [x, y]).T).min() < 0.2
        assert abs(X[:, 0].max() - l) < 0.1 and abs(X[:, 1].max() - w) < 0.1 and np.abs(X.min(0)).max() < 0.1, 'outline'
        for x in (16.5, l - 16.5):
            assert on(x, w / 2 - 20.16) and on(x, w / 2 + 20.16), 'penalty area'
        for x in (5.5, l - 5.5):
            assert on(x, w / 2 - 9.16) and on(x, w / 2 + 9.16), 'goal area'
        assert on(l / 2 + 9.15, w / 2) and on(l / 2, w / 2 - 9.15) and not on(l / 2 + 8, w / 2 + 2), 'center circle'
        assert on(11 + 9.15, w / 2) and on(l - 11 - 9.15, w / 2), 'penalty arcs'
        marks = np.array([[0, 0], [16.5, 13.84], [16.5, 54.16], [52.5, 34], [52.5, 24.85], [88.5, 34], [105, 68]])
        there = np.array([[0, 0], [16.5, w / 2 - 20.16], [16.5, w / 2 + 20.16], [l / 2, w / 2], [l / 2, w / 2 - 9.15], [l - 16.5, w / 2], [l, w]])
        assert np.abs(pitch.from_standard(marks) - there).max() < 0.1, 'landmarks on a pitch of another size'
    pitch.known = False


# Where the paint crosses in frame 440 of demo/corner.mp4, read off the picture by hand, and where the laws put it
CLIP, FRAME = Path(__file__).parent / 'demo' / 'corner.mp4', 440
PIXELS = [[1321, 694], [334, 412], [305, 547], [954, 426], [1105, 528], [677, 469]]
PLACES = [[16.5, 54.16], [5.5, 24.84], [5.5, 43.16], [16.5, 26.69], [16.5, 41.31], [11, 34]]


FEET = [((1143, 432), 'referee'), ((1291, 505), 'team B'), ((1255, 572), 'team A'), ((481, 500), 'team B'), ((224, 449), 'team B')]


def check_real():
    """The whole program on the demo clip: people found, right places, right colors, drawn where they belong."""
    with tempfile.TemporaryDirectory() as tmp:
        cut = Path(shutil.copy(CLIP, Path(tmp) / 'selfcheck.mp4'))
        top = calibrate.paint_image(list(minimap.frames_of(CLIP, FRAME + 1))[FRAME], [])
        assert (top[:270] > 0).mean() < 1e-4 and (top[300:] > 0).sum() > 2000, 'paint in the stands, or none on the pitch'
        subprocess.run([sys.executable, 'minimap.py', str(cut)], cwd=Path(__file__).parent, check=True, stdout=subprocess.DEVNULL)
        # half a second of it fits two cameras 5 m apart, and the first 100 frames once got a map 16 m off that claimed 0.6 m
        d = minimap.first_pass(cut, None, cut.stem)
        why = [minimap.calibrate_all(evaluate.piece(d, a, b))[0][2:] for a, b in ((440, 452), (0, 100))]
        assert why[0] == (None, calibrate.UNCLEAR), 'did not notice that two cameras fit'
        assert why[1][0] is None, 'mapped a view that fits several cameras'
        made = Path(__file__).parent / 'out'
        rows = [q for q in csv.DictReader(open(made / 'selfcheck.csv')) if int(q['frame']) == FRAME and q['who'] != 'ball']
        frame = list(minimap.frames_of(made / 'selfcheck.mp4'))[FRAME]
        for f in made.glob('selfcheck*'):
            f.unlink()
    H, _ = cv2.findHomography(np.float64(PIXELS), np.float64(PLACES))
    far = []
    # feet of people who stand alone, by hand, with the kit they wear
    for (u, v), who in FEET:
        x, y = cv2.perspectiveTransform(np.float64([[[u, v]]]), H)[0, 0]
        near = min(rows, key=lambda q: np.hypot(float(q['x_m']) - x, float(q['y_m']) - y))
        far.append(np.hypot(float(near['x_m']) - x, float(near['y_m']) - y))
        assert near['who'] == who, f"{who} at {x:.0f}, {y:.0f} came out as {near['who']}"
        # the map is drawn at 5.7 px per meter from (1301, 150); look left of the middle, where one player has the ball
        dot = frame[round(150 + 5.7 * float(near['y_m'])), round(1297 + 5.7 * float(near['x_m']))].astype(int)
        ink = {'team A': (60, 60, 235), 'team B': (235, 150, 40), 'referee': (40, 215, 245)}[who]
        assert np.abs(dot - ink).max() < 60, f'no {who} dot at {x:.0f}, {y:.0f} on the map, but color {dot}'
    print(f"real clip: {len(rows)} people mapped, the {len(FEET)} measured by hand are {np.median(far):.2f} m off typically, {max(far):.2f} m at worst")
    assert len(rows) >= 10 and max(far) < 1.5


def look(frames, boxes):
    """What minimap.look() finds in pictures, with the people given."""
    with ThreadPoolExecutor(3) as ex:
        tops = list(ex.map(calibrate.paint_image, frames, boxes))
        grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
        flows = list(ex.map(calibrate.flow, grey, grey[1:], boxes))
    net, size = detect.session('pitchnet.onnx'), frames[0].shape[1::-1]
    marks = {i: calibrate.landmarks(net.run(None, {'picture': calibrate.net_input(frames[i], tops[i])[None]})[0][0], size) for i in range(0, len(frames), 5)}
    return tops, [cv2.imencode('.png', t)[1] for t in tops], flows, {i: m for i, m in marks.items() if m}


def check_refusals(pngs, flows, marks):
    """Lines that are not a pitch must get no map."""
    upside_down = [cv2.imencode('.png', cv2.imdecode(p, 0)[::-1])[1] for p in pngs[:40]]
    assert calibrate.calibrate_shot(upside_down, flows[:39], {i: m for i, m in marks.items() if i < 40}, SIZE) == (None, calibrate.NO_FIT), 'fitted a pitch to something else'


def check_turf():
    """Streaky fibers all over the picture, as on artificial turf, can be told from paint, and a painted line stays."""
    streaks = np.random.default_rng(4).normal(0, 1, (720, 1280)).astype(np.float32)
    top = np.clip(cv2.blur(streaks, (25, 1)) * 60 + 4, 0, 45).astype(np.uint8)
    line = np.zeros_like(top)
    cv2.line(line, (100, 600), (1200, 250), 1, 5)
    top[line > 0] = 80
    kept = calibrate.unpack(calibrate.without_turf(calibrate.pack(cv2.imencode('.png', top)[1]), SIZE), SIZE) > 10
    assert kept[line > 0].mean() > 0.95 and kept[line == 0].mean() < 0.02, f'turf still counts as paint: {kept[line == 0].mean():.0%} of it'


def check_track():
    """Two players in the same kit run past each other half a meter apart, and neither is seen while they pass. Two more
    run side by side. Everyone keeps their number, in whatever order they are found."""
    rng, fps, n = np.random.default_rng(3), 25, 100
    dets, order = [], []
    for i in range(n):
        x = 6 * (i - n / 2) / fps
        P = np.array([[50 + x, 20], [50 - x, 20.5], [50 + x, 40], [50 + x, 41.5]])
        o = rng.permutation([2, 3] if abs(i - n / 2) < 6 else 4)
        dets.append((P[o] + rng.normal(0, 0.05, (len(o), 2)), np.tile(np.eye(2) * 0.02, (len(o), 1, 1)), np.full(len(o), 0.9), np.full((len(o), 9), 50.0)))
        order.append(o)
    ids = people.track(dets, fps)
    held = [{t for own, o in zip(ids, order) for t, k in zip(own, o) if k == who} for who in range(4)]
    assert all(len(h) == 1 for h in held) and len(set.union(*held)) == 4, f'players swapped numbers: {held}'


def check_motion(pngs, flows, marks, S, g):
    """A false reading of the background motion between two frames: recover from it, or hide what it spoiled."""
    k, feet = 21, np.stack(np.meshgrid(np.linspace(100, 1180, 8), np.linspace(350, 700, 5)), -1).reshape(-1, 2)
    jump = lambda px: flows[:k] + [(flows[k][0], flows[k][1] + [px, 0])] + flows[k + 1:]
    blurred = list(pngs)
    blurred[k + 1] = cv2.imencode('.png', np.zeros(SIZE[::-1], np.uint8))[1]
    c, why = calibrate.calibrate_shot(blurred, jump(45), {i: m for i, m in marks.items() if i < k}, SIZE)
    assert c, why
    off = [np.median(np.linalg.norm(minimap.place(c, i, feet, SIZE)[0] - pitch.to_pitch(S[i], g, feet, SIZE), axis=1)) for i in range(k + 2, len(pngs))]
    assert np.median(off) < 0.8, f'one blurred frame put the frames after it {np.median(off):.1f} m off'
    c, why = calibrate.calibrate_shot(pngs, jump(120), marks, SIZE)
    shown = []
    for i in range(len(pngs) if c else 0):
        xy, says = minimap.place(c, i, feet, SIZE)
        shown += list(np.linalg.norm(xy - pitch.to_pitch(S[i], g, feet, SIZE), axis=1)[says < minimap.HIDE])
    assert np.percentile(shown or [0], 95) < 1.5, 'shows frames that a false motion reading dragged off the lines'
    print(f'a false motion reading: {np.median(off):.2f} m off after it, and nothing wrong shown after a large one')


def check_people(frames, pngs, flows, marks, S):
    """Two shots through the same steps as a real clip, with a known answer for every dot."""
    G2, n2, dark = np.array([80.0, 104.0, -12.0, -0.012]), 50, 12
    at = np.c_[np.linspace(84, 92, n2), np.full(n2, 34), np.zeros(n2)] - G2[:3]
    S2 = np.c_[np.arctan2(at[:, 0], -at[:, 1]), np.arctan2(at[:, 2], np.hypot(at[:, 0], at[:, 1])), np.zeros(n2), np.full(n2, np.log(1400))]
    ground, crowd = textures()
    norm = undistorted()
    with ThreadPoolExecutor(2) as ex:
        second = list(ex.map(lambda i: render(i, S2[i], ground, crowd, norm, G2), range(n2)))
    _, pngs2, flows2, marks2 = look(second, [boxes(i, S2[i], G2)[0] for i in range(n2)])
    check_motion(pngs2, flows2, marks2, S2, G2)
    none = np.zeros((0, 2)), np.zeros((0, 2))
    still = np.stack(np.meshgrid(np.linspace(100, 1180, 12), np.linspace(100, 620, 8)), -1).reshape(-1, 2)
    for i in range(n2 - dark, n2):                                  # the end of the second shot shows something else,
        pngs2[i] = cv2.imencode('.png', cv2.imdecode(pngs2[i], 0)[::-1])[1]
        flows2[i - 1] = (still, still) if i < n2 - dark // 2 else none      # first as if the camera still followed, then not
        marks2.pop(i, None)
    rng, gone = np.random.default_rng(5), 6
    real, found, ball, kick = [], [], [], []
    for i, f in enumerate(frames + second):
        j, s, g = (i, S[i], G) if i < N else (i - N, S2[i - N], G2)
        B, P, who = boxes(j, s, g)
        keep = (rng.random(len(B)) > 0.1) & ~((who == gone) & (i > 25) & (i < 45))      # one in ten is missed, one player for longer
        B = B[keep] + rng.normal(0, 1.5, (keep.sum(), 4))
        found.append((np.c_[B, np.full(len(B), 0.8)], np.array([people.kit(f, b) for b in B]).reshape(-1, 9)))
        real.append((P[keep], who[keep]))
        kick.append(np.array([[10 + 0.3 * j, 50 - 0.1 * j]]))
        uv = pitch.project(s, g, kick[-1], SIZE)[0]
        ball.append(np.c_[np.r_[uv, rng.uniform(0, SIZE, (2, 2))], [0.8, 0.6, 0.55]])
    d = dict(fps=25, size=SIZE, people=found, ball=ball, tops=pngs + pngs2, flows=flows + [none] + flows2,
             cut=[False] * (N - 1) + [True] + [False] * (n2 - 1), kps=marks | {N + i: m for i, m in marks2.items()})
    shots = minimap.calibrate_all(d)
    rows, balls = minimap.locate_people(d, shots)
    err, team, held, shown, ball_err = [], [], {}, 0, []
    for i, (own, (P, who)) in enumerate(zip(rows, real)):
        if i >= N + n2 - dark:
            shown += len(own) + (balls[i] is not None)
            continue
        for t, side, x, y, *_ in own:
            k = np.hypot(*(P - [x, y]).T).argmin()
            err.append(np.hypot(*(P[k] - [x, y])))
            team.append(side == who[k] % 2)                         # red is team A, blue is team B
            held.setdefault((i >= N, who[k]), []).append(t)
        if balls[i]:
            ball_err.append(np.hypot(*(kick[i][0] - balls[i][:2])))
    steady = np.mean([max(map(v.count, set(v))) / len(v) for v in held.values()])
    print(f"people: {np.median(err):.2f} m off typically, {np.percentile(err, 95):.2f} m for the worst 5%; {np.mean(team):.0%} in the right team, "
          f"{steady:.0%} under one number; {shown} dots where the view was lost; ball in {len(ball_err)} frames, {np.median(ball_err or [99]):.2f} m off")
    assert len(err) > 0.8 * sum(len(P) for P, _ in real[:-dark]) and np.percentile(err, 95) < 1.2, 'people in the wrong place'
    assert np.mean(team) > 0.97 and steady > 0.95 and not shown, 'teams, numbers, or dots in a lost view'
    assert len(set(held[False, gone])) == 1, 'a player who was hidden for a moment came back as someone else'
    assert len(ball_err) > 60 and np.percentile(ball_err, 95) < 1, 'ball'


def main():
    check_pitch()
    check_turf()
    check_track()
    S = truth()
    ground, crowd = textures()
    norm = undistorted()
    with ThreadPoolExecutor(2) as ex:
        frames = list(ex.map(lambda i: render(i, S[i], ground, crowd, norm), range(N)))
    out = Path(__file__).parent / 'out'
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / 'synthetic.jpg'), np.vstack([np.hstack([frames[0], frames[70]]), np.hstack([frames[120], frames[-1]])]))
    bx = [boxes(i, S[i])[0] for i in range(N)]
    tops, pngs, flows, marks = look(frames, bx)
    off = [np.linalg.norm(pitch.to_pitch(S[i], G, uv, SIZE) - X, axis=1) for i, (X, uv, _) in marks.items()]
    print(f"pitch net: made sense of {len(marks)} of {len(range(0, N, 5))} pictures, {np.median(np.concatenate(off)):.1f} m off before fitting")
    c, why = calibrate.calibrate_shot(pngs, flows, marks, SIZE)
    assert c, why
    print(f"camera position error {np.linalg.norm(c['g'][:3] - G[:3]):.2f} m, distortion {c['g'][3]:.4f} (true {G[3]})")

    rng = np.random.default_rng(5)
    rows = []
    for i in range(N):
        B, P, _ = boxes(i, S[i])
        if not len(B):
            continue
        foot = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3]]
        cam = np.linalg.norm(pitch.to_pitch(c['S'][i], c['g'], foot, SIZE) - P, axis=1)
        noisy = foot + rng.normal(0, 2, foot.shape)
        tot = np.linalg.norm(pitch.to_pitch(c['S'][i], c['g'], noisy, SIZE) - P, axis=1)
        sig = pitch.pitch_sigma(c['S'][i], c['g'], c['cov'][i], foot, SIZE, np.hypot(2, c['misfit'][i]))
        rows += [(i, a, b, e, c['support'][i]) for a, b, e in zip(cam, tot, sig)]
    r = np.array(rows)
    _, _, vis = zip(*[(0, 0, calibrate.find_paint(S[i], G, np.zeros(SIZE[::-1], np.uint8), SIZE, 3)[0]) for i in range(N)])
    bare = np.array([len(v) < 8 for v in vis])
    no_lines = bare[r[:, 0].astype(int)]
    print(f"{bare.sum()} of {N} frames show no line at all")
    print(f"{'':28}{'median':>8}{'95%':>8}{'worst':>8}   metres")
    for name, sel, col in [('camera only, lines visible', ~no_lines, 1), ('camera only, carried', no_lines, 1),
                           ('with 2 px foot noise, all', no_lines | True, 2)]:
        e = r[sel, col]
        print(f"{name:28}{np.median(e):8.3f}{np.percentile(e, 95):8.3f}{e.max():8.3f}")
    inside = np.mean(r[:, 2] < 2 * r[:, 3])
    print(f"error within 2x the predicted sigma: {inside:.0%} of positions (about 87-95% is right)")
    assert bare.sum() > 10, 'the no-lines stretch is missing from the test'
    assert np.percentile(r[~no_lines, 1], 95) < 0.3 and np.percentile(r[no_lines, 1], 95) < 1.0
    assert inside > 0.85, 'the uncertainty is too optimistic'

    gap = sorted(c['cov'][bare, 0, 0])[-5] / np.median(c['cov'][~bare, 0, 0])
    assert gap > 4, 'carrying the camera without lines costs no confidence'
    check_refusals(pngs, flows, marks)
    check_people(frames, pngs, flows, marks, S)
    check_real()
    print('OK')


if __name__ == '__main__':
    sys.exit(main())
