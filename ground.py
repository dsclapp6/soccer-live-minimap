"""Where the pitch lies in every picture of a demo clip, so that the page can paint on the grass.
    .venv/bin/python ground.py web/clips/attack.json
Each player's feet are known both in the picture and on the pitch. That fixes the flat-ground mapping between the two."""
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d


def fit(ground, picture):
    """The 3x3 mapping from pitch (100 m units) to picture (widths) that explains all pairs, by least squares."""
    rows = []
    for (x, y), (u, v) in zip(ground, picture):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    return np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)


def through(h, points):
    q = np.c_[points, np.ones(len(points))] @ h.T
    return q[:, :2] / q[:, 2:]


def solve(clip):
    width, pairs = clip["size"][0], []
    for i in range(clip["frames"]):
        seen = [(p["x"][i] / 1000, p["y"][i] / 1000, p["u"][i] / width, p["v"][i] / width)
                for p in clip["people"] if p["x"][i] is not None and p["u"][i] is not None and p["a"][i] == 1]
        assert len(seen) >= 8, f"frame {i}: {len(seen)} players are too few"
        pairs.append(np.array(seen))
    first = [fit(p[:, :2], p[:, 2:]) for p in pairs]
    # The camera pans smoothly: steady four points of the picture, placed on the pitch, over a few frames.
    corners = np.array([[.1, .2], [.9, .2], [.9, .52], [.1, .52]])
    spots = np.array([through(np.linalg.inv(h), corners) for h in first])
    spots = gaussian_filter1d(spots, 2, axis=0, mode="nearest")
    maps = [fit(s, corners) for s in spots]
    maps = [h / h[2, 2] for h in maps]
    off = np.concatenate([np.linalg.norm(through(h, p[:, :2]) - p[:, 2:], axis=1) * width for h, p in zip(maps, pairs)])
    return maps, off


def rows(maps):
    """The mappings as plain lists of 9 numbers, row by row."""
    return [[round(float(v), 6) for v in h.ravel()] for h in maps]


if __name__ == "__main__":
    path = sys.argv[1]
    clip = json.load(open(path))
    maps, off = solve(clip)
    print(f"feet are {np.median(off):.2f} px from the mapping, 95% within {np.percentile(off, 95):.2f} px, picture {clip['size'][0]} px wide")
    assert np.median(off) < 2
    clip["ground"] = rows(maps)
    json.dump(clip, open(path, "w"), separators=(",", ":"))
