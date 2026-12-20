"""Find people and the ball with a ready-made detector, run by ONNX Runtime.

The detector sees squares of 640 px, and distant players are small, so each frame is cut into overlapping tiles.
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).parent / 'models'
TILES, OVERLAP = (2, 1), 0.12


def session(name):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    return ort.InferenceSession(str(MODELS / name), o, providers=['CPUExecutionProvider'])


def tiles(w, h):
    """Corners (x0, y0, x1, y1) of the tiles that cover a w x h picture."""
    tw, th = (int(n / (k - (k - 1) * OVERLAP)) for n, k in zip((w, h), TILES))
    return [(x, y, x + tw, y + th) for y in np.linspace(0, h - th, TILES[1]).astype(int) for x in np.linspace(0, w - tw, TILES[0]).astype(int)]


def overlap(a, B):
    """Intersection over union of one box with many."""
    i = np.prod(np.clip(np.minimum(a[2:4], B[:, 2:4]) - np.maximum(a[:2], B[:, :2]), 0, None), 1)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return i / (area(a) + area(B) - i + 1e-9)


def merge(boxes, limit=0.6):
    """Keep the best of boxes (x0, y0, x1, y1, score) that show the same thing."""
    boxes, keep = boxes[np.argsort(-boxes[:, 4])], []
    while len(boxes):
        keep.append(boxes[0])
        boxes = boxes[1:][overlap(boxes[0], boxes[1:]) < limit]
    return np.array(keep).reshape(-1, 5)


def detect(net, img, floor=0.05):
    """People and ball candidates in a frame, each as rows of x0, y0, x1, y1, score."""
    h, w = img.shape[:2]
    found = [[], []]
    for x0, y0, x1, y1 in tiles(w, h):
        x = cv2.resize(img[y0:y1, x0:x1], (640, 640), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        scores, b = (o[0] for o in net.run(None, {'picture': x.transpose(2, 0, 1)[None].astype(np.float32) / 255}))
        b = np.c_[b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2] * np.tile([x1 - x0, y1 - y0], 2) + [x0, y0, x0, y0]
        # a box cut by an inner tile edge is seen whole in the next tile
        cut = (b[:, 0] < x0 + 2) & (x0 > 0) | (b[:, 2] > x1 - 2) & (x1 < w - 2) | (b[:, 1] < y0 + 2) & (y0 > 0) | (b[:, 3] > y1 - 2) & (y1 < h - 2)
        for k in (0, 1):
            s = scores[:, k] * np.where(cut, 0.5, 1)
            found[k].append(np.c_[b, s][s > floor])
    return [merge(np.vstack(f)) for f in found]
