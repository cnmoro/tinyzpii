"""Fit isotonic calibration of span confidence on the dev split and store it
in the weights file. Reports expected calibration error (ECE) on test.

python scripts/calibrate.py data/w_v3.npz
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyzpii import PIIDetector  # noqa: E402


def collect(det, files, n):
    rows = []
    rng = random.Random(0)
    docs = [json.loads(l) for f in files for l in open(f)]
    rng.shuffle(docs)
    for d in docs[:n]:
        gold = {tuple(s) for s in d["spans"]}
        for e in det.detect(d["text"]):
            if e.score >= 0.99 and e.text and det.use_rules and e.score == 0.99:
                continue  # rule hit, not calibrated
            rows.append((e.score, (e.start, e.end, e.label) in gold))
    a = np.array(rows, dtype=np.float64)
    return a[:, 0], a[:, 1]


def isotonic(x, y):
    o = np.argsort(x)
    x, y = x[o], y[o]
    blocks = []  # [sum_y, count, x_min, x_max]
    for xi, yi in zip(x, y):
        blocks.append([yi, 1.0, xi, xi])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c, _, xm = blocks.pop()
            blocks[-1][0] += s; blocks[-1][1] += c; blocks[-1][3] = xm
    cx, cy = [], []
    for s, c, a, b in blocks:
        cx.append((a + b) / 2); cy.append(s / c)
    return np.array(cx), np.clip(np.array(cy), 0.01, 0.995)


def ece(p, y, bins=10):
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
            print(f"   [{lo:.1f},{hi:.1f}) n={m.sum():6d} conf={p[m].mean():.3f} acc={y[m].mean():.3f}")
    return e


def main(path):
    w = dict(np.load(path))
    w.pop("calib_x", None); w.pop("calib_y", None)
    np.savez_compressed(path, **w)
    det = PIIDetector(weights=path)
    x, y = collect(det, ["data/unified/dev.jsonl"], 5000)
    cx, cy = isotonic(x, y)
    xt, yt = collect(det, ["data/unified/test.jsonl", "data/unified/synth_pt_test.jsonl"], 4000)
    print("raw ECE on test:"); print(f"  {ece(xt, yt):.4f}")
    print("calibrated ECE on test:"); print(f"  {ece(np.interp(xt, cx, cy), yt):.4f}")
    w["calib_x"] = cx.astype(np.float32); w["calib_y"] = cy.astype(np.float32)
    np.savez_compressed(path, **w)
    print("saved calibration with", len(cx), "knots")


if __name__ == "__main__":
    main(sys.argv[1])
