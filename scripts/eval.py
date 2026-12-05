"""End-to-end evaluation through the shipped numpy pipeline.

python scripts/eval.py --weights data/w_base.npz [--files ...] [--n 1500]

Reports per (src, lang) bucket:
  span-F1   exact (start, end, label) match
  char-P/R  redaction quality: is each character inside *some* PII span,
            regardless of label - what matters when masking text
"""
import argparse
import collections
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyzpii import PIIDetector  # noqa: E402
from tinyzpii.labels import LABELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="data/weights.npz")
ap.add_argument("--files", nargs="+", default=["data/unified/test.jsonl", "data/unified/synth_pt_test.jsonl"])
ap.add_argument("--n", type=int, default=1500, help="docs per bucket")
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--no_rules", action="store_true")
ap.add_argument("--per_label", action="store_true")
args = ap.parse_args()

det = PIIDetector(weights=args.weights, threshold=args.threshold, use_rules=not args.no_rules)
buckets = collections.defaultdict(list)
for fn in args.files:
    with open(fn) as f:
        for line in f:
            d = json.loads(line)
            buckets[(d["src"], d["lang"])].append(d)
rng = random.Random(0)
tot_chars = tot_time = 0
lab = collections.defaultdict(lambda: [0, 0, 0])
print(f"{'bucket':24s} {'docs':>5s} {'span-P':>7s} {'span-R':>7s} {'span-F1':>7s} {'char-P':>7s} {'char-R':>7s} {'char-F1':>7s}")
allrow = np.zeros(5)
for key in sorted(buckets):
    docs = buckets[key]
    rng.shuffle(docs)
    docs = docs[:args.n]
    tp = fp = fn = 0
    ctp = cfp = cfn = 0
    for d in docs:
        t0 = time.perf_counter()
        ents = det.detect(d["text"])
        tot_time += time.perf_counter() - t0
        tot_chars += len(d["text"])
        gold = {(s, e, l) for s, e, l in d["spans"]}
        pred = {(x.start, x.end, x.label) for x in ents}
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        for s, e, l in gold & pred:
            lab[l][0] += 1
        for s, e, l in pred - gold:
            lab[l][1] += 1
        for s, e, l in gold - pred:
            lab[l][2] += 1
        g = np.zeros(len(d["text"]), bool); p = np.zeros(len(d["text"]), bool)
        for s, e, _ in gold:
            g[s:e] = True
        for x in ents:
            p[x.start:x.end] = True
        ws = np.array([not c.isspace() for c in d["text"]])
        ctp += (g & p & ws).sum(); cfp += (~g & p & ws).sum(); cfn += (g & ~p & ws).sum()
    P = tp / max(1, tp + fp); Rr = tp / max(1, tp + fn); F = 2 * P * Rr / max(1e-9, P + Rr)
    cP = ctp / max(1, ctp + cfp); cR = ctp / max(1, ctp + cfn); cF = 2 * cP * cR / max(1e-9, cP + cR)
    allrow += [F, cP, cR, cF, 1]
    print(f"{key[0] + '/' + key[1]:24s} {len(docs):5d} {P:7.3f} {Rr:7.3f} {F:7.3f} {cP:7.3f} {cR:7.3f} {cF:7.3f}")
m = allrow[:4] / allrow[4]
print(f"{'MACRO':24s} {'':5s} {'':7s} {'':7s} {m[0]:7.3f} {m[1]:7.3f} {m[2]:7.3f} {m[3]:7.3f}")
print(f"speed: {tot_time / tot_chars * 1e6:.2f} us/char  ({tot_chars / tot_time / 1e6:.2f} MB/s)")
if args.per_label:
    for l in LABELS:
        tp, fp, fn = lab[l]
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        print(f"  {l:10s} F1 {f1:.3f}  (tp {tp} fp {fp} fn {fn})")
