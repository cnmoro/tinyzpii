"""Score on tests/handwritten.txt (independent, hand-labelled EN/PT gold).

python scripts/eval_handwritten.py [weights] [--teacher] [-v]
"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
MARK = re.compile(r"\[([^\]]+)\]\(([A-Z]+)\)")


def load(path=os.path.join(os.path.dirname(__file__), "..", "tests", "handwritten.txt")):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        lang, raw = line.split("|", 1)
        text, spans, last = "", [], 0
        for m in MARK.finditer(raw):
            text += raw[last:m.start()]
            spans.append((len(text), len(text) + len(m.group(1)), m.group(2)))
            text += m.group(1)
            last = m.end()
        text += raw[last:]
        out.append((lang, text, spans))
    return out


def score(predict, verbose=False):
    rows = {}
    for lang, text, gold in load():
        pred = set(predict(text))
        gold = set(gold)
        g = np.zeros(len(text), bool); p = np.zeros(len(text), bool)
        for s, e, _ in gold:
            g[s:e] = 1
        for s, e, _ in pred:
            p[s:e] = 1
        ws = np.array([not c.isspace() for c in text])
        r = rows.setdefault(lang, np.zeros(6))
        r += [len(gold & pred), len(pred - gold), len(gold - pred),
              (g & p & ws).sum(), (~g & p & ws).sum(), (g & ~p & ws).sum()]
        if verbose and gold != pred:
            print("  -", sorted((text[s:e], l) for s, e, l in gold - pred),
                  "+", sorted((text[s:e], l) for s, e, l in pred - gold))
    for lang, (tp, fp, fn, ctp, cfp, cfn) in sorted(rows.items()):
        f = 2 * tp / max(1, 2 * tp + fp + fn)
        cp, cr = ctp / max(1, ctp + cfp), ctp / max(1, ctp + cfn)
        print(f"{lang}: span-F1 {f:.3f}  char-P {cp:.3f} char-R {cr:.3f} char-F1 {2 * cp * cr / max(1e-9, cp + cr):.3f}")


if __name__ == "__main__":
    v = "-v" in sys.argv
    if "--teacher" in sys.argv:
        from gliner2 import GLiNER2
        from eval_teacher import MAP  # noqa
        m = GLiNER2.from_pretrained("fastino/gliner2-privacy-filter-PII-multi")

        def predict(t):
            r = m.extract_entities(t, list(MAP), threshold=0.5, include_spans=True)
            return [(it["start"], it["end"], MAP[k]) for k, v_ in r["entities"].items() for it in v_]
    else:
        from tinyzpii import PIIDetector
        args = [a for a in sys.argv[1:] if not a.startswith("-")]
        d = PIIDetector(weights=args[0] if args else None)

        def predict(t):
            return [(e.start, e.end, e.label) for e in d.detect(t)]
    score(predict, v)
