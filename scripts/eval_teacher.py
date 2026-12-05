"""Score GLiNER2-PII (the candidate teacher) on the same buckets as eval.py,
mapping its labels into ours. Char-level redaction P/R + span F1.

python scripts/eval_teacher.py --n 200
"""
import argparse
import collections
import json
import random
import time

import numpy as np
from gliner2 import GLiNER2

MAP = {"person": "PERSON", "email": "EMAIL", "phone_number": "PHONE", "street_address": "ADDRESS",
       "city": "LOCATION", "state_or_region": "LOCATION", "postal_code": "POSTCODE",
       "date_of_birth": "DATE", "sensitive_date": "DATE", "national_id_number": "ID", "passport_number": "ID",
       "drivers_license_number": "ID", "tax_id": "ID", "account_number": "BANK", "iban": "BANK",
       "routing_number": "BANK", "card_number": "CARD", "card_cvv": "CARD", "username": "USERNAME",
       "ip_address": "NETWORK", "password": "SECRET", "api_key": "SECRET", "account_id": "ID"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["data/unified/test.jsonl", "data/unified/synth_pt_test.jsonl"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    m = GLiNER2.from_pretrained("fastino/gliner2-privacy-filter-PII-multi").to("cuda")
    labels = list(MAP)
    buckets = collections.defaultdict(list)
    for fn in args.files:
        for line in open(fn):
            d = json.loads(line)
            buckets[(d["src"], d["lang"])].append(d)
    rng = random.Random(0)
    tt = tc = 0
    for key in sorted(buckets):
        docs = buckets[key]
        rng.shuffle(docs)
        tp = fp = fn = ctp = cfp = cfn = 0
        for d in docs[:args.n]:
            t = d["text"]
            a = time.perf_counter()
            r = m.extract_entities(t, labels, threshold=args.threshold, include_spans=True)
            tt += time.perf_counter() - a; tc += len(t)
            pred = set()
            for lab, items in r["entities"].items():
                for it in items:
                    pred.add((it["start"], it["end"], MAP[lab]))
            gold = {tuple(s) for s in d["spans"]}
            tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
            g = np.zeros(len(t), bool); p = np.zeros(len(t), bool)
            for s, e, _ in gold:
                g[s:e] = 1
            for s, e, _ in pred:
                p[s:e] = 1
            ws = np.array([not c.isspace() for c in t])
            ctp += (g & p & ws).sum(); cfp += (~g & p & ws).sum(); cfn += (g & ~p & ws).sum()
        F = 2 * tp / max(1, 2 * tp + fp + fn)
        cP = ctp / max(1, ctp + cfp); cR = ctp / max(1, ctp + cfn)
        print(f"{key[0] + '/' + key[1]:24s} span-F1 {F:.3f} char-P {cP:.3f} char-R {cR:.3f} char-F1 {2 * cP * cR / max(1e-9, cP + cR):.3f}", flush=True)
    print(f"teacher speed (GPU): {tt / tc * 1e6:.1f} us/char")


if __name__ == "__main__":
    main()
