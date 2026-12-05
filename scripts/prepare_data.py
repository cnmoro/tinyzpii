"""Convert Nemotron-PII and ai4privacy openpii (en+pt) into one jsonl format:
{"text", "spans": [[start, end, LABEL]], "lang", "src"}

Outputs data/unified/{train,dev,test}.jsonl
"""
import ast
import json
import os
import random
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyzpii.labels import AI4PRIVACY, NEMOTRON, merge_spans  # noqa: E402

RAW = "data/raw"
OUT = "data/unified"
os.makedirs(OUT, exist_ok=True)
rng = random.Random(0)


def nemotron(path):
    t = pq.read_table(path, columns=["text", "spans", "locale"]).to_pydict()
    for text, sp in zip(t["text"], t["spans"]):
        spans = [[s["start"], s["end"], NEMOTRON[s["label"]]]
                 for s in ast.literal_eval(sp) if s["label"] in NEMOTRON]
        yield {"text": text, "spans": merge_spans(text, spans), "lang": "en", "src": "nemotron"}


def ai4(path, langs=("en", "pt")):
    keys = tuple(f'"language": "{l}"' for l in langs)
    with open(path) as f:
        for line in f:
            if not any(k in line for k in keys):
                continue
            d = json.loads(line)
            if d["language"] not in langs:
                continue
            text = d["source_text"]
            spans = [[m["start"], m["end"], AI4PRIVACY[m["label"]]]
                     for m in d["privacy_mask"] if m["label"] in AI4PRIVACY]
            yield {"text": text, "spans": merge_spans(text, spans), "lang": d["language"], "src": "ai4privacy"}


def write(name, rows):
    n = 0
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print(name, n, flush=True)


def main():
    write("train", (r for g in (nemotron(f"{RAW}/Nemotron-PII/data/train-00000-of-00001.parquet"),
                                 ai4(f"{RAW}/pii-masking-openpii-1.5m/data/train.jsonl")) for r in g))
    held = list(nemotron(f"{RAW}/Nemotron-PII/data/test-00000-of-00001.parquet"))
    held += list(ai4(f"{RAW}/pii-masking-openpii-1.5m/data/validation.jsonl"))
    rng.shuffle(held)
    write("dev", held[:5000])
    write("test", held[5000:])


if __name__ == "__main__":
    main()
