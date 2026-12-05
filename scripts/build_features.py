"""Featurize unified jsonl -> packed npz (pieces concatenated, doc offsets)."""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyzpii.features import featurize
from tinyzpii.align import spans_to_tags


def work(line):
    d = json.loads(line)
    f = featurize(d["text"])
    return f["ids"].astype(np.int32), f["tri_ids"].astype(np.int32), \
        (f["ends"] - f["starts"]).astype(np.int32), \
        spans_to_tags(f["starts"], f["ends"], d["spans"]).astype(np.int8), d["lang"] == "pt"


def main(inp, out):
    with open(inp) as fh, Pool(15) as pool:
        res = pool.map(work, fh, chunksize=256)
    ids = np.concatenate([r[0] for r in res]); tri = np.concatenate([r[1] for r in res])
    ntri = np.concatenate([r[2] for r in res]); tags = np.concatenate([r[3] for r in res])
    doc_off = np.concatenate([[0], np.cumsum([len(r[0]) for r in res])])
    np.savez(out, ids=ids, tri=tri, ntri=ntri, tags=tags, doc_off=doc_off,
             pt=np.array([r[4] for r in res]))
    print(out, len(res), "docs", len(ids), "pieces", len(tri), "trigrams")


if __name__ == "__main__":
    main(*sys.argv[1:])
