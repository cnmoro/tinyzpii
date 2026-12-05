"""Tokenizer-free featurization.

Text is split into *pieces*: maximal runs of word characters, or single
non-space symbols. Every PII span in practice starts and ends on piece
boundaries, and there are ~4.5x fewer pieces than characters, so the network
runs over pieces. Each piece is described only by hashed features (no vocab):

    word     lower-cased piece
    shape    case/digit pattern ("Xxxx", "ddd.ddd")
    prefix   first 3 chars,  suffix  last 3 chars
    misc     whitespace gap before the piece x length bucket
    trigrams bag of character trigrams inside the piece (handles OOV names,
             accents, typos)

All ids index one concatenated embedding table, so inference is one gather.
"""
import hashlib
import re
import zlib

import numpy as np

PIECE_RE = re.compile(r"[^\W_]+|\S")

# bucket sizes of each hashed feature (order matters: defines table offsets)
SIZES = {
    "word": 1 << 16,
    "shape": 1 << 12,
    "prefix": 1 << 13,
    "suffix": 1 << 13,
    "misc": 64,
    "tri": 1 << 15,
}
N_SLOTS = 5  # word, shape, prefix, suffix, misc (trigrams are a separate bag)
OFFSETS = {}
_o = 0
for _k, _v in SIZES.items():
    OFFSETS[_k] = _o
    _o += _v
VOCAB = _o

_LEN_BUCKETS = np.array([0, 1, 2, 3, 4, 6, 9, 13, 20])  # -> 0..8 (9 buckets)


class _ShapeTable(dict):
    def __missing__(self, o):
        c = chr(o)
        v = "X" if c.isupper() else "x" if c.isalpha() else "d" if c.isdigit() else c
        self[o] = v
        return v


_SHAPE = _ShapeTable()


def _h(s, size):
    return zlib.crc32(s.encode("utf-8", "surrogatepass")) % size


def shape_of(p):
    s = p.translate(_SHAPE)
    if len(s) > 12:
        s = s[:6] + "~" + s[-4:]
    return s


def _gap_type(g):
    if not g:
        return 0
    if "\n" in g:
        return 3 if g.count("\n") > 1 else 2
    if "\t" in g:
        return 4
    return 1 if len(g) == 1 else 5


def pieces(text):
    """-> (starts, ends) int arrays of piece char offsets."""
    sp = [(m.start(), m.end()) for m in PIECE_RE.finditer(text)]
    if not sp:
        z = np.zeros(0, dtype=np.int64)
        return z, z
    a = np.array(sp, dtype=np.int64)
    return a[:, 0], a[:, 1]


def featurize(text):
    """Returns dict with:
       starts, ends : (T,) piece char offsets
       ids          : (T, N_SLOTS) int64 global embedding ids
       tri_ids      : (M,) int64 global trigram embedding ids
       tri_off      : (T,) offsets of each piece's trigrams into tri_ids
    """
    starts, ends = pieces(text)
    T = len(starts)
    ids = np.empty((T, N_SLOTS), dtype=np.int64)
    if T == 0:
        return {"starts": starts, "ends": ends, "ids": ids,
                "tri_ids": np.zeros(0, dtype=np.int64), "tri_off": np.zeros(0, dtype=np.int64)}
    sl = starts.tolist()
    el = ends.tolist()
    ps = [text[s:e] for s, e in zip(sl, el)]
    W, S, P, X = SIZES["word"], SIZES["shape"], SIZES["prefix"], SIZES["suffix"]
    lows = [p.lower() for p in ps]
    ids[:, 0] = [_h(p, W) for p in lows]
    ids[:, 1] = [_h(shape_of(p), S) for p in ps]
    ids[:, 2] = [_h(p[:3], P) for p in lows]
    ids[:, 3] = [_h(p[-3:], X) for p in lows]
    prev_end = [0] + el[:-1]
    gaps = [_gap_type(text[a:b]) for a, b in zip(prev_end, sl)]
    lens = ends - starts
    lb = np.searchsorted(_LEN_BUCKETS, np.minimum(lens, 20), side="right") - 1
    ids[:, 4] = np.asarray(gaps) * 9 + lb
    ids += np.array([OFFSETS["word"], OFFSETS["shape"], OFFSETS["prefix"],
                     OFFSETS["suffix"], OFFSETS["misc"]], dtype=np.int64)

    # character trigrams inside each piece, with boundary sentinels, vectorized
    o = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32).astype(np.int64)
    # lower-case ASCII letters so the trigram bag is case-insensitive-ish
    o = np.where((o >= 65) & (o <= 90), o + 32, o)
    pid = np.full(len(o) + 2, -1, dtype=np.int64)
    owner = np.repeat(np.arange(T), lens)
    pos = _ranges(starts, lens)
    pid[pos + 1] = owner
    op = np.zeros(len(o) + 2, dtype=np.int64)
    op[1:-1] = o
    prv = np.where(pid[pos] == owner, op[pos], 1)          # pid[pos] is char pos-1
    nxt = np.where(pid[pos + 2] == owner, op[pos + 2], 2)
    cur = op[pos + 1]
    tri = (prv * 1000003 + cur * 10007 + nxt) * 2654435761
    tri_ids = (tri % SIZES["tri"]) + OFFSETS["tri"]
    tri_off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    return {"starts": starts, "ends": ends, "ids": ids, "tri_ids": tri_ids, "tri_off": tri_off}


def _ranges(starts, lens):
    tot = int(lens.sum())
    rep_start = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    return np.arange(tot) + rep_start


def schema_hash():
    src = repr(SIZES) + PIECE_RE.pattern + repr(_LEN_BUCKETS.tolist()) + "v1"
    return hashlib.sha1(src.encode()).hexdigest()[:12]
