"""Public API: PIIDetector.detect / redact."""
import os
from dataclasses import dataclass

import numpy as np

from . import rules
from .features import featurize
from .labels import LABELS, N_LABELS
from .model import TinyPIIModel

HF_REPO = "cnmoro/tinyzpii"
WEIGHTS = "weights.npz"


@dataclass
class Entity:
    start: int
    end: int
    label: str
    text: str
    score: float  # calibrated probability that this exact span and label are correct

    @property
    def confidence(self):
        """score as a percentage, e.g. 97.3"""
        return round(100.0 * self.score, 1)

    def to_dict(self):
        return {"start": self.start, "end": self.end, "label": self.label,
                "text": self.text, "confidence": self.confidence}


def _resolve_weights(path):
    if path and os.path.exists(path):
        return path
    env = os.environ.get("TINYZPII_WEIGHTS")
    if env and os.path.exists(env):
        return env
    local = os.path.join(os.path.dirname(__file__), WEIGHTS)
    if os.path.exists(local):
        return local
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("install huggingface_hub to fetch the weights, or pass weights=path") from e
    return hf_hub_download(repo_id=path or HF_REPO, filename=WEIGHTS)


_CTL = None


def _thread_cap():
    """Cap BLAS to one thread for the duration of a call. Each matmul here is
    small, and an OpenBLAS thread team per call costs ~8x on many-core CPUs.
    The controller is cached: discovering the BLAS libraries is the slow part."""
    global _CTL
    try:
        if _CTL is None:
            from threadpoolctl import ThreadpoolController
            _CTL = ThreadpoolController()
        return _CTL.limit(limits=1, user_api="blas")
    except ImportError:  # pragma: no cover
        import contextlib
        return contextlib.nullcontext()


_BRIDGE = set("-_.")  # not "'": possessives ("Austin's")
_KEEP_LEAD = set("+@#$(")


def _trim(text, sl, el, first, alnum, a, b, label):
    """Drop boundary punctuation pieces, keeping balanced brackets and leading
    "+", "@", "#" (phone numbers, handles)."""
    while a <= b and not alnum[b]:
        if first[b] == ")" and "(" in text[sl[a]:el[b]]:
            break
        if first[b] == "." and label == "ORG" and b > a:  # "Ltda.", "Inc."
            break
        b -= 1
    while a <= b and not alnum[a]:
        if first[a] == "-" and a < b and alnum[a + 1] and sl[a + 1] == el[a]:
            break  # negative coordinate
        if first[a] in _KEEP_LEAD and (first[a] != "(" or ")" in text[sl[a]:el[b]]):
            break
        a += 1
    return a, b


class PIIDetector:
    """Detect PII in English / Portuguese text.

    threshold  min probability that a piece is PII (lower = higher recall)
    labels     restrict output to these labels (default: all)
    use_rules  add checksum-validated regex hits (CPF, CNPJ, cards, IBAN, e-mail...)
    """

    def __init__(self, weights=None, threshold=0.5, labels=None, use_rules=True):
        self.model = TinyPIIModel.from_npz(_resolve_weights(weights))
        self.threshold = threshold
        self.labels = set(labels) if labels else None
        self.use_rules = use_rules

    def _calibrate(self, raw):
        cx, cy = self.model.calib
        if cx is None:
            return raw
        return float(np.interp(raw, cx, cy))

    # ------------------------------------------------------------------ core
    def _decode(self, text, f, probs, threshold):
        if len(probs) == 0:
            return []
        p_o = probs[:, 0]
        cls_p = probs[:, 1::2] + probs[:, 2::2]          # (T, N_LABELS)
        b_tot = probs[:, 1::2].sum(1)
        i_tot = probs[:, 2::2].sum(1)
        ent = np.flatnonzero((1.0 - p_o) >= threshold).tolist()
        starts, ends = f["starts"], f["ends"]
        glued = np.zeros(len(starts), dtype=bool)        # piece touches previous piece
        glued[1:] = starts[1:] == ends[:-1]
        T = len(starts)
        sl, el = starts.tolist(), ends.tolist()
        first = [text[i] for i in sl]
        alnum = np.fromiter((c.isalnum() for c in first), bool, T)
        bridge = np.fromiter((c in _BRIDGE for c in first), bool, T)
        groups = []
        for t in ent:
            if groups and groups[-1][1] == t - 1 and (glued[t] or i_tot[t] >= b_tot[t]):
                groups[-1][1] = t
            elif groups and groups[-1][1] == t - 2 and glued[t] and glued[t - 1] and bridge[t - 1]:
                groups[-1][1] = t  # bridge one glued joiner: "sk-live-9f8a", "1234567-8"
            else:
                groups.append([t, t])
        # a value never ends in the middle of a word: grow each span over glued
        # alphanumeric pieces ("123-45-6789", "Ana-Maria"), and over a glued
        # joiner only when an alphanumeric piece follows it
        for g in groups:
            while True:
                i = g[0]
                if i > 0 and glued[i] and alnum[i - 1]:
                    g[0] -= 1
                elif i > 1 and glued[i] and bridge[i - 1] and glued[i - 1] and alnum[i - 2]:
                    g[0] -= 2
                else:
                    break
            while True:
                i = g[1]
                if i + 1 < T and glued[i + 1] and alnum[i + 1]:
                    g[1] += 1
                elif i + 2 < T and glued[i + 1] and bridge[i + 1] and glued[i + 2] and alnum[i + 2]:
                    g[1] += 2
                else:
                    break
        merged = []
        for g in groups:
            if merged and g[0] <= merged[-1][1] + 1 and (g[0] <= merged[-1][1] or glued[g[0]]):
                merged[-1][1] = max(merged[-1][1], g[1])
            else:
                merged.append(g)
        ents = []
        for a, b in merged:
            k = int(cls_p[a:b + 1].sum(0).argmax())
            label = LABELS[k]
            if label not in ("SECRET", "URL"):  # these legitimately start/end with symbols
                a, b = _trim(text, sl, el, first, alnum, a, b, label)
                if a > b:
                    continue
            s, e = sl[a], el[b]
            raw = float(cls_p[a:b + 1, k].mean())
            ents.append(Entity(s, e, label, text[s:e], self._calibrate(raw)))
        return ents

    def _merge_rules(self, text, ents):
        hits = rules.find(text)
        if not hits:
            return ents
        # a model span of the same label that fully contains a rule hit is kept
        # (e.g. a whole cookie "auth_token=eyJ..."): it already redacts the value
        hits = [h for h in hits if not any(x.label == h[2] and x.start <= h[0] and h[1] <= x.end
                                           and (x.end - x.start) > (h[1] - h[0]) for x in ents)]
        keep = [x for x in ents if not any(x.start < e and s < x.end for s, e, _ in hits)]
        keep += [Entity(s, e, l, text[s:e], 0.99) for s, e, l in hits]  # checksum / format validated
        keep.sort(key=lambda x: x.start)
        return keep

    def detect(self, text, threshold=None):
        """-> list[Entity] sorted by start offset."""
        with _thread_cap():
            return self._detect(text, threshold)

    def _detect(self, text, threshold=None):
        th = self.threshold if threshold is None else threshold
        f = featurize(text)
        probs = self.model.forward(f)
        ents = self._decode(text, f, probs, th)
        if self.use_rules:
            ents = self._merge_rules(text, ents)
        if self.labels:
            ents = [x for x in ents if x.label in self.labels]
        return ents

    def detect_batch(self, texts, threshold=None):
        with _thread_cap():
            return [self._detect(t, threshold) for t in texts]

    def redact(self, text, style="label", threshold=None):
        """style: "label" -> [PERSON], "mask" -> ****, or a callable(Entity) -> str."""
        ents = self.detect(text, threshold)
        return self.apply(text, ents, style)

    @staticmethod
    def apply(text, ents, style="label"):
        """Replace the given entities in text (see redact)."""
        out, last = [], 0
        for x in ents:
            out.append(text[last:x.start])
            if callable(style):
                out.append(style(x))
            elif style == "mask":
                out.append("*" * (x.end - x.start))
            else:
                out.append(f"[{x.label}]")
            last = x.end
        out.append(text[last:])
        return "".join(out)


_default = None


def get_detector():
    global _default
    if _default is None:
        _default = PIIDetector()
    return _default


def detect(text, **kw):
    return get_detector().detect(text, **kw)


def redact(text, **kw):
    return get_detector().redact(text, **kw)


assert N_LABELS == len(LABELS)
