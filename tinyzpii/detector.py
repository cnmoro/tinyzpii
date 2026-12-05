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
    score: float

    def to_dict(self):
        return {"start": self.start, "end": self.end, "label": self.label,
                "text": self.text, "score": round(self.score, 4)}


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
        groups = []
        for t in ent:
            if groups and groups[-1][1] == t - 1 and (glued[t] or i_tot[t] >= b_tot[t]):
                groups[-1][1] = t
            elif groups and groups[-1][1] == t - 2 and glued[t] and glued[t - 1]:
                groups[-1][1] = t  # bridge one glued symbol: "sk-live-9f8a", "1234567-8"
            else:
                groups.append([t, t])
        # grow each span over glued pieces that are weakly PII or alphanumeric:
        # a value never ends in the middle of a word ("123-45-6789", "Ana-Maria")
        alnum = np.fromiter((text[i].isalnum() for i in starts.tolist()), bool, len(starts))
        weak = ((1.0 - p_o) >= min(threshold, 0.15)) | alnum
        T = len(starts)
        for g in groups:
            while g[0] > 0 and glued[g[0]] and weak[g[0] - 1]:
                g[0] -= 1
            while g[1] + 1 < T and glued[g[1] + 1] and weak[g[1] + 1]:
                g[1] += 1
        merged = []
        for g in groups:
            if merged and g[0] <= merged[-1][1] + 1 and glued[g[0]]:
                merged[-1][1] = max(merged[-1][1], g[1])
            elif merged and g[0] <= merged[-1][1]:
                g[0] = merged[-1][1] + 1
                if g[0] <= g[1]:
                    merged.append(g)
            else:
                merged.append(g)
        ents = []
        sl, el = starts.tolist(), ends.tolist()
        for a, b in merged:
            k = int(cls_p[a:b + 1].sum(0).argmax())
            s, e = sl[a], el[b]
            ents.append(Entity(s, e, LABELS[k], text[s:e], float((1.0 - p_o[a:b + 1]).mean())))
        return ents

    def _merge_rules(self, text, ents):
        hits = rules.find(text)
        if not hits:
            return ents
        keep = [x for x in ents if not any(x.start < e and s < x.end for s, e, _ in hits)]
        keep += [Entity(s, e, l, text[s:e], 1.0) for s, e, l in hits]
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
