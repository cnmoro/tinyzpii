"""Span <-> piece tag conversion."""
import numpy as np

from .labels import LABEL2ID


def spans_to_tags(starts, ends, spans):
    tags = np.zeros(len(starts), dtype=np.int64)
    for s, e, l in spans:
        i = np.searchsorted(ends, s, side="right")   # first piece ending after s
        j = np.searchsorted(starts, e, side="left")  # first piece starting at/after e
        if i >= j:
            continue
        k = LABEL2ID[l]
        tags[i] = 1 + 2 * k
        tags[i + 1:j] = 2 + 2 * k
    return tags
