"""Quantize the embedding table to int8 (per-row absmax scale).

python scripts/quantize.py in.npz out.npz
"""
import sys
import numpy as np

w = dict(np.load(sys.argv[1]))
E = w.pop("E").astype(np.float32)
s = np.abs(E).max(1) / 127.0
s[s == 0] = 1.0
w["E_q"] = np.round(E / s[:, None]).astype(np.int8)
w["E_s"] = s.astype(np.float16)
np.savez_compressed(sys.argv[2], **w)
