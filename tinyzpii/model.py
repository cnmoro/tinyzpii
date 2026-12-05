"""Piece-level tagger: hashed embeddings -> dilated residual convs -> BIO tags.

Trained in torch; inference is a pure numpy forward pass.

    e   = sum(E[ids]) + mean(E[trigrams])          (T, D)
    h   = relu(e @ Win + b)                         (T, H)
    h  += relu([h[t-d], h[t], h[t+d]] @ Wk + bk)    for d in DILATIONS
    out = h @ Wout + bout                           (T, N_TAGS)
"""
import numpy as np

from .features import N_SLOTS, VOCAB, schema_hash
from .labels import N_TAGS

EMB = 64
HIDDEN = 128
DILATIONS = (1, 2, 4, 8, 1, 2)


class TinyPIIModel:
    def __init__(self, w):
        if "E_q" in w:  # int8 rows with per-row scale
            self.E = w["E_q"].astype(np.float32) * w["E_s"].astype(np.float32)[:, None]
        else:
            self.E = np.asarray(w["E"], dtype=np.float32)
        self.Win = np.ascontiguousarray(w["Win"], dtype=np.float32)
        self.bin = np.asarray(w["bin"], dtype=np.float32)
        self.dil = [int(d) for d in w["dilations"]]
        self.blocks = [(np.ascontiguousarray(w[f"W{i}"], dtype=np.float32),
                        np.asarray(w[f"b{i}"], dtype=np.float32)) for i in range(len(self.dil))]
        self.Wout = np.ascontiguousarray(w["Wout"], dtype=np.float32)
        self.bout = np.asarray(w["bout"], dtype=np.float32)
        # isotonic calibration of span confidence (raw score -> P(correct))
        self.calib = (w["calib_x"], w["calib_y"]) if "calib_x" in w else (None, None)

    @classmethod
    def from_npz(cls, path):
        with np.load(path) as w:
            d = {k: w[k] for k in w.files}
        if "schema" in d and str(d["schema"]) != schema_hash():
            raise ValueError("weights were trained with a different feature schema")
        return cls(d)

    def embed(self, f):
        T = len(f["starts"])
        e = self.E[f["ids"]].sum(1)
        if len(f["tri_ids"]):
            tri = np.add.reduceat(self.E[f["tri_ids"]], f["tri_off"], axis=0)
            n = np.diff(np.append(f["tri_off"], len(f["tri_ids"]))).astype(np.float32)
            e += tri / n[:, None]
        return e.reshape(T, -1)

    def forward(self, f):
        """f: featurize() output -> (T, N_TAGS) probabilities."""
        T = len(f["starts"])
        if T == 0:
            return np.zeros((0, self.Wout.shape[1]), dtype=np.float32)
        h = np.maximum(self.embed(f) @ self.Win + self.bin, 0.0)
        H = h.shape[1]
        for d, (W, b) in zip(self.dil, self.blocks):
            p = np.zeros((T + 2 * d, H), dtype=np.float32)
            p[d:d + T] = h
            x = np.concatenate([p[:T], h, p[2 * d:]], axis=1)
            h = h + np.maximum(x @ W + b, 0.0)
        z = h @ self.Wout + self.bout
        z -= z.max(1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(1, keepdims=True)
        return z


def torch_model(emb=EMB, hidden=HIDDEN, dilations=DILATIONS, dropout=0.1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.E = nn.Embedding(VOCAB, emb)
            nn.init.normal_(self.E.weight, std=0.05)
            self.inp = nn.Linear(emb, hidden)
            self.dil = list(dilations)
            self.convs = nn.ModuleList(nn.Conv1d(hidden, hidden, 3, dilation=d, padding=d)
                                       for d in dilations)
            self.out = nn.Linear(hidden, N_TAGS)
            self.drop = nn.Dropout(dropout)

        def forward(self, ids, tri_ids, tri_off):
            # ids (B,T,S); tri_ids/tri_off: flat trigram bags for the B*T pieces
            B, T, _ = ids.shape
            e = self.E(ids).sum(2)
            te = F.embedding_bag(tri_ids, self.E.weight, tri_off, mode="mean")
            e = e + te.view(B, T, -1)
            h = F.relu(self.inp(self.drop(e)))
            h = h.transpose(1, 2)
            for c in self.convs:
                h = h + F.relu(c(self.drop(h)))
            return self.out(h.transpose(1, 2))

    return Net()


def export(net, path, extra=None):
    w = {"E": net.E.weight.detach().cpu().numpy().astype(np.float16),
         "Win": net.inp.weight.detach().cpu().numpy().T,
         "bin": net.inp.bias.detach().cpu().numpy(),
         "dilations": np.array(net.dil),
         "Wout": net.out.weight.detach().cpu().numpy().T,
         "bout": net.out.bias.detach().cpu().numpy(),
         "schema": np.array(schema_hash())}
    for i, c in enumerate(net.convs):
        k = c.weight.detach().cpu().numpy()  # (out, in, 3): taps t-d, t, t+d
        w[f"W{i}"] = np.concatenate([k[:, :, 0].T, k[:, :, 1].T, k[:, :, 2].T], axis=0)
        w[f"b{i}"] = c.bias.detach().cpu().numpy()
    if extra:
        w.update(extra)
    np.savez_compressed(path, **w)
