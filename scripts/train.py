"""Train the piece tagger on GPU, export numpy weights.

python scripts/train.py --steps 60000 --out tinyzpii_weights.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyzpii.labels import LABELS, N_TAGS  # noqa: E402
from tinyzpii.model import export, torch_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", default=["data/feat/train.npz"])
ap.add_argument("--weights", nargs="+", type=float, default=None, help="sampling weight per train file")
ap.add_argument("--dev", default="data/feat/dev.npz")
ap.add_argument("--steps", type=int, default=60000)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--win", type=int, default=256)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--emb", type=int, default=64)
ap.add_argument("--dil", default="1,2,4,8,1,2")
ap.add_argument("--pt_boost", type=float, default=3.0, help="oversample portuguese docs")
ap.add_argument("--out", default="data/weights.npz")
ap.add_argument("--init", default=None)
args = ap.parse_args()
dev = torch.device("cuda")


class Packed:
    def __init__(self, path):
        z = np.load(path)
        self.ids = torch.from_numpy(z["ids"].astype(np.int64)).to(dev)
        self.tri = torch.from_numpy(z["tri"].astype(np.int64)).to(dev)
        self.ntri = torch.from_numpy(z["ntri"].astype(np.int64)).to(dev)
        self.tri_start = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), self.ntri.cumsum(0)])
        self.tags = torch.from_numpy(z["tags"].astype(np.int64)).to(dev)
        self.doc_off = torch.from_numpy(z["doc_off"]).to(dev)
        self.ndocs = len(z["doc_off"]) - 1
        w = np.where(z["pt"], args.pt_boost, 1.0)
        self.p = torch.from_numpy(w / w.sum()).float().to(dev)

    def batch(self, bs, win, docs=None):
        if docs is None:
            docs = torch.multinomial(self.p, bs, replacement=True)
        a, b = self.doc_off[docs], self.doc_off[docs + 1]
        n = b - a
        st = a + (torch.rand(len(docs), device=dev) * (n - win).clamp(min=0).float()).long()
        L = int(min(win, n.max().item()))
        ar = torch.arange(L, device=dev)
        P = st[:, None] + ar[None]
        mask = ar[None] < n.clamp(max=win)[:, None]
        P = torch.where(mask, P, torch.zeros_like(P))
        ids = self.ids[P]
        tags = torch.where(mask, self.tags[P], torch.full_like(P, -100))
        cnt = torch.where(mask, self.ntri[P], torch.zeros_like(P)).flatten()
        off = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), cnt.cumsum(0)[:-1]])
        base = self.tri_start[P.flatten()]
        idx = torch.repeat_interleave(base - off, cnt) + torch.arange(int(cnt.sum()), device=dev)
        return ids, self.tri[idx], off, tags


trains = [Packed(p) for p in args.train]
tw = np.array(args.weights or [1.0] * len(trains)); tw = tw / tw.sum()
devset = Packed(args.dev)
net = torch_model(args.emb, args.hidden, [int(x) for x in args.dil.split(",")]).to(dev)
if args.init:
    net.load_state_dict(torch.load(args.init))
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
print("params", sum(p.numel() for p in net.parameters()))


def evaluate():
    net.eval()
    tp = fp = fn = 0
    per = np.zeros((len(LABELS), 3))
    with torch.no_grad():
        for i in range(0, devset.ndocs, 64):
            docs = torch.arange(i, min(i + 64, devset.ndocs), device=dev)
            ids, tri, off, tags = devset.batch(len(docs), 4096, docs)
            pred = net(ids, tri, off).argmax(-1)
            m = tags >= 0
            g, p = tags[m], pred[m]
            # piece-level, label-only (B/I collapsed) F1 over entity pieces
            gl, pl = (g + 1) // 2, (p + 1) // 2
            for k in range(len(LABELS)):
                per[k, 0] += ((gl == k + 1) & (pl == k + 1)).sum().item()
                per[k, 1] += ((gl != k + 1) & (pl == k + 1)).sum().item()
                per[k, 2] += ((gl == k + 1) & (pl != k + 1)).sum().item()
    net.train()
    tp, fp, fn = per.sum(0)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    pf = 2 * per[:, 0] / np.maximum(1, 2 * per[:, 0] + per[:, 1] + per[:, 2])
    return f1, dict(zip(LABELS, pf.round(3)))


t0 = time.time()
for step in range(1, args.steps + 1):
    src = trains[np.random.choice(len(trains), p=tw)]
    ids, tri, off, tags = src.batch(args.bs, args.win)
    logits = net(ids, tri, off)
    loss = F.cross_entropy(logits.reshape(-1, N_TAGS), tags.reshape(-1), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 500 == 0:
        print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    if step % 5000 == 0 or step == args.steps:
        f1, per = evaluate()
        print(f"  dev piece-F1 {f1:.4f}", per, flush=True)
        torch.save(net.state_dict(), args.out + ".pt")
        export(net, args.out)
print("saved", args.out)
