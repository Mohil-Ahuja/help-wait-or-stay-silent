"""Fine-tune a video model to tell, from a clip, how much an error will still cost.

Pre-registered: condition d1 (first 1 s of the error) must reach Spearman rho >= 0.15
with log(1 + remaining cost) under leave-one-participant-out, and beat condition
pre (2 s before onset) on the same errors. d2 (first 2 s) is secondary.

Samples: errors still ongoing at w (w = 1 for pre and d1, w = 2 for d2).
Target: log1p(cost_loose - w), standardised on the training fold.
Model: torchvision mvit_v2_s (Kinetics-400), new regression head, bf16 autocast,
AdamW (backbone 3e-5, head 1e-3), cosine schedule, Huber loss, light augmentation
(random resized crop 0.8-1.0, brightness/contrast jitter; no flips: handedness matters).
Usage: python finetune.py <clips.npz> <episodes.csv> <condition> <out.csv> [seed] [epochs]
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights

COND_W = {"pre": 1.0, "d1": 1.0, "d2": 2.0}
MEAN = torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1)


def to_tensor(x, train, dev):
    x = torch.from_numpy(x).to(dev).permute(0, 4, 1, 2, 3).float() / 255.0  # B C T H W
    if train:
        B, C, T, H, W = x.shape
        s = np.random.uniform(0.8, 1.0)
        h, w = int(H * s), int(W * s)
        i, j = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
        x = x[..., i:i + h, j:j + w].reshape(B, C * T, h, w)
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False).reshape(B, C, T, H, W)
        x = (x - 0.5) * np.random.uniform(0.85, 1.15) + 0.5 + np.random.uniform(-0.08, 0.08)
        x = x.clamp(0, 1)
    return (x - MEAN.to(dev)) / STD.to(dev)


def make_model(dev):
    m = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1)
    m.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(768, 1))
    return m.to(dev)


def train_fold(X, y, tr, te, dev, epochs, bs=8):
    m = make_model(dev)
    head = list(m.head.parameters())
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in hid], "lr": 3e-5},
                             {"params": head, "lr": 1e-3}], weight_decay=0.05)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-5, 1e-3], total_steps=steps, pct_start=0.1)
    mu, sd = y[tr].mean(), y[tr].std()
    yt = torch.tensor((y - mu) / sd, dtype=torch.float32, device=dev)
    for ep in range(epochs):
        m.train()
        for b in np.array_split(np.random.permutation(tr), int(np.ceil(len(tr) / bs))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = m(to_tensor(X[b], True, dev)).squeeze(1).float()
            loss = F.huber_loss(p, yt[b], delta=1.0)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
    m.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in np.array_split(te, max(1, int(np.ceil(len(te) / 16)))):
            out.append(m(to_tensor(X[b], False, dev)).squeeze(1).float().cpu().numpy())
    return np.concatenate(out) * sd + mu


def main():
    clips, epi, cond, out = sys.argv[1:5]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    epochs = int(sys.argv[6]) if len(sys.argv) > 6 else 6
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda"
    d = pd.read_csv(epi)
    z = np.load(clips, mmap_mode="r")
    w = COND_W[cond]
    sel = (d.anomaly_duration.to_numpy() > w) & z["ok_pre"] & z[f"ok_{'d1' if w == 1 else 'd2'}"]
    if w == 1:
        sel &= z["ok_d1"]
    idx = np.where(sel)[0]
    X = np.ascontiguousarray(z[cond][idx])
    y = np.log1p(d.cost_loose.to_numpy()[idx] - w)
    g = d.participant_id.to_numpy()[idx]
    pred = np.zeros(len(idx))
    t0 = time.time()
    for p in np.unique(g):
        tr, te = np.where(g != p)[0], np.where(g == p)[0]
        pred[te] = train_fold(X, y, tr, te, dev, epochs)
        print(f"{cond} fold {p}: n_te {len(te)}  rho_so_far {spearmanr(pred[g <= p], y[g <= p])[0]:.3f}  "
              f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame({"idx": d.idx.to_numpy()[idx], "participant_id": g, "y": y, "pred": pred,
                  "cond": cond, "seed": seed}).to_csv(out, index=False)
    print(f"FINAL {cond} seed {seed}: n {len(idx)} rho {spearmanr(pred, y)[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
