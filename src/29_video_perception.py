"""Perceive, don't predict: does VIDEO of an error's first seconds tell its cost?

Pre-registered (project notes, Nov 26) before running:
  target   log(1 + remaining cost) of errors still ongoing at w, remaining = cost_loose - w
  compare  the same model on
             pre  : video of [onset - 2 s, onset)      (what a predictor sees)
             during: video of [onset, onset + w)       (what a perceiver sees)
             both
  bounds   annotation pilot: perfect-perception rho 0.28 (w=1) / 0.25 (w=2),
           procedural pre-error context 0.15 / 0.07
  kill     if video-during rho < 0.15 at w = 1 s, report a negative.

Features: IMPACT v1.1 MViTv2 per-frame features (768-d), ego and top views.
Per window: mean, last frame, and last - first (change), per view.
Model: in-fold standardise -> PCA(32) -> ridge, and XGBoost on the same PCA
components. Leave-one-participant-out; every fitted step is inside the fold.
Metrics: Spearman rho with the target, AUPRC for "costly" (remaining - 1 > 2 s),
participant-bootstrap CI of rho(during) - rho(pre).

Data: data/external/impact_features/MViTv2.zip (untrusted, read with allow_pickle=False).
Outputs: data/processed/video_windows.npz, results/tables/video_perception.csv
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, TABLES, ROOT
from person_model import load_episodes

ZIP = ROOT / "data" / "external" / "impact_features" / "MViTv2.zip"
VIEWS = ("ego", "top")
WAITS = (1.0, 2.0)
PRE_S = 2.0
CACHE = PROCESSED / "video_windows.npz"


def pool(F, t0, t1, fps):
    i0, i1 = int(np.floor(t0 * fps)), int(np.ceil(t1 * fps))
    i0, i1 = max(i0, 0), min(i1, len(F))
    if i1 - i0 < 2:
        return None
    x = F[i0:i1]
    return np.concatenate([x.mean(0), x[-1], x[-1] - x[0]])


def build(d):
    al = pd.read_csv(PROCESSED / "et_alignment.csv").set_index("execution_id").video_duration_s
    z = zipfile.ZipFile(ZIP)
    names = set(z.namelist())
    wins = {k: np.full((len(d), 3 * 768 * len(VIEWS)), np.nan, np.float32)
            for k in ["pre"] + [f"during{w:g}" for w in WAITS]}
    for ex, g in d.groupby("execution_id"):
        feats = []
        for v in VIEWS:
            n = f"IMPACT-v1.1/features/MViTv2/{ex}_{v}.npy"
            if n not in names or ex not in al.index:
                feats = None; break
            F = np.load(io.BytesIO(z.read(n)), allow_pickle=False)
            feats.append((F, len(F) / al[ex]))
        if feats is None:
            continue
        for i, e in g.iterrows():
            spans = {"pre": (e.onset_s - PRE_S, e.onset_s)}
            spans.update({f"during{w:g}": (e.onset_s, e.onset_s + w) for w in WAITS})
            for k, (a, b) in spans.items():
                parts = [pool(F, a, b, fps) for F, fps in feats]
                if all(p is not None for p in parts):
                    wins[k][i] = np.concatenate(parts)
        print("loaded", ex, flush=True)
    np.savez_compressed(CACHE, **wins)
    return wins


def oof(X, y, g, kind):
    out = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if kind == "ridge":
            m = make_pipeline(StandardScaler(), PCA(32, random_state=0), Ridge(alpha=10.0))
        else:
            from xgboost import XGBRegressor
            m = make_pipeline(StandardScaler(), PCA(32, random_state=0),
                              XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                           subsample=0.8, colsample_bytree=0.8, random_state=0))
        m.fit(X[tr], y[tr]); out[te] = m.predict(X[te])
    return out


def main():
    d = load_episodes().reset_index(drop=True)
    wins = dict(np.load(CACHE)) if CACHE.exists() else build(d)
    rng = np.random.default_rng(0)
    rows = []
    for w in WAITS:
        D = wins[f"during{w:g}"]; P = wins["pre"]
        on = (d.anomaly_duration > w).to_numpy() & np.isfinite(D).all(1) & np.isfinite(P).all(1)
        rem = d.cost_loose.to_numpy()[on] - w
        y = np.log1p(rem); costly = (rem - 1 > 2).astype(int); g = d.participant_id.to_numpy()[on]
        sets = {"video pre": P[on], "video during": D[on], "video both": np.hstack([P[on], D[on]])}
        preds = {}
        for kind in ("ridge", "xgb"):
            for name, X in sets.items():
                p = oof(X, y, g, kind); preds[(kind, name)] = p
                rows.append(dict(wait_s=w, model=kind, features=name, n=int(on.sum()),
                                 rho=spearmanr(p, y)[0], auprc=average_precision_score(costly, p),
                                 base=costly.mean()))
                print(rows[-1], flush=True)
            # participant bootstrap of rho(during) - rho(pre)
            idx = pd.Series(np.arange(len(y))).groupby(g).indices; keys = np.array(list(idx))
            diff = []
            for _ in range(1000):
                s = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
                diff.append(spearmanr(preds[(kind, "video during")][s], y[s])[0]
                            - spearmanr(preds[(kind, "video pre")][s], y[s])[0])
            rows.append(dict(wait_s=w, model=kind, features="during - pre (rho)",
                             rho=np.mean(diff), lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5)))
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "video_perception.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
