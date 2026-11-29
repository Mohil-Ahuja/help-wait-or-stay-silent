"""Can video replace or add to the action labels for predicting 'will the person fix this mistake alone'?

Written before any video feature was looked at (Nov 28).  Features: hpc/holo_feats.py (frozen CLIP ViT-B/16 per
frame, frozen MViT-v2-S clip embedding) for every HoloAssist mistake; windows 'pre' = 2 s before onset (known when the
mistake starts) and 'd1' = first second (a gate deciding 1 s in).
Evaluation: 'drop' removed (the easy case), leave-task-out (GroupKFold 5 by task) = the weak spot; also
leave-session-out.  In-fold StandardScaler + PCA(64) per video block -> logistic (C 0.3).  Session-cluster
bootstrap (1,000) for AUROC and differences.  Mistakes whose video could not be decoded are dropped from ALL models.
Models: labels (onset: verb, noun, time in session, # earlier mistakes) · video pre · video d1 · labels + video pre ·
labels + video d1 · labels + history (43) · labels + history + video pre.
Note: pooled out-of-fold AUROC across task folds is biased below 0.5 for a no-skill model (fold base rates differ;
random features gave 0.39 in a dry run), so the per-fold mean AUROC is reported too.  Pass bars use pooled differences.
Pass bars (unseen tasks, no drop):
  P1 'no recogniser needed': video-pre alone >= labels alone (difference CI includes or exceeds 0, point >= -0.01).
  P2 'video adds':           labels + video-pre > labels, difference CI above 0.
  P3 'first second helps':   labels + video-d1 > labels + video-pre, CI above 0 (secondary).
If P1 and P2 both fail, the video route is reported as a negative.
Run with python -I from the project folder:  python -I src/44_video_selffix.py results/holo_feats.npz"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
sys.path.insert(0, str(Path(__file__).parent))
from config import TABLES

ROOT = Path(__file__).resolve().parents[1]
F = np.load(sys.argv[1])
M = pd.read_csv(ROOT / "hpc" / "holo_mistakes.csv").set_index("rid").sort_index()
M = M[M.kind.isin(["self", "instructor"])]          # the csv also holds sampled correct actions (used by 45)
M["y"] = (M.kind == "self").astype(int)
M["t_in"] = np.log1p(M.start); M["k_prev"] = M.groupby("video").cumcount()
psr = np.full(len(M), 0.5); nd = np.zeros(len(M)); last = np.full(len(M), 0.5)
for _, g in M.reset_index().groupby("video"):
    st, en, yy, ix = g.start.values, g.end.values, g.y.values, g.rid.values
    for j in range(len(g)):
        done = np.flatnonzero(en[:j] < st[j])
        psr[ix[j]] = (yy[done].sum() + 1) / (len(done) + 2); nd[ix[j]] = len(done)
        if len(done): last[ix[j]] = yy[done[-1]]
M["prev_self"], M["n_done"], M["last_self"] = psr, np.log1p(nd), last

order = np.argsort(F["rid"]); order = order[np.isin(F["rid"][order], M.index.values)]
rid = F["rid"][order]; ok = F["ok"][order]
clip = F["clip"][order].astype(np.float32)
V = {"pre": np.hstack([clip[:, :16].mean(1), clip[:, 12:16].mean(1) - clip[:, :4].mean(1), F["mvit_pre"][order]]),
     "d1": np.hstack([clip[:, 16:].mean(1), clip[:, 16:].mean(1) - clip[:, 12:16].mean(1), F["mvit_d1"][order]])}
print("decoded ok: %d / %d" % (ok.sum(), len(ok)))
keep = ok & (M.loc[rid, "verb"].values != "drop")
D = M.loc[rid[keep]].reset_index()
VB = {k: v[keep] for k, v in V.items()}
LAB, HIS = ["verb", "noun", "t_in", "k_prev"], ["prev_self", "n_done", "last_self"]
MODELS = {"labels": (LAB, []), "video pre": ([], ["pre"]), "video d1": ([], ["d1"]),
          "labels + video pre": (LAB, ["pre"]), "labels + video d1": (LAB, ["d1"]),
          "labels + history": (LAB + HIS, []), "labels + history + video pre": (LAB + HIS, ["pre"])}


def oof(cols, vids, groups):
    cat = [c for c in cols if c in ("verb", "noun")]; num = [c for c in cols if c not in cat]
    p = np.zeros(len(D)); fold = np.zeros(len(D), int)
    for f, (a, b) in enumerate(GroupKFold(n_splits=5).split(D, D.y, groups)):
        fold[b] = f
        parts_tr, parts_te = [], []
        if cols:
            ct = ColumnTransformer(([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat)] if cat else [])
                                   + ([("n", StandardScaler(), num)] if num else []), sparse_threshold=0)
            parts_tr.append(ct.fit_transform(D.iloc[a][cols])); parts_te.append(ct.transform(D.iloc[b][cols]))
        for k in vids:
            pp = make_pipeline(StandardScaler(), PCA(64, random_state=0), StandardScaler())
            parts_tr.append(pp.fit_transform(VB[k][a])); parts_te.append(pp.transform(VB[k][b]))
        lr = LogisticRegression(C=0.3, max_iter=5000).fit(np.hstack(parts_tr), D.y.values[a])
        p[b] = lr.predict_proba(np.hstack(parts_te))[:, 1]
    return p, fold


rows = []
y = D.y.values; vid = D.video.values
u, inv = np.unique(vid, return_inverse=True); idx_by = [np.flatnonzero(inv == i) for i in range(len(u))]
rg = np.random.default_rng(44); BS = [np.concatenate([idx_by[i] for i in rg.integers(0, len(u), len(u))]) for _ in range(1000)]
for split, groups in (("unseen tasks", D.task), ("unseen sessions", D.video)):
    P = {}; FD = None
    for k, (c, v) in MODELS.items():
        P[k], FD = oof(c, v, groups)
    B = {k: np.array([roc_auc_score(y[ix], P[k][ix]) for ix in BS]) for k in P}
    for k in P:
        fm = np.mean([roc_auc_score(y[FD == f], P[k][FD == f]) for f in range(5)])
        rows.append(dict(split=split, model=k, n=len(D), auroc=roc_auc_score(y, P[k]), auroc_fold_mean=fm,
                         lo=np.percentile(B[k], 2.5), hi=np.percentile(B[k], 97.5)))
    for a_, b_ in (("video pre", "labels"), ("labels + video pre", "labels"), ("labels + video d1", "labels + video pre"),
                   ("labels + history + video pre", "labels + history")):
        d = B[a_] - B[b_]
        rows.append(dict(split=split, model=f"DIFF {a_} - {b_}", n=len(D), auroc=np.mean(d),
                         lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    pd.DataFrame({"rid": D.rid, **{k: v for k, v in P.items()}}).to_csv(TABLES / f"video_selffix_oof_{split.replace(' ', '_')}.csv", index=False)

R = pd.DataFrame(rows); R.to_csv(TABLES / "video_selffix.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
t = R[R.split == "unseen tasks"].set_index("model")
p1 = t.loc["DIFF video pre - labels"]; p2 = t.loc["DIFF labels + video pre - labels"]; p3 = t.loc["DIFF labels + video d1 - labels + video pre"]
print("\nP1 video alone >= labels: %+.3f (%.3f to %.3f) -> %s" % (p1.auroc, p1.lo, p1.hi, "PASS" if p1.hi >= 0 and p1.auroc >= -0.01 else "FAIL"))
print("P2 video adds to labels: %+.3f (%.3f to %.3f) -> %s" % (p2.auroc, p2.lo, p2.hi, "PASS" if p2.lo > 0 else "FAIL"))
print("P3 first second adds:    %+.3f (%.3f to %.3f) -> %s" % (p3.auroc, p3.lo, p3.hi, "PASS" if p3.lo > 0 else "FAIL"))
