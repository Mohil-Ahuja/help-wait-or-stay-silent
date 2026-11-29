"""End-to-end from video: can the gate work without human annotations of the action?

Written before any video feature was looked at (Nov 28).  Features from hpc/holo_feats.py for every HoloAssist
mistake plus one sampled correct action per mistake (same session).  Window 'd1' = first second of the action (a
gate deciding 1 s in); 'pre' = 2 s before.  Frozen CLIP + MViT, in-fold StandardScaler + PCA(128) -> logistic.
Folds: GroupKFold(5) by session.  Session-cluster bootstrap CIs.
  A  Mistake detection: mistake vs correct action from video (d1 + pre).  AUROC, and precision at recall 0.5
     re-weighted to the real mistake rate (7,113 of 126,926 actions in these sessions = 5.6%).
     Bar: AUROC CI above 0.5.  (Detection is reported, not fed into C: C keeps detection given, as before.)
  B  Action recognition: verb (and noun) of the action from d1 video, trained on all actions in other sessions.
     Top-1 accuracy vs the majority class.  Bar: above majority with CI.
  C  Gate on recognised labels: the onset-only gate (verb, noun, time in session, # earlier mistakes) trained and
     applied with the out-of-fold PREDICTED verb/noun instead of the annotated ones.  Written to
     results/tables/p_recognised.csv (rid, p_session) for 40_selfaware_metric.py (PEXT=...).
     Bar (checked in 40's output): gate - random SAS CI > 0 on the main run, and in >= 30 / 38 runs.
Run with python -I from the project folder:  python -I src/45_video_pipeline.py results/holo_feats.npz"""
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
A = pd.read_csv(ROOT / "hpc" / "holo_mistakes.csv").set_index("rid").sort_index()
order = np.argsort(F["rid"]); rid = F["rid"][order]; ok = F["ok"][order]
clip = F["clip"][order].astype(np.float32)
X_d1 = np.hstack([clip[:, 16:].mean(1), clip[:, 16:].mean(1) - clip[:, 12:16].mean(1), F["mvit_d1"][order]])
X_pre = np.hstack([clip[:, :16].mean(1), F["mvit_pre"][order]])
D = A.loc[rid].reset_index().assign(ok=ok)
D["is_mistake"] = D.kind.isin(["self", "instructor"]).astype(int)
keep = D.ok.values
D, X_d1, X_pre = D[keep].reset_index(drop=True), X_d1[keep], X_pre[keep]
print("usable clips: %d (mistakes %d, correct %d)" % (len(D), D.is_mistake.sum(), (1 - D.is_mistake).sum()))
folds = list(GroupKFold(n_splits=5).split(D, groups=D.video))
vid = D.video.values; u, inv = np.unique(vid, return_inverse=True); idx_by = [np.flatnonzero(inv == i) for i in range(len(u))]
rg = np.random.default_rng(45); BS = [np.concatenate([idx_by[i] for i in rg.integers(0, len(u), len(u))]) for _ in range(500)]
rows = []


def pca_lr(Xtr, ytr, Xte, C=0.3, k=128, multi=False):
    pp = make_pipeline(StandardScaler(), PCA(k, random_state=0), StandardScaler())
    lr = LogisticRegression(C=C, max_iter=3000)
    lr.fit(pp.fit_transform(Xtr), ytr)
    P = lr.predict_proba(pp.transform(Xte))
    return (lr.classes_, P) if multi else P[:, 1]


# ---- A: mistake detection
X = np.hstack([X_d1, X_pre]); y = D.is_mistake.values; p = np.zeros(len(D))
for a, b in folds:
    p[b] = pca_lr(X[a], y[a], X[b])
auc = roc_auc_score(y, p); B = [roc_auc_score(y[ix], p[ix]) for ix in BS]
prev = 7113 / 126926
thr = np.quantile(p[y == 1], 0.5)                       # recall 0.5
tpr = (p[y == 1] >= thr).mean(); fpr = (p[y == 0] >= thr).mean()
prec = tpr * prev / (tpr * prev + fpr * (1 - prev))
rows.append(dict(stage="A detection", metric="AUROC (mistake vs correct, unseen sessions)", value=auc, lo=np.percentile(B, 2.5), hi=np.percentile(B, 97.5)))
rows.append(dict(stage="A detection", metric="precision at recall 0.5, real 5.6% mistake rate", value=prec, lo=np.nan, hi=np.nan))
rows.append(dict(stage="A detection", metric="false alarms per true mistake at recall 0.5", value=fpr * (1 - prev) / (tpr * prev), lo=np.nan, hi=np.nan))

# ---- B: action recognition (all clips, mistakes and correct)
pred = {}
for col in ("verb", "noun"):
    lab = D[col].astype(str).values
    cnt = pd.Series(lab).value_counts(); keepc = cnt[cnt >= 10].index
    lab2 = np.where(np.isin(lab, keepc), lab, "other")
    out = np.empty(len(D), object)
    for a, b in folds:
        cls, P = pca_lr(X_d1[a], lab2[a], X_d1[b], C=0.1, multi=True)
        out[b] = cls[P.argmax(1)]
    pred[col] = out
    acc = (out == lab2); maj = (lab2 == pd.Series(lab2).value_counts().index[0])
    Ba = [acc[ix].mean() for ix in BS]; Bm = [maj[ix].mean() for ix in BS]
    rows.append(dict(stage="B recognition", metric=f"{col} top-1 accuracy ({len(keepc)} classes, unseen sessions)", value=acc.mean(),
                     lo=np.percentile(Ba, 2.5), hi=np.percentile(Ba, 97.5)))
    rows.append(dict(stage="B recognition", metric=f"{col} majority-class baseline", value=maj.mean(), lo=np.percentile(Bm, 2.5), hi=np.percentile(Bm, 97.5)))
    m = D.is_mistake.values == 1
    rows.append(dict(stage="B recognition", metric=f"{col} top-1 accuracy on mistakes only", value=acc[m].mean(), lo=np.nan, hi=np.nan))

# ---- C: onset gate on recognised labels (mistakes only; detection given)
M = D[D.is_mistake == 1].copy()
M["verb_hat"], M["noun_hat"] = pred["verb"][D.is_mistake.values == 1], pred["noun"][D.is_mistake.values == 1]
full = A[A.kind.isin(["self", "instructor"])].copy()
full["k_prev"] = full.groupby("video").cumcount(); full["t_in"] = np.log1p(full.start)
M = M.join(full[["k_prev", "t_in"]], on="rid")
M["y"] = (M.kind == "self").astype(int)
feats = ["verb_hat", "noun_hat", "t_in", "k_prev"]
pg = np.zeros(len(M)); pg_true = np.zeros(len(M))
for a, b in GroupKFold(n_splits=5).split(M, groups=M.video):
    for fs, store in ((feats, pg), (["verb", "noun", "t_in", "k_prev"], pg_true)):
        cat = fs[:2]
        pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat),
                                                ("n", StandardScaler(), ["t_in", "k_prev"])]), LogisticRegression(C=0.3, max_iter=3000))
        pipe.fit(M.iloc[a][fs], M.y.iloc[a]); store[b] = pipe.predict_proba(M.iloc[b][fs])[:, 1]
for nm, pp_ in (("annotated labels", pg_true), ("recognised labels", pg)):
    nd = M.verb.values != "drop"
    rows.append(dict(stage="C gate", metric=f"self-fix AUROC with {nm} (unseen sessions)", value=roc_auc_score(M.y, pp_), lo=np.nan, hi=np.nan))
    rows.append(dict(stage="C gate", metric=f"self-fix AUROC with {nm}, no drop", value=roc_auc_score(M.y[nd], pp_[nd]), lo=np.nan, hi=np.nan))
# every mistake needs a probability for 40; mistakes whose clip failed to decode get the annotated-label gate's value? No:
# they get 0 (never muted) so recognition failures cannot help the gate.
allm = full.reset_index()[["rid"]].merge(pd.DataFrame({"rid": M.rid.values, "p_session": pg}), on="rid", how="left").fillna({"p_session": 0.0})
allm.to_csv(TABLES / "p_recognised.csv", index=False)
R = pd.DataFrame(rows); R.to_csv(TABLES / "video_pipeline.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 70)
print(R.round(3).to_string(index=False))
print("\nmistakes without a usable clip (never muted in C): %d" % (allm.p_session.eq(0).sum()))
print("next: PEXT=results/tables/p_recognised.csv CAUSAL=1 python -I src/40_selfaware_metric.py")
