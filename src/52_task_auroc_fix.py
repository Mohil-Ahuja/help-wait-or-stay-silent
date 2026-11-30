"""Fix for the 'unseen tasks' AUROCs: pooled out-of-fold AUROC is biased low when fold base rates differ.

Written Nov 30.  A dry run of 44 with random features gave pooled leave-task-out AUROC ~0.39 but per-fold mean ~0.50,
so every pooled unseen-task number we quoted is conservative.  This recomputes the quoted ones three ways:
  pooled      = AUROC over all out-of-fold predictions (what we reported)
  fold mean   = mean of the AUROC inside each held-out task fold (fair: each fold has one base rate)
  random null = pooled AUROC of the same pipeline when y is permuted within each fold's training data... kept simple:
                pooled AUROC of a no-skill score (each row gets its training-fold base rate), shows the pooled bias.
Gates as in 37 (GroupKFold(5) by task): CAUSAL=1 onset-only and CAUSAL=2 onset+history, with and without 'drop'.
Learnability as in 35: verb+noun logistic, no drop, mixed sessions, leave-one-task-out.
Run with python -I from the project folder."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from config import TABLES


def load_gate(mode):
    os.environ["CAUSAL"] = mode
    spec = importlib.util.spec_from_file_location("gate" + mode, HERE / "37_silence_gate.py")
    G = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1] + ["0"]; spec.loader.exec_module(G)
    return G


def evaluate(M, feats, cat, splitter, groups, name):
    num = [f for f in feats if f not in cat]
    p = np.zeros(len(M)); null = np.zeros(len(M)); fa, fn = [], []
    for tr, te in splitter.split(M, M.y, groups):
        pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat),
                                                ("n", StandardScaler(), num)]), LogisticRegression(C=0.3, max_iter=3000))
        pipe.fit(M.iloc[tr][feats], M.y.iloc[tr]); p[te] = pipe.predict_proba(M.iloc[te][feats])[:, 1]
        null[te] = M.y.iloc[tr].mean()
        yt = M.y.values[te]
        if 0 < yt.mean() < 1:
            fa.append(roc_auc_score(yt, p[te])); fn.append(len(te))
    fa, fn = np.array(fa), np.array(fn)
    return dict(analysis=name, n=len(M), folds_scored=len(fa), pooled=roc_auc_score(M.y, p), fold_mean=fa.mean(),
                fold_weighted=(fa * fn).sum() / fn.sum(), fold_min=fa.min(), fold_max=fa.max(),
                no_skill_pooled=roc_auc_score(M.y, null))


rows = []
for mode in ("1", "2"):
    G = load_gate(mode)
    for nodrop in (False, True):
        M = G.M[G.M.verb != "drop"].reset_index(drop=True) if nodrop else G.M.reset_index(drop=True)
        nm = ("gate onset-only (CAUSAL=1)" if mode == "1" else "gate onset+history (CAUSAL=2)") + (", no drop" if nodrop else "")
        rows.append(evaluate(M, G.feats, G.cat, GroupKFold(5), M.task, nm + ", unseen tasks (5 task folds)"))
        rows.append(evaluate(M, G.feats, G.cat, GroupKFold(5), M.video, nm + ", unseen sessions"))
        print(rows[-2]); print(rows[-1], flush=True)
    if mode == "1":
        M = G.M[G.M.verb != "drop"].copy()
        mixed = M.groupby("video").y.transform(lambda s: 0 < s.mean() < 1)
        M = M[mixed].reset_index(drop=True)
        rows.append(evaluate(M, ["verb", "noun"], ["verb", "noun"], LeaveOneGroupOut(), M.task,
                             "learnability as in 35 (verb+noun, no drop, mixed sessions), leave-one-task-out"))
        print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv(TABLES / "task_auroc_fix.csv", index=False)
pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
