"""Does the person's own history make the self-fix gate work on unseen task types, or is it instructor style?

Written before running (Nov 28).  The onset-only gate (CAUSAL=1) is at chance on unseen tasks once 'drop' is removed
(SAS 0.01).  Adding the person's earlier self-fix share (CAUSAL=2) raised unseen-task AUROC (no drop) 0.66 -> 0.79.
Worry: 35% of sessions are all one way, so 'history' may just learn each instructor's habit, not the person.
Test: leave-task-out AUROC, 'drop' removed, on (a) all sessions and (b) MIXED sessions only (both kinds present,
so the instructor demonstrably lets some mistakes go and corrects others).  Session-cluster bootstrap CIs (1,000).
Pass bar: on mixed sessions, history beats onset-only with the CI of the difference above 0.
Also reported, for honesty: a history-only model (no action), and history computed from the first k mistakes only.
Run with python -I from the project folder."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet").sort_values(["video", "start"])
kind = np.select([acts.correctness.str.contains("by instructor", na=False),
                  acts.correctness.str.contains("by student", na=False)], ["instructor", "self"], "other")
M = acts[kind != "other"].assign(kind=kind[kind != "other"]).reset_index(drop=True)
M["y"] = (M.kind == "self").astype(int)
M["t_in"] = np.log1p(M.start); M["k_prev"] = M.groupby("video").cumcount()
# causal history: earlier mistakes in this session that had ended before this one started (drop included: it is observable)
psr = np.full(len(M), 0.5); nd = np.zeros(len(M)); last = np.full(len(M), 0.5)
for _, g in M.groupby("video"):
    st, en, yy, ix = g.start.values, g.end.values, g.y.values, g.index.values
    for j in range(len(g)):
        done = np.flatnonzero(en[:j] < st[j])
        psr[ix[j]] = (yy[done].sum() + 1) / (len(done) + 2); nd[ix[j]] = len(done)
        if len(done): last[ix[j]] = yy[done[-1]]
M["prev_self"], M["n_done"], M["last_self"] = psr, np.log1p(nd), last
share = M.groupby("video").y.transform("mean")
M["mixed"] = (share > 0) & (share < 1)

SETS = {"onset": ["verb", "noun", "t_in", "k_prev"],
        "onset+history": ["verb", "noun", "t_in", "k_prev", "prev_self", "n_done", "last_self"],
        "history only": ["t_in", "k_prev", "prev_self", "n_done", "last_self"]}


def oof(D, feats, groups):
    cat = [f for f in feats if f in ("verb", "noun")]
    num = [f for f in feats if f not in cat]
    tr = [("n", StandardScaler(), num)] + ([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat)] if cat else [])
    pipe = make_pipeline(ColumnTransformer(tr), LogisticRegression(C=0.3, max_iter=3000))
    p = np.zeros(len(D))
    for a, b in GroupKFold(n_splits=min(5, groups.nunique())).split(D, D.y, groups):
        pipe.fit(D.iloc[a][feats], D.y.iloc[a]); p[b] = pipe.predict_proba(D.iloc[b][feats])[:, 1]
    return p


def boot_auc(y, ps, vids, nb=1000, seed=0):
    """session-cluster bootstrap of AUROC for each score column and of differences vs the first."""
    rg = np.random.default_rng(seed); u, inv = np.unique(vids, return_inverse=True)
    idx_by = [np.flatnonzero(inv == i) for i in range(len(u))]; out = []
    for _ in range(nb):
        ix = np.concatenate([idx_by[i] for i in rg.integers(0, len(u), len(u))])
        if y[ix].min() == y[ix].max():
            continue
        out.append([roc_auc_score(y[ix], p[ix]) for p in ps])
    return np.array(out)


rows = []
D = M[M.verb != "drop"].reset_index(drop=True)          # 'drop' removed everywhere (train and test)
for split, groups in (("unseen tasks", D.task), ("unseen sessions", D.video)):
    P = {k: oof(D, f, groups) for k, f in SETS.items()}
    for subset, msk in (("all sessions", np.ones(len(D), bool)), ("mixed sessions", D.mixed.values)):
        y = D.y.values[msk]; v = D.video.values[msk]; ps = [P[k][msk] for k in SETS]
        B = boot_auc(y, ps, v)
        for i, k in enumerate(SETS):
            d = B[:, i] - B[:, 0]
            rows.append(dict(split=split, subset=subset, model=k, n=int(msk.sum()), sessions=len(np.unique(v)),
                             auroc=roc_auc_score(y, ps[i]), lo=np.percentile(B[:, i], 2.5), hi=np.percentile(B[:, i], 97.5),
                             diff_vs_onset=np.mean(d), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5)))

R = pd.DataFrame(rows)
R.to_csv(TABLES / "history_test.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
m = R[(R.split == "unseen tasks") & (R.subset == "mixed sessions") & (R.model == "onset+history")].iloc[0]
print("\nPASS BAR (unseen tasks, mixed sessions, history - onset): %+.3f (CI %.3f to %.3f) -> %s"
      % (m.diff_vs_onset, m.diff_lo, m.diff_hi, "PASS" if m.diff_lo > 0 else "FAIL"))
print("share of sessions all one way: %.2f" % (1 - M.groupby("video").mixed.first().mean()))
