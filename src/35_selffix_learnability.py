"""Is "will the person fix this mistake alone?" learnable from what an assistant could observe at the mistake,
without the leaks found in the Nov 26 pilot (verb 'drop' is 100% self; instructor style per session)?
HoloAssist mistakes (self vs instructor corrected), 'drop' removed, sessions that are all one way removed,
GroupKFold by session (no session in both train and test) and, separately, leave-one-task-out.
Features: action verb/noun (one-hot), mistake duration, time into session, # earlier mistakes in session,
# instructor utterances in the 30 s before the mistake, previous mistake fixed by self (history).
Also: what does a model with perfect knowledge of the first 1 s add? (n/a here: annotations only cover onset)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet").sort_values(["video", "start"])
conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
acts["kind"] = np.select([acts.correctness.str.contains("by instructor", na=False),
                          acts.correctness.str.contains("by student", na=False)], ["instructor", "self"], "other")
m = acts[acts.kind != "other"].copy()
m["y"] = (m.kind == "self").astype(int)
m["dur"] = np.log1p(m.end - m.start)
m["t_in"] = np.log1p(m.start)
m["k_prev"] = m.groupby("video").cumcount()
m["prev_self"] = m.groupby("video").y.shift(1).fillna(0.5)
inst = {v: np.sort(g.start.values) for v, g in conv[conv.purpose.str.startswith("instructor")].groupby("video")}
m["inst30"] = [np.sum((inst.get(v, np.empty(0)) >= s - 30) & (inst.get(v, np.empty(0)) < s)) for v, s in zip(m.video, m.start)]
print("all mistakes", len(m), "self share", round(m.y.mean(), 3))
m = m[m.verb != "drop"]
share = m.groupby("video").y.transform("mean")
m2 = m[(share > 0) & (share < 1)]
print("without drop", len(m), "self share", round(m.y.mean(), 3), "| mixed sessions only", len(m2), m2.video.nunique(), "self share", round(m2.y.mean(), 3))

cat = ["verb", "noun", "task"]
sets = {"action only (verb, noun)": ["verb", "noun"],
        "+ duration, timing, count": ["verb", "noun", "dur", "t_in", "k_prev"],
        "+ task": ["verb", "noun", "task", "dur", "t_in", "k_prev"],
        "+ history (prev self-fix, recent instructor talk)": ["verb", "noun", "task", "dur", "t_in", "k_prev", "prev_self", "inst30"]}
rows = []
for dname, d in (("mixed sessions", m2), ("all sessions (no drop)", m)):
    for split in ("by session", "by task"):
        groups = d.video if split == "by session" else d.task
        cv = GroupKFold(n_splits=5 if split == "by session" else d.task.nunique())
        for name, feats in sets.items():
            if split == "by task" and "task" in feats:
                feats = [f for f in feats if f != "task"]
            c = [f for f in feats if f in cat]; n = [f for f in feats if f not in cat]
            pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), c),
                                                    ("n", StandardScaler(), n)] if n else [("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), c)]),
                                 LogisticRegression(C=0.3, max_iter=2000))
            p = np.zeros(len(d))
            for tr, te in cv.split(d, d.y, groups):
                pipe.fit(d.iloc[tr][feats], d.y.iloc[tr]); p[te] = pipe.predict_proba(d.iloc[te][feats])[:, 1]
            auc = roc_auc_score(d.y, p)
            rng = np.random.default_rng(0); g = groups.values; ug = np.unique(g)
            bs = []
            for _ in range(500):
                s = rng.choice(ug, len(ug)); idx = np.concatenate([np.where(g == x)[0] for x in s])
                if d.y.values[idx].min() != d.y.values[idx].max():
                    bs.append(roc_auc_score(d.y.values[idx], p[idx]))
            rows.append(dict(data=dname, split=split, features=name, n=len(d), auroc=auc, ci=f"{np.percentile(bs,2.5):.2f}-{np.percentile(bs,97.5):.2f}"))
            print(rows[-1])
pd.DataFrame(rows).to_csv(TABLES / "selffix_learnability.csv", index=False)
