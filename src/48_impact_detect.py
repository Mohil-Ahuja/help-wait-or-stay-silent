"""Replication on IMPACT: is mistake detection a procedure problem rather than a seeing problem?

Written Nov 29 before running; mirrors 47 (HoloAssist).  IMPACT v1.1: 112 trials, 13 people, nobody helped.
Units: annotated hand-action segments (left/right entity).  Positive = segment in the 'anomaly' phase (an erroneous
action); negative = 'normal' segment sampled 1:1 from the same trial.  Decision at 1 s after the segment starts.
  V  video: IMPACT MViTv2 per-frame features (ego + top), [start, start + 1 s): mean + change -> PCA(64) -> logistic
  C  procedural context, annotated actions, no video: task, variant, verb, noun, hand, previous action of the same hand
     (verb, noun), pair already done in this trial, # actions so far (log), time in trial (log), trial index, expert
  CV C + V
Leave-one-participant-out.  Participant-cluster bootstrap (1,000).
Bar R1 (replicates 47 Q2): AUROC(C) - AUROC(V) > 0, CI above 0.
Also by error type (temporal / spatial / procedural / handling): where does video help?
Also: HoloAssist D2 re-run WITHOUT 'rel_pos' (47 used # actions / session length, which is only known at the end).
Run with python -I from the project folder."""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, TABLES, ROOT

rng = np.random.default_rng(48)
S = pd.read_csv(PROCESSED / "segments.csv")
S = S[~S.is_null].sort_values(["execution_id", "entity", "start_s"]).reset_index(drop=True)
S["prev_verb"] = S.groupby(["execution_id", "entity"]).verb.shift(1).fillna("START")
S["prev_noun"] = S.groupby(["execution_id", "entity"]).noun.shift(1).fillna("START")
S = S.sort_values(["execution_id", "start_s"]).reset_index(drop=True)
S["vn"] = S.verb.astype(str) + "|" + S.noun.astype(str)
S["n_before"] = np.log1p(S.groupby("execution_id").cumcount())
S["seen_before"] = S.groupby(["execution_id", "vn"]).cumcount().gt(0).astype(int)
S["t_in"] = np.log1p(S.start_s)
tr = pd.read_csv(PROCESSED / "trial_order.csv")[["execution_id", "variant", "session_rank"]]
tlx = pd.read_csv(PROCESSED / "nasa_tlx.csv")[["execution_id", "is_expert"]]
S = S.merge(tr, on="execution_id", how="left").merge(tlx, on="execution_id", how="left")
S["is_expert"] = S.is_expert.fillna(0).astype(int)
pos = S[S.phase == "anomaly"]
neg = []
for ex, g in S[S.phase == "normal"].groupby("execution_id"):
    k = (pos.execution_id == ex).sum()
    if k:
        neg.append(g.sample(min(k, len(g)), random_state=int(rng.integers(1e9))))
D = pd.concat([pos, pd.concat(neg)]).reset_index(drop=True)
D["y"] = (D.phase == "anomaly").astype(int)
D["etype"] = D.anomaly_types.fillna("").str.split("|").str[0].str.replace("error_", "")

# ---- video windows
al = pd.read_csv(PROCESSED / "et_alignment.csv").set_index("execution_id").video_duration_s
z = zipfile.ZipFile(ROOT / "data" / "external" / "impact_features" / "MViTv2.zip"); names = set(z.namelist())
X = np.full((len(D), 2 * 2 * 768), np.nan, np.float32)
for ex, g in D.groupby("execution_id"):
    fs = []
    for v in ("ego", "top"):
        n = f"IMPACT-v1.1/features/MViTv2/{ex}_{v}.npy"
        if n not in names or ex not in al.index:
            fs = None; break
        F = np.load(io.BytesIO(z.read(n)), allow_pickle=False); fs.append((F, len(F) / al[ex]))
    if fs is None:
        continue
    for i, r in g.iterrows():
        parts = []
        for F, fps in fs:
            a, b = int(np.floor(r.start_s * fps)), int(np.ceil((r.start_s + 1.0) * fps))
            a, b = max(a, 0), min(b, len(F))
            if b - a < 2:
                parts = None; break
            x = F[a:b]; parts.append(np.concatenate([x.mean(0), x[-1] - x[0]]))
        if parts:
            X[i] = np.concatenate(parts)
ok = ~np.isnan(X).any(1)
D, X = D[ok].reset_index(drop=True), X[ok]
y = D.y.values; grp = D.participant_id.values
print("segments", len(D), "erroneous", y.sum(), "people", len(set(grp)), "trials", D.execution_id.nunique())

folds = list(LeaveOneGroupOut().split(D, groups=grp))
u, inv = np.unique(grp, return_inverse=True); by = [np.flatnonzero(inv == i) for i in range(len(u))]
BS = [np.concatenate([by[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(1000)]
CAT = ["task", "variant", "verb", "noun", "entity", "prev_verb", "prev_noun"]
NUM = ["seen_before", "n_before", "t_in", "session_rank", "is_expert"]


def fit_pred(use_ctx, use_vid):
    p = np.zeros(len(D))
    for a, b in folds:
        parts_a, parts_b = [], []
        if use_vid:
            pp = make_pipeline(StandardScaler(), PCA(64, random_state=0), StandardScaler())
            parts_a.append(pp.fit_transform(X[a])); parts_b.append(pp.transform(X[b]))
        if use_ctx:
            ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), CAT),
                                    ("n", StandardScaler(), NUM)])
            parts_a.append(ct.fit_transform(D.iloc[a][CAT + NUM].astype({c: str for c in CAT})))
            parts_b.append(ct.transform(D.iloc[b][CAT + NUM].astype({c: str for c in CAT})))
        lr = LogisticRegression(C=0.1, max_iter=5000).fit(np.hstack(parts_a), y[a])
        p[b] = lr.predict_proba(np.hstack(parts_b))[:, 1]
    return p


P = {"V video": fit_pred(False, True), "C context, annotated actions": fit_pred(True, False), "CV both": fit_pred(True, True)}
rows = []
for k, p in P.items():
    B = [roc_auc_score(y[ix], p[ix]) for ix in BS]
    rows.append(dict(dataset="IMPACT", model=k, subset="all", n=len(y), auroc=roc_auc_score(y, p), lo=np.percentile(B, 2.5), hi=np.percentile(B, 97.5)))
for a_, b_ in (("C context, annotated actions", "V video"), ("CV both", "C context, annotated actions")):
    d = [roc_auc_score(y[ix], P[a_][ix]) - roc_auc_score(y[ix], P[b_][ix]) for ix in BS]
    rows.append(dict(dataset="IMPACT", model=f"DIFF {a_[:2].strip()} - {b_[:2].strip()}", subset="all", n=len(y),
                     auroc=roc_auc_score(y, P[a_]) - roc_auc_score(y, P[b_]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
for et in ("temporal", "spatial", "procedural", "handling"):
    m = (D.etype.values == et) | (y == 0)
    for k, p in P.items():
        rows.append(dict(dataset="IMPACT", model=k, subset=f"{et} errors vs all correct", n=int((D.etype.values == et).sum()),
                         auroc=roc_auc_score(y[m], p[m]), lo=np.nan, hi=np.nan))

# ---- HoloAssist D2 without rel_pos (leak check for 47)
F = np.load(ROOT / "results" / "holo_feats.npz") if (ROOT / "results" / "holo_feats.npz").exists() else None
H = pd.read_csv(ROOT / "hpc" / "holo_mistakes.csv")
if F is not None:
    okr = set(F["rid"][F["ok"]]); H = H[H.rid.isin(okr)].reset_index(drop=True)
acts = pd.read_parquet(PROCESSED / "holo_actions.parquet").sort_values(["video", "start"]).reset_index(drop=True)
acts["vn"] = acts.verb.astype(str) + "|" + acts.noun.astype(str)
cx = []
for v, g in H.groupby("video"):
    s = acts[acts.video == v]; st = s.start.values
    for i, r in g.iterrows():
        j = np.searchsorted(st, r.start - 1e-3)
        prev = s.iloc[j - 1] if j > 0 else None
        cx.append(dict(idx=i, prev_verb=str(prev.verb) if prev is not None else "START", prev_noun=str(prev.noun) if prev is not None else "START",
                       seen_before=int(f"{r.verb}|{r.noun}" in set(s.vn.values[:j])), n_before=np.log1p(j), rel_pos=j / max(len(s), 1),
                       t_in=np.log1p(r.start)))
H = H.join(pd.DataFrame(cx).set_index("idx")); yh = H.kind.isin(["self", "instructor"]).astype(int).values
H["verb"], H["noun"] = H.verb.astype(str), H.noun.astype(str)
fh = list(GroupKFold(5).split(H, groups=H.video))
uh, ih = np.unique(H.video.values, return_inverse=True); byh = [np.flatnonzero(ih == i) for i in range(len(uh))]
BH = [np.concatenate([byh[i] for i in rng.integers(0, len(uh), len(uh))]) for _ in range(500)]
for nm, num in (("D2 as in 47 (with rel_pos)", ["seen_before", "n_before", "rel_pos", "t_in"]), ("D2 without rel_pos", ["seen_before", "n_before", "t_in"])):
    cat = ["task", "verb", "noun", "prev_verb", "prev_noun"]; p = np.zeros(len(H))
    for a, b in fh:
        pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat), ("n", StandardScaler(), num)]),
                             LogisticRegression(C=0.3, max_iter=4000))
        pipe.fit(H.iloc[a][cat + num], yh[a]); p[b] = pipe.predict_proba(H.iloc[b][cat + num])[:, 1]
    B = [roc_auc_score(yh[ix], p[ix]) for ix in BH]
    rows.append(dict(dataset="HoloAssist", model=nm, subset="all", n=len(H), auroc=roc_auc_score(yh, p), lo=np.percentile(B, 2.5), hi=np.percentile(B, 97.5)))

R = pd.DataFrame(rows); R.to_csv(TABLES / "impact_detect.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
r = R.set_index("model")
print("R1 context > video on IMPACT:", "PASS" if r.loc["DIFF C - V", "lo"] > 0 else "FAIL")
