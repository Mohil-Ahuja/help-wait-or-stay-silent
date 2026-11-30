"""Third dataset: is mistake detection a procedure problem rather than a seeing problem? (EgoPER)

Written Nov 30 before running; mirrors 47 (HoloAssist) and 48 (IMPACT).
EgoPER (Lee et al. CVPR 2024): egocentric cooking (coffee, oatmeal, pinwheels, quesadilla, tea), step-level labels,
error steps typed Slip / Addition / Modification / Correction.  Nobody helped.  data/external/egoper/ (access by request).
Units: annotated step segments (BG excluded) in videos that contain at least one error.  Positive = step marked as an
error; negative = a normal step sampled 1:1 from the same video.  Decision at 1 s after the step starts.
  V1 video I3D (2048-d, 10 fps), [start, start + 1 s): mean + change -> PCA(64) -> logistic
  V2 video TimeSformer video-clip features (10 fps), same pooling
  C  procedural context, annotated steps, no video: task, step, previous step, step already done in this video,
     # steps so far (log), time in video (log)
  CV C + best video
5-fold GroupKFold by video (people are not identified beyond u1/u2).  Video-cluster bootstrap (1,000).
Bar E1 (replicates 47 Q2 / 48 R1): AUROC(C) - AUROC(best video) > 0, CI above 0.
Also by error type.  Run with python -I from the project folder.
Decided before the first result (after a KeyError): step id -1 = an action outside the recipe (70 steps, all Additions,
e.g. 'Pour sugar onto tortilla').  Main run labels them OFF_RECIPE (annotated, like every other step label);
sensitivity NOOFF=1 drops them, because 'not in the recipe' is close to the error label itself."""
import os
import io, json, sys, zipfile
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
from config import TABLES, ROOT

E = ROOT / "data" / "external" / "egoper"
rng = np.random.default_rng(49)
A = json.load(open(E / "annotation.json"))
rows = []
for task, v in A.items():
    inv_a = {i: k for k, i in v["action2idx"].items()}; inv_t = {i: k for k, i in v["actiontype2idx"].items()}
    for s in v["segments"]:
        L = s["labels"]; k = 0; seen = set(); prev = "START"
        for a, t, (st, en) in zip(L["action"], L["action_type"], L["time_stamp"]):
            if a == 0 or (a == -1 and os.environ.get("NOOFF") == "1"):
                continue
            step = inv_a.get(a, "OFF_RECIPE")
            rows.append(dict(task=task, video=s["video_id"], step=step, prev_step=prev, seen_before=int(step in seen),
                             n_before=np.log1p(k), t_in=np.log1p(st), start=st, end=en,
                             etype=inv_t[t].replace("Error_", ""), y=int(t != 0)))
            seen.add(step); prev = step; k += 1
S = pd.DataFrame(rows)
S = S[S.video.isin(S[S.y == 1].video)]
pos = S[S.y == 1]; neg = []
for vid, g in S[S.y == 0].groupby("video"):
    k = (pos.video == vid).sum()
    neg.append(g.sample(min(k, len(g)), random_state=int(rng.integers(1e9))))
D = pd.concat([pos, pd.concat(neg)]).reset_index(drop=True)


def video_feats(kind):
    X = np.full((len(D), 0), np.nan, np.float32); out = None
    for task in D.task.unique():
        T = task.capitalize()
        zn = E / T / (f"{task}_i3d_2048.zip" if kind == "i3d" else f"{task}_videoclip_timesformer_256.zip")
        z = zipfile.ZipFile(zn); names = {Path(n).stem: n for n in z.namelist() if n.endswith(".npy")}
        for vid, g in D[D.task == task].groupby("video"):
            if vid not in names:
                continue
            F = np.load(io.BytesIO(z.read(names[vid])), allow_pickle=False).astype(np.float32)
            if F.ndim == 1:
                continue
            if out is None:
                out = np.full((len(D), 2 * F.shape[1]), np.nan, np.float32)
            for i, r in g.iterrows():
                a, b = int(np.floor(r.start * 10)), int(np.ceil((r.start + 1.0) * 10))
                a, b = max(a, 0), min(b, len(F))
                if b - a < 2:
                    continue
                x = F[a:b]; out[i] = np.concatenate([x.mean(0), x[-1] - x[0]])
    return out


XV = {"V1 video I3D": video_feats("i3d"), "V2 video TimeSformer": video_feats("tsf")}
ok = np.ones(len(D), bool)
for X in XV.values():
    ok &= ~np.isnan(X).any(1)
D = D[ok].reset_index(drop=True); XV = {k: X[ok] for k, X in XV.items()}
y = D.y.values; grp = D.video.values
print("steps", len(D), "errors", y.sum(), "videos", D.video.nunique(), "tasks", D.task.nunique(), D.etype[y == 1].value_counts().to_dict())

folds = list(GroupKFold(5).split(D, groups=grp))
u, inv = np.unique(grp, return_inverse=True); by = [np.flatnonzero(inv == i) for i in range(len(u))]
BS = [np.concatenate([by[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(1000)]
CAT = ["task", "step", "prev_step"]; NUM = ["seen_before", "n_before", "t_in"]


def fit_pred(use_ctx, X=None):
    p = np.zeros(len(D))
    for a, b in folds:
        pa, pb = [], []
        if X is not None:
            pp = make_pipeline(StandardScaler(), PCA(64, random_state=0), StandardScaler())
            pa.append(pp.fit_transform(X[a])); pb.append(pp.transform(X[b]))
        if use_ctx:
            ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), CAT),
                                    ("n", StandardScaler(), NUM)])
            pa.append(ct.fit_transform(D.iloc[a][CAT + NUM])); pb.append(ct.transform(D.iloc[b][CAT + NUM]))
        lr = LogisticRegression(C=0.1, max_iter=5000).fit(np.hstack(pa), y[a])
        p[b] = lr.predict_proba(np.hstack(pb))[:, 1]
    return p


P = {k: fit_pred(False, X) for k, X in XV.items()}
bestv = max(XV, key=lambda k: roc_auc_score(y, P[k]))
P["C context, annotated steps"] = fit_pred(True)
P["CV context + best video"] = fit_pred(True, XV[bestv])
R = []
for k, p in P.items():
    B = [roc_auc_score(y[ix], p[ix]) for ix in BS]
    R.append(dict(dataset="EgoPER", model=k, subset="all", n=len(y), auroc=roc_auc_score(y, p), lo=np.percentile(B, 2.5), hi=np.percentile(B, 97.5)))
for a_, b_, nm in (("C context, annotated steps", bestv, "DIFF C - best video"), ("CV context + best video", "C context, annotated steps", "DIFF CV - C")):
    d = [roc_auc_score(y[ix], P[a_][ix]) - roc_auc_score(y[ix], P[b_][ix]) for ix in BS]
    R.append(dict(dataset="EgoPER", model=nm, subset="all", n=len(y), auroc=roc_auc_score(y, P[a_]) - roc_auc_score(y, P[b_]),
                  lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
for et in sorted(D.etype[y == 1].unique()):
    m = (D.etype.values == et) | (y == 0)
    for k, p in P.items():
        R.append(dict(dataset="EgoPER", model=k, subset=f"{et} errors vs all correct", n=int(((D.etype.values == et) & (y == 1)).sum()),
                      auroc=roc_auc_score(y[m], p[m]), lo=np.nan, hi=np.nan))
R = pd.DataFrame(R); R.to_csv(TABLES / ("egoper_detect_nooff.csv" if os.environ.get("NOOFF") == "1" else "egoper_detect.csv"), index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
r = R.set_index("model")
print("best video:", bestv)
print("E1 context > video on EgoPER:", "PASS" if r.loc["DIFF C - best video", "lo"] > 0 else "FAIL")
