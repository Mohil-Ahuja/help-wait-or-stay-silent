"""Why can't anyone detect HoloAssist mistakes? Perception vs procedural context (project script 47; runs on the HPC CPU node).

Written Nov 29 before running.  Data: holo_feats.npz (frozen CLIP ViT-B/16, 24 frames: 16 in [s-2, s), 8 in [s, s+1);
MViT-v2-S clips) for 6,818 decodable mistakes and 6,768 correct actions sampled one per mistake from the same sessions.
Task: mistake vs correct action, decided 1 s after the action starts.  GroupKFold(5) by session, same folds for all.
Session-cluster bootstrap (1,000) for AUROC and paired differences.
  D0 frozen pooled video -> PCA(128) + logistic (reproduces 45's 0.58)
  D1 temporal model on the 24 CLIP frames (+ frame differences): 2-layer 1D-conv + attention pooling, trained per fold
     with an inner session split for early stopping, 3 seeds averaged
  D2 procedural context, perfect perception, NO video: task, verb, noun, previous action's verb/noun, whether this
     verb-noun pair already happened in the session, # actions so far, relative position, time in session -> logistic
  D3 = D2 with verb/noun recognised from video (out-of-fold, as in 45) instead of annotated
  D4 = D3 + D1 score
Bars:
  Q1 temporal helps:            D1 - D0 > 0, CI above 0
  Q2 detection is about context: D2 - D0 > 0, CI above 0  (if so, the bottleneck is knowing the procedure, not seeing)
  Q3 deployable from video:     D4 at recall 0.5 gives <= 3 false alarms per real mistake at the real 5.6% rate
Usage: python detect_mistakes.py holo_feats.npz holo_mistakes.csv holo_actions.parquet out_prefix"""
import sys, time
import numpy as np, pandas as pd, torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FE, CSV, ACT, OUT = sys.argv[1:5]
torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "16")))
F = np.load(FE); A = pd.read_csv(CSV).set_index("rid")
o = np.argsort(F["rid"]); rid = F["rid"][o]; ok = F["ok"][o]
clip = F["clip"][o].astype(np.float32); mp, md = F["mvit_pre"][o], F["mvit_d1"][o]
D = A.loc[rid].reset_index()
keep = ok; D = D[keep].reset_index(drop=True); clip, mp, md = clip[keep], mp[keep], md[keep]
y = D.kind.isin(["self", "instructor"]).astype(int).values
print("clips", len(D), "mistakes", y.sum(), flush=True)

# ---- procedural context from the full action stream (annotated)
acts = pd.read_parquet(ACT).sort_values(["video", "start"]).reset_index(drop=True)
acts["vn"] = acts.verb.astype(str) + "|" + acts.noun.astype(str)
ctx = []
for v, g in D.groupby("video"):
    s = acts[acts.video == v]; st = s.start.values
    for i, r in g.iterrows():
        j = np.searchsorted(st, r.start - 1e-3)                     # actions strictly before this one
        prev = s.iloc[j - 1] if j > 0 else None
        seen = set(s.vn.values[:j])
        ctx.append(dict(idx=i, prev_verb=prev.verb if prev is not None else "START", prev_noun=prev.noun if prev is not None else "START",
                        seen_before=int(f"{r.verb}|{r.noun}" in seen), n_before=np.log1p(j), rel_pos=j / max(len(s), 1),
                        t_in=np.log1p(r.start)))
C = pd.DataFrame(ctx).set_index("idx").sort_index()
D = D.join(C)
folds = list(GroupKFold(n_splits=5).split(D, groups=D.video))
u, inv = np.unique(D.video.values, return_inverse=True); by = [np.flatnonzero(inv == i) for i in range(len(u))]
rg = np.random.default_rng(47); BS = [np.concatenate([by[i] for i in rg.integers(0, len(u), len(u))]) for _ in range(1000)]
P = {}


def pca_lr(Xtr, ytr, Xte, C=0.3, k=128, multi=False):
    pp = make_pipeline(StandardScaler(), PCA(k, random_state=0), StandardScaler())
    lr = LogisticRegression(C=C, max_iter=3000).fit(pp.fit_transform(Xtr), ytr)
    pr = lr.predict_proba(pp.transform(Xte))
    return (lr.classes_, pr) if multi else pr[:, 1]


# D0
X0 = np.hstack([clip[:, 16:].mean(1), clip[:, 16:].mean(1) - clip[:, 12:16].mean(1), md, clip[:, :16].mean(1), mp])
p = np.zeros(len(D))
for a, b in folds:
    p[b] = pca_lr(X0[a], y[a], X0[b])
P["D0 frozen pooled video"] = p; print("D0", roc_auc_score(y, p), flush=True)


# D1 temporal
class Net(torch.nn.Module):
    def __init__(s, d=1024, h=128):
        super().__init__()
        s.inp = torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Dropout(0.3), torch.nn.Linear(d, h))
        s.conv = torch.nn.Sequential(torch.nn.Conv1d(h, h, 3, padding=1), torch.nn.GELU(), torch.nn.Dropout(0.3),
                                     torch.nn.Conv1d(h, h, 3, padding=1), torch.nn.GELU())
        s.att = torch.nn.Linear(h, 1); s.out = torch.nn.Linear(h + 1536, 1)
        s.mv = torch.nn.Sequential(torch.nn.LayerNorm(1536), torch.nn.Dropout(0.3))

    def forward(s, x, m):
        h = s.inp(x).transpose(1, 2); h = s.conv(h).transpose(1, 2)
        w = torch.softmax(s.att(h), 1); z = (w * h).sum(1)
        return s.out(torch.cat([z, s.mv(m)], 1)).squeeze(1)


Xt = np.concatenate([clip, np.diff(clip, axis=1, prepend=clip[:, :1])], 2)       # 24 x 1024
Xm = np.hstack([mp, md]).astype(np.float32)


def train_temporal(tr, te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    itr, iva = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(tr, groups=D.video.values[tr]))
    itr, iva = tr[itr], tr[iva]
    mu, sd = Xm[itr].mean(0), Xm[itr].std(0) + 1e-6
    T = lambda ix: (torch.tensor(Xt[ix]), torch.tensor((Xm[ix] - mu) / sd), torch.tensor(y[ix], dtype=torch.float32))
    xtr, mtr, ytr = T(itr); xva, mva, yva = T(iva); xte, mte, _ = T(te)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    best, bstate, bad = -1, None, 0
    for ep in range(60):
        net.train(); perm = torch.randperm(len(itr))
        for i in range(0, len(perm), 128):
            j = perm[i:i + 128]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xtr[j], mtr[j]), ytr[j])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            av = roc_auc_score(yva.numpy(), net(xva, mva).numpy())
        if av > best:
            best, bstate, bad = av, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(bstate); net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(xte, mte)).numpy(), best, ep


p = np.zeros(len(D)); t0 = time.time()
for f, (a, b) in enumerate(folds):
    ps = []
    for seed in range(3):
        q, bv, ep = train_temporal(a, b, seed); ps.append(q)
        print(f"D1 fold {f} seed {seed}: inner val {bv:.3f}, epochs {ep}, {time.time()-t0:.0f}s", flush=True)
    p[b] = np.mean(ps, 0)
P["D1 temporal video"] = p; print("D1", roc_auc_score(y, p), flush=True)


# D2 / D3 context
def ctx_lr(df, vcol, ncol, extra=None):
    cat = ["task", vcol, ncol, "prev_verb", "prev_noun"]; num = ["seen_before", "n_before", "rel_pos", "t_in"]
    X = df[cat + num].copy()
    if extra is not None:
        X["extra"] = extra; num = num + ["extra"]
    out = np.zeros(len(df))
    for a, b in folds:
        pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat),
                                                ("n", StandardScaler(), num)]), LogisticRegression(C=0.3, max_iter=4000))
        Xa = X.iloc[a].copy(); Xb = X.iloc[b].copy()
        if extra is not None:                                   # use out-of-fold D1 score as is (already out of fold)
            pass
        pipe.fit(Xa, y[a]); out[b] = pipe.predict_proba(Xb)[:, 1]
    return out


D["verb"], D["noun"] = D.verb.astype(str), D.noun.astype(str)
P["D2 context, annotated actions (no video)"] = ctx_lr(D, "verb", "noun")
Xd1 = np.hstack([clip[:, 16:].mean(1), clip[:, 16:].mean(1) - clip[:, 12:16].mean(1), md])
for col in ("verb", "noun"):
    lab = D[col].values; cnt = pd.Series(lab).value_counts(); lab2 = np.where(np.isin(lab, cnt[cnt >= 10].index), lab, "other")
    out = np.empty(len(D), object)
    for a, b in folds:
        cls, pr = pca_lr(Xd1[a], lab2[a], Xd1[b], C=0.1, multi=True); out[b] = cls[pr.argmax(1)]
    D[col + "_hat"] = out
    print(col, "recognition acc", (out == lab2).mean(), flush=True)
P["D3 context, video-recognised actions"] = ctx_lr(D, "verb_hat", "noun_hat")
P["D4 D3 + temporal video score"] = ctx_lr(D, "verb_hat", "noun_hat", extra=np.log(P["D1 temporal video"] / (1 - P["D1 temporal video"] + 1e-6) + 1e-6))

# ---- report
prev = 7113 / 126926
rows = []
for k, p in P.items():
    au = roc_auc_score(y, p); B = [roc_auc_score(y[ix], p[ix]) for ix in BS]
    thr = np.quantile(p[y == 1], 0.5); tpr = (p[y == 1] >= thr).mean(); fpr = (p[y == 0] >= thr).mean()
    rows.append(dict(model=k, auroc=au, lo=np.percentile(B, 2.5), hi=np.percentile(B, 97.5),
                     false_alarms_per_mistake_at_recall_0_5=fpr * (1 - prev) / (tpr * prev)))
for a_, b_ in (("D1 temporal video", "D0 frozen pooled video"), ("D2 context, annotated actions (no video)", "D0 frozen pooled video"),
               ("D4 D3 + temporal video score", "D3 context, video-recognised actions")):
    d = [roc_auc_score(y[ix], P[a_][ix]) - roc_auc_score(y[ix], P[b_][ix]) for ix in BS]
    rows.append(dict(model=f"DIFF {a_[:2]} - {b_[:2]}", auroc=roc_auc_score(y, P[a_]) - roc_auc_score(y, P[b_]),
                     lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
R = pd.DataFrame(rows); R.to_csv(OUT + "_summary.csv", index=False)
pd.DataFrame({"rid": D.rid, "y": y, **{k[:2]: v for k, v in P.items()}}).to_csv(OUT + "_oof.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
r = R.set_index("model")
print("Q1 temporal helps:", "PASS" if r.loc["DIFF D1 - D0", "lo"] > 0 else "FAIL")
print("Q2 context > pooled video:", "PASS" if r.loc["DIFF D2 - D0", "lo"] > 0 else "FAIL")
print("Q3 deployable (<= 3 false alarms per mistake):", "PASS" if r.loc["D4 D3 + temporal video score", "false_alarms_per_mistake_at_recall_0_5"] <= 3 else "FAIL")
