"""End to end on HoloAssist: detect a mistake, decide whether to speak, count what reaches the person per hour.

Written Nov 30 before running.  Until now each stage was scored alone (detection 47, gate 37/40/45).  Here the
whole chain runs on the same clips with only what is known 1 s after an action starts:
  1. recognise the action (verb, noun) from video (CLIP + MViT, as in 45/47)
  2. detector: P(mistake) from procedural context with the RECOGNISED current action (task, verb_hat, noun_hat,
     previous action, action already done in this session, # actions so far, time) -- no rel_pos (47's end-time leak)
  3. gate: P(person fixes it alone) from verb_hat, noun_hat, time, # earlier mistakes; applied to every flagged action,
     including correct actions the detector flags by mistake
  4. speak if flagged and not muted (tau 0.5)
Assumption, stated: the previous action and # earlier mistakes come from the annotation (the assistant is assumed to
track the procedure so far); only the current action is recognised.  Upper bounds: annotated current action; perfect detector.
Clips: all mistakes and one sampled correct action per mistake (hpc/holo_mistakes.csv); correct actions are reweighted to
the real stream (141,691 correct vs 7,113 mistakes with a who-fixed label, 128.4 h).  GroupKFold(5) by session.
Per hour: needed = instructor-fixed mistakes spoken on; unneeded = self-fixed spoken on + correct actions spoken on.
Bar X1: with the deployable chain at detector recall 0.5, the gate cuts unneeded interruptions/h by >= 20% while cutting
needed help/h by <= 25%.  Run with python -I from the project folder."""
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
from config import TABLES, ROOT

HOURS, N_CORRECT, N_MISTAKE = 128.4035, 141691, 7113
F = np.load(ROOT / "results" / "holo_feats.npz"); A = pd.read_csv(ROOT / "hpc" / "holo_mistakes.csv").set_index("rid")
o = np.argsort(F["rid"]); rid = F["rid"][o]; ok = F["ok"][o]
clip = F["clip"][o].astype(np.float32); md = F["mvit_d1"][o]
D = A.loc[rid].reset_index(); D = D[ok].reset_index(drop=True); clip, md = clip[ok], md[ok]
D["verb"], D["noun"] = D.verb.astype(str), D.noun.astype(str)
D["mis"] = D.kind.isin(["self", "instructor"]).astype(int); D["selffix"] = (D.kind == "self").astype(int)
acts = pd.read_parquet(ROOT / "data" / "processed" / "holo_actions.parquet").sort_values(["video", "start"]).reset_index(drop=True)
acts["vn"] = acts.verb.astype(str) + "|" + acts.noun.astype(str)
acts["is_mis"] = acts.correctness.str.contains("corrected by", na=False)
ctx = []
for v, g in D.groupby("video"):
    s = acts[acts.video == v]; st = s.start.values; en = s.end.values
    for i, r in g.iterrows():
        j = np.searchsorted(st, r.start - 1e-3); prev = s.iloc[j - 1] if j > 0 else None
        ctx.append(dict(idx=i, prev_verb=str(prev.verb) if prev is not None else "START", prev_noun=str(prev.noun) if prev is not None else "START",
                        seen_set=set(s.vn.values[:j]), n_before=np.log1p(j), t_in=np.log1p(r.start),
                        k_prev=int(s.is_mis.values[:j].sum())))
C = pd.DataFrame(ctx).set_index("idx").sort_index(); D = D.join(C)
folds = list(GroupKFold(n_splits=5).split(D, groups=D.video))
print("clips", len(D), "mistakes", D.mis.sum(), "self-fixed", D.selffix.sum(), flush=True)

# 1. recognition
Xd1 = np.hstack([clip[:, 16:].mean(1), clip[:, 16:].mean(1) - clip[:, 12:16].mean(1), md])
for col in ("verb", "noun"):
    lab = D[col].values; cnt = pd.Series(lab).value_counts(); lab2 = np.where(np.isin(lab, cnt[cnt >= 10].index), lab, "other")
    out = np.empty(len(D), object)
    for a, b in folds:
        pp = make_pipeline(StandardScaler(), PCA(128, random_state=0), StandardScaler())
        lr = LogisticRegression(C=0.1, max_iter=3000).fit(pp.fit_transform(Xd1[a]), lab2[a])
        out[b] = lr.classes_[lr.predict_proba(pp.transform(Xd1[b])).argmax(1)]
    D[col + "_hat"] = out; print(col, "recognition acc %.3f" % (out == lab2).mean(), flush=True)
for src in ("", "_hat"):
    D["seen" + src] = [int(f"{a}|{b}" in s) for a, b, s in zip(D["verb" + src], D["noun" + src], D.seen_set)]


def oof(df, cat, num, yv, rows=None):
    p = np.zeros(len(df))
    for a, b in folds:
        a = a if rows is None else a[rows[a]]
        pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat),
                                                ("n", StandardScaler(), num)]), LogisticRegression(C=0.3, max_iter=4000))
        pipe.fit(df.iloc[a][cat + num], yv[a]); p[b] = pipe.predict_proba(df.iloc[b][cat + num])[:, 1]
    return p


det, gate = {}, {}
for nm, src in (("recognised", "_hat"), ("annotated", "")):
    det[nm] = oof(D, ["task", "verb" + src, "noun" + src, "prev_verb", "prev_noun"], ["seen" + src, "n_before", "t_in"], D.mis.values)
    gate[nm] = oof(D, ["verb" + src, "noun" + src], ["t_in", "k_prev"], D.selffix.values, rows=D.mis.values == 1)  # trained on mistakes only
    print(nm, "detector AUROC %.3f" % roc_auc_score(D.mis, det[nm]),
          "gate self-fix AUROC on mistakes %.3f" % roc_auc_score(D.selffix[D.mis == 1], gate[nm][D.mis.values == 1]), flush=True)

mis = D.mis.values == 1; ins = (D.kind == "instructor").values; slf = (D.kind == "self").values; cor = ~mis
w_cor = N_CORRECT / cor.sum(); w_mis = N_MISTAKE / mis.sum()
u, inv = np.unique(D.video.values, return_inverse=True); by = [np.flatnonzero(inv == i) for i in range(len(u))]
rg = np.random.default_rng(51); BS = [np.concatenate([by[i] for i in rg.integers(0, len(u), len(u))]) for _ in range(500)]


def per_hour(flag, ix=None):
    ix = np.arange(len(D)) if ix is None else ix
    f = flag[ix]; wm = N_MISTAKE / mis[ix].sum(); wc = N_CORRECT / cor[ix].sum()
    need = f[ins[ix]].sum() * wm / HOURS; un_s = f[slf[ix]].sum() * wm / HOURS; un_c = f[cor[ix]].sum() * wc / HOURS
    return need, un_s, un_c


rows = []
for dname, dscore in (("deployable: recognised action", det["recognised"]), ("upper bound: annotated action", det["annotated"]), ("perfect detector", mis.astype(float))):
    gsrc = gate["annotated" if "annotated" in dname else "recognised"]
    recalls = (0.3, 0.5, 0.7, 0.9) if dname != "perfect detector" else (1.0,)
    for rec in recalls:
        thr = np.quantile(dscore[mis], 1 - rec) if dname != "perfect detector" else 0.5
        flag = dscore >= thr
        for gname, mute in (("no gate", np.zeros(len(D), bool)), ("gate tau 0.5", gsrc > 0.5)):
            sp = flag & ~mute
            need, us, uc = per_hour(sp)
            Bn, Bu = [], []
            for ix in BS:
                a_, b_, c_ = per_hour(sp, ix); Bn.append(a_); Bu.append(b_ + c_)
            rows.append(dict(detector=dname, recall=rec, gate=gname, needed_help_per_h=need, unneeded_selffix_per_h=us,
                             false_alarms_correct_per_h=uc, unneeded_total_per_h=us + uc, precision=need / max(need + us + uc, 1e-9),
                             needed_lo=np.percentile(Bn, 2.5), needed_hi=np.percentile(Bn, 97.5),
                             unneeded_lo=np.percentile(Bu, 2.5), unneeded_hi=np.percentile(Bu, 97.5)))
R = pd.DataFrame(rows); R.to_csv(TABLES / "end_to_end.csv", index=False)
pd.set_option("display.width", 250); print(R.round(2).to_string(index=False))
print("reference: instructor-fixed mistakes per hour %.1f, self-fixed %.1f, correct actions %.0f" %
      (ins.sum() * w_mis / HOURS, slf.sum() * w_mis / HOURS, N_CORRECT / HOURS))
q = R[(R.detector == "deployable: recognised action") & (R.recall == 0.5)].set_index("gate")
cut_un = 1 - q.loc["gate tau 0.5", "unneeded_total_per_h"] / q.loc["no gate", "unneeded_total_per_h"]
cut_need = 1 - q.loc["gate tau 0.5", "needed_help_per_h"] / q.loc["no gate", "needed_help_per_h"]
print("X1: unneeded cut %.0f%%, needed cut %.0f%% ->" % (100 * cut_un, 100 * cut_need), "PASS" if cut_un >= 0.20 and cut_need <= 0.25 else "FAIL")
