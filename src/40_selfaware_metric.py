"""A self-fix-aware score for proactive assistants, applied to every released ProAssist HoloAssist run.

Defined before running (Nov 27):
  help     = P(model speaks in [start, end+3 s] | mistake the instructor had to fix)
  intrude  = P(model speaks in [start, end+3 s] | mistake the person fixed alone)
  SAS      = help - intrude   (Youden J; 0 = no selectivity, talks-always and never-talks both score 0)
Real instructors score about +0.75 on this (partly by construction: 'instructor-fixed' means they spoke).
Questions:
  Q1  Does SAS separate a gate driven by the self-fix predictor from random silencing of the same number
      of utterances, where the benchmark F1 cannot (0.550 vs 0.551)?  Pass bar: gate - random > 0 with a
      video-bootstrap 95% CI excluding 0 on the main run (I5, test split, default threshold).
  Q2  Does SAS rank the 38 released runs differently from F1?  (Spearman across runs.)
Conditions per run: none, random removal (same count, NDRAW draws), session-predictor gate tau 0.5,
task-predictor gate tau 0.5, oracle gate.  Predictor and gate exactly as in 37_silence_gate.py.
Run with python -I from the project folder."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("gate", HERE / "37_silence_gate.py")
G = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1] + ["0"]; spec.loader.exec_module(G)
from config import TABLES, FIGURES

import os
POST, NDRAW, NBOOT = float(os.environ.get("POST", "3")), 50, 1000   # POST: seconds after a mistake's end (metric AND gate)
TAU = float(os.environ.get("TAU", "0.5"))                           # gate threshold on P(fixes alone)
G.POST = POST
NODROP = os.environ.get("NODROP") == "1"   # sensitivity: drop 'drop' mistakes everywhere, refit the predictor
SUF = ("_post%g" % POST if POST != 3 else "") + ("_tau%g" % TAU if TAU != 0.5 else "") + ("_causal" + G.CAUSAL if G.CAUSAL else "") + ("_nodrop" if NODROP else "")
if NODROP:
    G.M = G.M[G.M.verb != "drop"].reset_index(drop=True)
    G.M["p_session"] = G.oof(G.M.video); G.M["p_task"] = G.oof(G.M.task); G.M["p_oracle"] = G.M.y.astype(float)
    G.W = {v: g for v, g in G.M.groupby("video")}
    from sklearn.metrics import roc_auc_score
    print("no-drop predictor AUROC: session %.3f, task %.3f" % (roc_auc_score(G.M.y, G.M.p_session), roc_auc_score(G.M.y, G.M.p_task)))
NOISE = float(os.environ.get("NOISE", "0"))   # deployability: a recogniser mislabels verb/noun at this rate
if NOISE > 0:
    rn = np.random.default_rng(11)
    for col in ("verb", "noun"):
        flip = rn.random(len(G.M)) < NOISE
        G.M.loc[flip, col] = rn.choice(G.M[col].values, flip.sum())   # replaced by a draw from the marginal
    G.M["p_session"] = G.oof(G.M.video); G.M["p_task"] = G.oof(G.M.task)
    G.W = {v: g for v, g in G.M.groupby("video")}
    from sklearn.metrics import roc_auc_score
    print("noise %.1f predictor AUROC: session %.3f, task %.3f" % (NOISE, roc_auc_score(G.M.y, G.M.p_session), roc_auc_score(G.M.y, G.M.p_task)))
    SUF += "_noise%02d" % round(NOISE * 100)
PEXT = os.environ.get("PEXT")   # external gate probabilities (rid,p_session), e.g. the gate on video-recognised labels (45)
if PEXT:
    assert G.CAUSAL, "PEXT needs CAUSAL=1 so that G.M rows are indexed by rid"
    ext = pd.read_csv(PEXT).set_index("rid").p_session
    G.M["p_session"] = ext.reindex(G.M.index).fillna(0.0).values
    G.W = {v: g for v, g in G.M.groupby("video")}
    SUF += "_" + Path(PEXT).stem
    print("external gate probabilities from", PEXT, "(only the 'session' condition uses them)")
M = G.M.reset_index(drop=True)
MW = {v: g for v, g in M.groupby("video")}


def index_run(recs):
    """For each (rec, mistake) pair: global gen indices inside the mistake window."""
    cuts = np.cumsum([0] + [len(r["gen"]) for r in recs])
    pairs = []  # (mistake row, video, gen-index array)
    for i, r in enumerate(recs):
        g = MW.get(r["v"])
        if g is None:
            continue
        ts = r["gen"]
        for row, s, e in zip(g.index, g.start.values, g.end.values + POST):
            pairs.append((row, r["v"], cuts[i] + np.flatnonzero((ts >= s) & (ts <= e))))
    return cuts, pairs


def per_video(pairs, drop):
    """Per video: [instr spoken, instr n, self spoken, self n] (a mistake seen in k recs counts k times)."""
    acc = {}
    for row, v, idx in pairs:
        sp = float(len(idx) and (~drop[idx]).any())
        a = acc.setdefault(v, np.zeros(4))
        if M.at[row, "y"] == 1:
            a[2] += sp; a[3] += 1
        else:
            a[0] += sp; a[1] += 1
    return acc


def sas(tab):
    t = tab.sum(0)
    return t[0] / t[1] - t[2] / t[3], t[0] / t[1], t[2] / t[3]


rows, boots = [], []
for arg in G.list_runs():
    model, run, recs = G.load_run(*arg)
    if not recs:
        continue
    cuts, pairs = index_run(recs)
    tot = cuts[-1]; vids = sorted({p[1] for p in pairs})
    rg = np.random.default_rng(abs(hash(model + run)) % 2**32)

    def table(drop):
        a = per_video(pairs, drop)
        return np.array([a.get(v, np.zeros(4)) for v in vids])

    none = np.zeros(tot, bool)
    base_f1 = G.evaluate(recs, lambda r: np.zeros(len(r["gen"]), bool), speak=False)["f1"]
    conds = {"none": (table(none), base_f1, 0)}
    for name, pcol in (("session", "p_session"), ("task", "p_task"), ("oracle", "p_oracle")):
        drop = np.concatenate([G.gated_mask(r["v"], r["gen"], pcol, TAU) for r in recs]) if tot else none
        f1 = G.evaluate(recs, lambda r: G.gated_mask(r["v"], r["gen"], pcol, TAU), speak=False)["f1"]
        conds[name] = (table(drop), f1, int(drop.sum()))
    # random removal matched to the session gate's count
    k = conds["session"][2]; rtabs = []
    for _ in range(NDRAW):
        d = np.zeros(tot, bool); d[rg.choice(tot, k, replace=False)] = True
        rtabs.append(table(d))
    conds["random"] = (np.mean(rtabs, 0), np.nan, k)
    for c, (tab, f1, nd) in conds.items():
        j, h, i_ = sas(tab)
        rows.append(dict(model=model, run=run, cond=c, f1=f1, help=h, intrude=i_, sas=j, n_drop=nd,
                         n_videos=len(vids)))
    # video bootstrap: gate - random, and none
    B = rg.integers(0, len(vids), (NBOOT, len(vids)))
    W = np.zeros((NBOOT, len(vids)))
    for b in range(NBOOT):
        W[b] = np.bincount(B[b], minlength=len(vids))

    def bj(tab):
        t = W @ tab
        return t[:, 0] / t[:, 1] - t[:, 2] / t[:, 3]
    d_gr = bj(conds["session"][0]) - bj(conds["random"][0])
    boots.append(dict(model=model, run=run, diff_gate_random=np.nanmean(d_gr),
                      lo=np.nanpercentile(d_gr, 2.5), hi=np.nanpercentile(d_gr, 97.5),
                      sas_none_lo=np.nanpercentile(bj(conds["none"][0]), 2.5),
                      sas_none_hi=np.nanpercentile(bj(conds["none"][0]), 97.5)))
    print(model, run, {c: round(sas(t[0])[0], 3) for c, t in conds.items()}, flush=True)

df = pd.DataFrame(rows); bt = pd.DataFrame(boots)
df.to_csv(TABLES / f"selfaware_metric{SUF}.csv", index=False); bt.to_csv(TABLES / f"selfaware_metric_boot{SUF}.csv", index=False)
wide = df.pivot_table(index=["model", "run"], columns="cond", values=["f1", "sas"])
print("\nmean over runs:\n", df.groupby("cond")[["f1", "help", "intrude", "sas"]].mean().round(3))
print("\nQ1 gate - random SAS, CI excludes 0 in %d / %d runs" % (((bt.lo > 0)).sum(), len(bt)))
print(bt.round(3).to_string(index=False))
r = spearmanr(wide[("f1", "none")], wide[("sas", "none")])
print("\nQ2 Spearman(F1, SAS) across runs, released models: %.2f (p %.3g)" % (r.statistic, r.pvalue))
