"""Did instructors NOTICE the mistakes people fixed alone?  Rerun of T1 (36) with a proper placebo.
Outcome: instructor speaks in [end, end + W] after the action (any utterance / 'confirming' / 'correct the wrong').
Treated: self-fixed mistakes, 'drop' excluded.  Controls: correct actions.
Matching (coarsened exact, weights within strata, estimand = effect on self-fixed mistakes):
  A  same video  x  duration decile (deciles of self-fixed durations)
  B  same task   x  same verb  x  duration decile
Contamination: an action is dropped when another mistake's span [start, end + W] overlaps its own [start, end + W]
(speech there could be about the other mistake).  Reported with and without this rule.
CI: bootstrap over videos (1,000).  Run with python -I."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

rng = np.random.default_rng(39)
acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet").reset_index(drop=True)
conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
acts["kind"] = np.select([acts.correctness.str.contains("by instructor", na=False),
                          acts.correctness.str.contains("by student", na=False),
                          acts.correctness.eq("Correct Action")], ["instructor", "self", "correct"], "other")
acts["dur"] = acts.end - acts.start
SPEECH = {"any": conv.purpose.str.startswith("instructor"),
          "confirm": conv.purpose.str.contains("confirming"),
          "correct": conv.purpose.str.contains("correct the wrong")}
T = {k: {v: np.sort(g.start.values) for v, g in conv[m].groupby("video")} for k, m in SPEECH.items()}
vids = acts.loc[acts.kind == "self", "video"].unique()
A = acts[acts.video.isin(vids) & acts.kind.isin(["self", "correct"])].copy()
A = A[~((A.kind == "self") & (A.verb == "drop"))]
mist = acts[acts.video.isin(vids) & acts.kind.isin(["self", "instructor", "other"]) & (acts.correctness != "Correct Action")]
MW = {v: (g.start.values, g.end.values, g.index.values) for v, g in mist.groupby("video")}


def contaminated(df, W):
    out = np.zeros(len(df), bool)
    for i, r in enumerate(df.itertuples()):
        s, e, idx = MW.get(r.video, (np.empty(0), np.empty(0), np.empty(0)))
        ov = (s <= r.end + W) & (e + W >= r.start) & (idx != r.Index)
        out[i] = ov.any()
    return out


def after(df, d, W):
    res = np.zeros(len(df))
    for i, (v, e) in enumerate(zip(df.video.values, df.end.values)):
        t = d.get(v)
        if t is not None:
            j = np.searchsorted(t, e)
            res[i] = j < len(t) and t[j] <= e + W
    return res


def att(df, keys, col):
    """CEM: within strata having both groups, controls weighted to the treated count. Returns (diff, treated mean, control mean, n_t, n_c)."""
    g = df.groupby(keys + ["kind"])[col].agg(["sum", "count"]).unstack("kind")
    g = g.dropna()
    g = g[(g[("count", "self")] > 0) & (g[("count", "correct")] > 0)]
    nt = g[("count", "self")]
    yt = g[("sum", "self")].sum() / nt.sum()
    yc = ((g[("sum", "correct")] / g[("count", "correct")]) * nt).sum() / nt.sum()
    return yt - yc, yt, yc, int(nt.sum()), int(g[("count", "correct")].sum())


q = np.quantile(A.loc[A.kind == "self", "dur"], np.linspace(0, 1, 11))
A["dbin"] = np.clip(np.searchsorted(q[1:-1], A.dur.values, side="right"), 0, 9)
A = A[(A.dur >= q[0]) & (A.dur <= q[-1])]
rows = []
for W in (3.0, 5.0):
    A["clean"] = ~contaminated(A, W)
    for k, d in T.items():
        A[f"y_{k}"] = after(A, d, W)
    for rule, D in (("all", A), ("no nearby mistake", A[A.clean])):
        V = D.video.unique(); byv = {v: g for v, g in D.groupby("video")}
        for spec, keys in (("A video x duration", ["video", "dbin"]), ("B task x verb x duration", ["task", "verb", "dbin"])):
            for k in T:
                col = f"y_{k}"
                est = att(D, keys, col)
                # vectorised video bootstrap: per (stratum, video) sums, resampled video counts
                st = D.groupby(keys).ngroup().values; vi = pd.Categorical(D.video, categories=V).codes
                ns, nv = st.max() + 1, len(V)
                M = {}
                for kind in ("self", "correct"):
                    m = (D.kind.values == kind)
                    M[kind] = (np.bincount(st[m] * nv + vi[m], weights=D[col].values[m], minlength=ns * nv).reshape(ns, nv),
                               np.bincount(st[m] * nv + vi[m], minlength=ns * nv).reshape(ns, nv).astype(float))
                C = np.stack([np.bincount(rng.integers(0, nv, nv), minlength=nv) for _ in range(1000)], 1).astype(float)
                St, Nt = M["self"][0] @ C, M["self"][1] @ C
                Sc, Nc = M["correct"][0] @ C, M["correct"][1] @ C
                ok = (Nt > 0) & (Nc > 0)
                yc = np.where(ok, Sc / np.where(Nc > 0, Nc, 1), 0)
                bs = ((St * ok).sum(0) - (yc * Nt * ok).sum(0)) / (Nt * ok).sum(0)
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                rows.append(dict(window_s=W, sample=rule, matching=spec, speech=k, self_fixed=est[1], matched_correct=est[2],
                                 diff=est[0], ci_lo=lo, ci_hi=hi, n_self=est[3], n_correct=est[4]))
                print({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in rows[-1].items()}, flush=True)
df = pd.DataFrame(rows)
df.to_csv(TABLES / "noticed_matched.csv", index=False)
print(df.round(3).to_string(index=False))
