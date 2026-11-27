"""Tests of the weak points of the "Taught to Interrupt" proposal.
T1 Did instructors NOTICE self-fixed mistakes?  Instructor 'confirming' / any utterance in [end, end+5 s]
   after self-fixed mistakes vs after correct actions (placebo) vs after instructor-fixed mistakes.
T2 Could speaking on a self-fixed mistake pay?  Remaining duration of the wrong action at latency L,
   expected saving e * E[max(dur - L, 0)] vs measured interruption costs.
T3 Does the trained model perceive mistakes at all?  Lift of its speech during mistakes over correct
   actions, all streaming runs (from 34's logic).
T4 What does the benchmark reference reward?  Share of the synthetic reference's corrections that fall on
   self-fixed mistakes (a model that stays silent there loses that share of correction recall).
Run with python -I."""
import json, re, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

rng = np.random.default_rng(4)
acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet")
conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
acts["kind"] = np.select([acts.correctness.str.contains("by instructor", na=False),
                          acts.correctness.str.contains("by student", na=False),
                          acts.correctness.eq("Correct Action")], ["instructor", "self", "correct"], "other")
A = acts[acts.kind != "other"].copy()
A["dur"] = A.end - A.start


def times(mask):
    return {v: np.sort(g.start.values) for v, g in conv[mask].groupby("video")}


confirm = times(conv.purpose.str.contains("confirming"))
anyinst = times(conv.purpose.str.startswith("instructor"))
corr = times(conv.purpose.str.contains("correct the wrong"))


def after(d, df, lo=0.0, hi=5.0):
    return np.array([((t := d.get(r.video, np.empty(0))) >= r.end + lo).__and__(t <= r.end + hi).any() for r in df.itertuples()], float)


def vboot_diff(df, col, a, b, B=1000):
    g = df.groupby(["video", "kind"])[col].agg(["sum", "count"]).unstack("kind").fillna(0)
    v = g.index.values
    f = lambda s: s[("sum", a)].sum() / s[("count", a)].sum() - s[("sum", b)].sum() / s[("count", b)].sum()
    return f(g), *np.percentile([f(g.loc[v[rng.integers(0, len(v), len(v))]]) for _ in range(B)], [2.5, 97.5])


# ---------- T1 ----------
# placebo: correct actions matched on duration quartile to self-fixed mistakes, in the same videos
vids = A[A.kind == "self"].video.unique()
S = A[A.video.isin(vids)].copy()
q = np.quantile(S[S.kind == "self"].dur, [0, .25, .5, .75, 1])
S = S[(S.dur >= q[0]) & (S.dur <= q[-1])]
for col, d in (("confirm_after", confirm), ("any_after", anyinst), ("corr_after", corr)):
    S[col] = after(d, S)
S["is_drop"] = S.verb.eq("drop")
rows = []
for col in ("confirm_after", "any_after", "corr_after"):
    for sub, df in (("all", S), ("no drop", S[~S.is_drop])):
        r = dict(test="T1 instructor speaks in 5 s after the wrong action ends", measure=col, subset=sub)
        for k in ("self", "instructor", "correct"):
            r[k] = df.loc[df.kind == k, col].mean()
        e, lo, hi = vboot_diff(df, col, "self", "correct")
        r["self_minus_correct"] = e; r["ci"] = f"{lo:.3f} to {hi:.3f}"
        rows.append(r)
t1 = pd.DataFrame(rows)
print(t1.round(3).to_string(index=False))

# ---------- T2 ----------
EFF = 0.28
COSTS = [0.46, 1.0, 1.7, 3.64]
rows = []
for k in ("self", "instructor"):
    dd = A.loc[A.kind == k, "dur"].values
    for L in (0.5, 1.0, 1.8):
        rem = np.clip(dd - L, 0, None)
        r = dict(kind=k, latency=L, n=len(dd), median_dur=np.median(dd), share_ongoing=np.mean(dd > L),
                 mean_remaining=rem.mean(), saving_eff028=EFF * rem.mean(), saving_eff1=rem.mean())
        for c in COSTS:
            r[f"net_c{c}"] = EFF * rem.mean() - c
        rows.append(r)
t2 = pd.DataFrame(rows)
print(t2.round(2).to_string(index=False))

# ---------- T3 ----------
EV = DATA / "external" / "proassist_eval"
POST = 3.0
rows = []
for zf in sorted(EV.glob("eval_I*.zip")):
    z = zipfile.ZipFile(zf); grp = defaultdict(list)
    for n in z.namelist():
        if n.startswith("eval/holoassist") and "/stream/" in n and "/results/" in n and n.endswith(".json"):
            grp[n.split("/results/")[0]].append(n)
    for run, files in grp.items():
        gen, ref = defaultdict(list), defaultdict(list)
        for f in files:
            d = json.loads(z.read(f))
            if "metadata" not in d:
                continue
            v = d["metadata"]["video_uid"]; P = d["predictions"]
            gen[v].append(np.array([p["timestamp_in_stream"] for p in P if p["gen"]]))
            ref[v].append(np.array([p["timestamp_in_stream"] for p in P if p["ref"]]))
        if not gen:
            continue
        sub = A[A.video.isin(gen)]
        def hit(dct, r):
            return np.mean([((t >= r.start) & (t <= r.end + POST)).any() for t in dct[r.video]])
        sg = np.array([hit(gen, r) for r in sub.itertuples()]); sr = np.array([hit(ref, r) for r in sub.itertuples()])
        kd = sub.kind.values
        mis = np.isin(kd, ["self", "instructor"])
        from sklearn.metrics import roc_auc_score
        rows.append(dict(model=zf.stem[5:], run=run.split("/")[1] + "/" + run.split("/")[3].split("-")[0],
                         model_mistake=sg[mis].mean(), model_correct=sg[kd == "correct"].mean(),
                         model_lift=sg[mis].mean() / sg[kd == "correct"].mean(),
                         model_auc_mistake_vs_correct=roc_auc_score(mis, sg),
                         ref_lift=sr[mis].mean() / sr[kd == "correct"].mean(),
                         ref_auc_mistake_vs_correct=roc_auc_score(mis, sr),
                         model_auc_instr_vs_self=roc_auc_score(kd[mis] == "instructor", sg[mis])))
t3 = pd.DataFrame(rows).sort_values(["model", "run"])
print(t3.round(3).to_string(index=False))

# ---------- T4 ----------
au = pd.read_csv(TABLES / "proassist_audit_filtered_mistakes.csv")
# expected synthetic corrections landing on each kind (syn_hit is the per-dialogue probability)
w = au.groupby("who").syn_hit.sum()
t4 = pd.DataFrame([dict(test="T4", ref_corrections_on_selffixed=w.get("self-corrected", 0),
                        ref_corrections_on_instrfixed=w.get("instructor-corrected", 0),
                        share_on_selffixed=w.get("self-corrected", 0) / (w.get("self-corrected", 0) + w.get("instructor-corrected", 0)))])
print(t4.round(3).to_string(index=False))
with open(TABLES / "critique_tests.txt", "w") as fh:
    for name, t in (("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4)):
        fh.write(f"== {name}\n{t.round(3).to_string(index=False)}\n\n")
t1.to_csv(TABLES / "critique_T1_noticed.csv", index=False); t2.to_csv(TABLES / "critique_T2_value.csv", index=False)
t3.to_csv(TABLES / "critique_T3_perception.csv", index=False)
