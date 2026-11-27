"""Inference for 33: per-mistake data for every streaming run, video-cluster bootstrap CIs, a check without
'drop', and the operating-point figure (P speak | instructor-fixed) vs (P speak | self-fixed).
Run with python -I."""
import json, re, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES, FIGURES

EV = DATA / "external" / "proassist_eval"
POST = 3.0
CORR_TXT = re.compile(r"\b(no[,.!]|not that|not those|wrong|instead|actually|wait[,.!]|careful|stop|other way|"
                      r"the other|try again|incorrect|mistake|don't)\b", re.I)
rng = np.random.default_rng(3)
acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet")
conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
acts["kind"] = np.select([acts.correctness.str.contains("by instructor", na=False),
                          acts.correctness.str.contains("by student", na=False)], ["instructor", "self"], "other")
M = acts[acts.kind != "other"].reset_index(drop=True)
inst = {v: g.start.values for v, g in conv[conv.purpose.str.startswith("instructor")].groupby("video")}
icorr = {v: g.start.values for v, g in conv[conv.purpose.str.contains("correct the wrong")].groupby("video")}


def hits(times_list, r):
    return np.mean([((t >= r.start) & (t <= r.end + POST)).any() for t in times_list]) if times_list else np.nan


def per_mistake(gen, genc):
    m = M[M.video.isin(gen)].copy()
    m["speak"] = [hits(gen[r.video], r) for r in m.itertuples()]
    m["corr"] = [hits(genc[r.video], r) for r in m.itertuples()]
    m["real_speak"] = [hits([inst.get(r.video, np.empty(0))], r) for r in m.itertuples()]
    m["real_corr"] = [hits([icorr.get(r.video, np.empty(0))], r) for r in m.itertuples()]
    return m


def gap_ci(m, col, B=2000):
    g = m.groupby(["video", "kind"])[col].agg(["sum", "count"]).unstack("kind").fillna(0)
    v = g.index.values
    est = lambda s: s[("sum", "instructor")].sum() / s[("count", "instructor")].sum() - s[("sum", "self")].sum() / s[("count", "self")].sum()
    bs = [est(g.loc[v[rng.integers(0, len(v), len(v))]]) for _ in range(B)]
    return est(g), *np.percentile(bs, [2.5, 97.5])


runs = []
for zf in sorted(EV.glob("eval_I*.zip")):
    z = zipfile.ZipFile(zf)
    grp = defaultdict(list)
    for n in z.namelist():
        if n.startswith("eval/holoassist") and "/stream/" in n and "/results/" in n and n.endswith(".json"):
            grp[n.split("/results/")[0]].append(n)
    for run, files in grp.items():
        gen, genc = defaultdict(list), defaultdict(list)
        for f in files:
            d = json.loads(z.read(f))
            if "metadata" not in d:
                continue
            v = d["metadata"]["video_uid"]
            P = d["predictions"]
            gen[v].append(np.array([p["timestamp_in_stream"] for p in P if p["gen"]]))
            genc[v].append(np.array([p["timestamp_in_stream"] for p in P if p["gen"] and CORR_TXT.search(p["gen"])]))
        if gen:
            _, ds, _, thr = run.split("/")
            runs.append((zf.stem[5:], ds.replace("holoassist-", ""), thr.split("-")[0], dict(gen), dict(genc)))

rows, pts = [], []
for model, ds, thr, gen, genc in runs:
    m = per_mistake(gen, genc)
    r = dict(model=model, set=ds, threshold=thr, n_instr=(m.kind == "instructor").sum(), n_self=(m.kind == "self").sum())
    for col in ("speak", "corr", "real_speak", "real_corr"):
        r[f"{col}_instr"] = m.loc[m.kind == "instructor", col].mean(); r[f"{col}_self"] = m.loc[m.kind == "self", col].mean()
    primary = model == "I5" and ds.startswith("dialog-klg_test") and thr == "notalk0.3"
    if primary or (model == "I5" and thr == "notalk0.3"):
        for col in ("speak", "corr", "real_speak", "real_corr"):
            e, lo, hi = gap_ci(m, col); r[f"{col}_gap"] = e; r[f"{col}_gap_ci"] = f"{lo:.2f} to {hi:.2f}"
        nd = m[m.verb != "drop"]
        for col in ("speak", "corr"):
            e, lo, hi = gap_ci(nd, col); r[f"{col}_gap_nodrop"] = e; r[f"{col}_gap_nodrop_ci"] = f"{lo:.2f} to {hi:.2f}"
    rows.append(r)
    pts.append((model, ds, thr, r["speak_self"], r["speak_instr"], r["real_speak_self"], r["real_speak_instr"]))
df = pd.DataFrame(rows).sort_values(["model", "set", "threshold"])
df.to_csv(TABLES / "proassist_model_stats.csv", index=False)
cols = [c for c in df.columns if "gap" in c]
print(df[df[cols[0]].notna()][["model", "set", "threshold"] + cols].round(3).to_string(index=False))

# figure: operating points
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="cannot tell the two apart")
col = {"I1": "#6C8EBF", "I5": "#2F5D9E", "I10": "#0B2E5C"}
for model in ("I1", "I5", "I10"):
    p = [x for x in pts if x[0] == model]
    ax.scatter([x[3] for x in p], [x[4] for x in p], s=26, color=col[model], alpha=.8, label=f"ProAssist model {model} (each speaking threshold)")
real = [(x[5], x[6]) for x in pts]
ax.scatter([np.mean([a for a, _ in real])], [np.mean([b for _, b in real])], marker="*", s=260, color="#C0392B", zorder=5,
           label="real HoloAssist instructors")
ax.set_xlabel("P(speaks during a mistake the person fixed alone)")
ax.set_ylabel("P(speaks during a mistake the instructor had to fix)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.legend(loc="lower right", fontsize=7.5, frameon=False)
ax.set_title("Trained assistants speak regardless of who will fix the mistake", fontsize=10)
fig.tight_layout(); fig.savefig(FIGURES / "proassist_operating_points.png", dpi=200)
print("saved figure")
