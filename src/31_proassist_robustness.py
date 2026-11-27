"""Robustness checks for 30_proassist_audit.py (filtered ProAssist sets vs real HoloAssist instructors).
1 clock alignment, 2 within-video paired contrast, 3 window sensitivity, 4 duration strata,
5 without 'drop', 6 text-based correction detector, 7 did the generator see each mistake marked ERROR.
Run with python -I."""
import json, re, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

ZIP = DATA / "external" / "proassist" / "holo_generated_dialogs.zip"
rng = np.random.default_rng(1)
CORR_TXT = re.compile(r"\b(no[,.!]|not that|not those|wrong|instead|actually|wait[,.!]|careful|stop|other way|"
                      r"the other|try again|incorrect|mistake|don't)\b", re.I)

z = zipfile.ZipFile(ZIP)
syn, desc = [], {}
for split in ("train", "val", "test"):
    for d in json.loads(z.read(f"generated_dialogs/{split}_filtered.json")):
        v = d["video_uid"]
        desc[v] = d["parsed_video_anns"]["all_step_descriptions"]
        for k, c in enumerate(d["conversations"]):
            for t in c["conversation"]:
                if t["role"] == "assistant":
                    lab = t.get("labels") or ""
                    syn.append((v, k, float(t["time"]), "correction" in lab, bool(CORR_TXT.search(t["content"]))))
syn = pd.DataFrame(syn, columns=["video", "dlg", "time", "corr", "corr_txt"])
ndlg = syn.groupby("video").dlg.nunique()
acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet")
conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
V = set(ndlg.index) & set(acts.video)
m = acts[acts.correctness.str.startswith("Wrong Action, corrected", na=False) & acts.video.isin(V)].copy()
m["who"] = np.where(m.correctness.str.contains("instructor"), "instructor", "self")
real_corr = conv[conv.purpose.str.contains("correct the wrong action") & conv.video.isin(V)]
inst_any = conv[conv.purpose.str.startswith("instructor") & conv.video.isin(V)]

by = {}
for col in ("corr", "corr_txt", "any"):
    s = syn if col == "any" else syn[syn[col]]
    by[col] = {(v, k): g.time.values for (v, k), g in s.groupby(["video", "dlg"])}
rc = {v: g.start.values for v, g in real_corr.groupby("video")}
ri = {v: g.start.values for v, g in inst_any.groupby("video")}


def rate(df, col="corr", pre=0.0, post=3.0):
    out = np.zeros(len(df))
    for i, r in enumerate(df.itertuples()):
        a, b = r.start - pre, r.end + post
        hits = [((t := by[col].get((r.video, k), np.empty(0))) >= a).__and__(t <= b).any() for k in range(ndlg[r.video])]
        out[i] = np.mean(hits)
    return out


def real(df, d, pre=0.0, post=3.0):
    return np.array([((t := d.get(r.video, np.empty(0))) >= r.start - pre).__and__(t <= r.end + post).any() for r in df.itertuples()], float)


def vboot(df, col, B=2000):
    g = df.groupby(["video", "who"])[col].agg(["sum", "count"]).unstack("who")
    vids = g.index.values
    vals = []
    for _ in range(B):
        s = g.loc[vids[rng.integers(0, len(vids), len(vids))]]
        r = (s["sum"].sum() / s["count"].sum())
        vals.append(r["instructor"] - r["self"])
    return np.percentile(vals, [2.5, 97.5])


rows = []


def report(name, df, col="corr", pre=0.0, post=3.0):
    df = df.copy()
    df["syn"] = rate(df, col, pre, post)
    df["real"] = real(df, rc, pre, post)
    a, b = df[df.who == "instructor"], df[df.who == "self"]
    lo, hi = vboot(df, "syn")
    rlo, rhi = vboot(df, "real")
    rows.append(dict(check=name, n_instr=len(a), n_self=len(b),
                     real_instr=a.real.mean(), real_self=b.real.mean(), real_gap=a.real.mean() - b.real.mean(), real_gap_ci=f"{rlo:.2f} to {rhi:.2f}",
                     syn_instr=a.syn.mean(), syn_self=b.syn.mean(), syn_gap=a.syn.mean() - b.syn.mean(), syn_gap_ci=f"{lo:.2f} to {hi:.2f}"))
    print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1))
    return df


base = report("base: label 'correction', window [start, end+3s]", m)
report("window [start, end]", m, post=0.0)
report("window [start-1s, end+5s]", m, pre=1.0, post=5.0)
report("text-based correction detector", m, col="corr_txt")
report("without verb 'drop'", m[m.verb != "drop"])
both = m.groupby("video").who.nunique()
report("videos with both kinds of mistake", m[m.video.isin(both[both == 2].index)])
m["dq"] = pd.qcut(m.end - m.start, 4, labels=["Q1 short", "Q2", "Q3", "Q4 long"])
for q, g in m.groupby("dq", observed=True):
    report(f"duration {q} ({g.end.sub(g.start).min():.1f}-{g.end.sub(g.start).max():.1f} s)", g)
pd.DataFrame(rows).to_csv(TABLES / "proassist_robustness.csv", index=False)

# any assistant utterance (not only corrections) during the mistake: does the synthetic assistant stay quiet at all?
base["syn_any"] = rate(base, "any")
base["real_any"] = real(base, ri)
print("\nany utterance in window:", base.groupby("who")[["real_any", "syn_any"]].mean().round(3).to_dict())

# clock alignment: offset of nearest synthetic correction to each real correction utterance
offs = []
for r in real_corr.itertuples():
    for k in range(ndlg[r.video]):
        t = by["corr"].get((r.video, k))
        if t is not None and len(t):
            o = t - r.start
            offs.append(o[np.argmin(np.abs(o))])
offs = np.array(offs)
print("clock: nearest synthetic correction to a real one, median offset %.2f s, |offset|<1 s in %.0f%%, <3 s in %.0f%%"
      % (np.median(offs), 100 * np.mean(np.abs(offs) < 1), 100 * np.mean(np.abs(offs) < 3)))

# did the generator's prompt mark each mistake as ERROR?
pat = re.compile(r"\[(\d+\.?\d*)s-(\d+\.?\d*)s\][^\n]*\(ERROR")
err = {v: np.array([float(x.group(1)) for x in pat.finditer(s)]) for v, s in desc.items()}
seen = np.array([(np.abs(err.get(r.video, np.empty(0)) - r.start) < 0.06).any() for r in base.itertuples()])
base["seen"] = seen
print("mistakes marked ERROR in the generator prompt:", base.groupby("who").seen.mean().round(3).to_dict())
print("synthetic correction rate | marked ERROR:", base[base.seen].groupby("who").syn.mean().round(3).to_dict())
pd.DataFrame(dict(stat=["clock_median_offset", "clock_within1s", "clock_within3s"] +
                  [f"seen_ERROR_{k}" for k in ("instructor", "self")] + [f"syn_given_seen_{k}" for k in ("instructor", "self")] +
                  [f"any_utt_real_{k}" for k in ("instructor", "self")] + [f"any_utt_syn_{k}" for k in ("instructor", "self")],
                  value=[np.median(offs), np.mean(np.abs(offs) < 1), np.mean(np.abs(offs) < 3)] +
                  [base[base.who == k].seen.mean() for k in ("instructor", "self")] +
                  [base[base.seen & (base.who == k)].syn.mean() for k in ("instructor", "self")] +
                  [base[base.who == k].real_any.mean() for k in ("instructor", "self")] +
                  [base[base.who == k].syn_any.mean() for k in ("instructor", "self")])).to_csv(TABLES / "proassist_checks.csv", index=False)
