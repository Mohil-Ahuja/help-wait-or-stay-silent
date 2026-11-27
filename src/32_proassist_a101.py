"""Replication of the ProAssist audit on Assembly101 (Sener et al. 2022), where no one was ever helped:
every mistake was handled by the builder alone. Mistakes are read from the generator's own input
(coarse steps marked "(mistake: ...)" in all_step_descriptions), so the clock is exact.
Placebo: correct steps in the same videos. Run with python -I."""
import json, re, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

ZIP = DATA / "external" / "proassist" / "a101_generated_dialogs.zip"
STEP = re.compile(r"^\[(\d+\.?\d*)s-(\d+\.?\d*)s\] (.*)$")
rng = np.random.default_rng(2)
z = zipfile.ZipFile(ZIP)
steps, rows = [], []
for split in ("train", "val", "test"):
    for d in json.loads(z.read(f"generated_dialogs/{split}_filtered.json")):
        v = d["video_uid"]
        if not v.startswith("assembly_"):
            continue
        for line in d["parsed_video_anns"]["all_step_descriptions"].split("\n"):
            mm = STEP.match(line.strip())
            if mm:
                a, b, txt = float(mm.group(1)), float(mm.group(2)), mm.group(3)
                steps.append(dict(video=v, start=a, end=b, mistake="(mistake" in txt, text=txt))
        for k, c in enumerate(d["conversations"]):
            for t in c["conversation"]:
                if t["role"] == "assistant":
                    rows.append((v, k, float(t["time"]), "correction" in (t.get("labels") or "")))
st = pd.DataFrame(steps)
syn = pd.DataFrame(rows, columns=["video", "dlg", "time", "is_corr"])
ndlg = syn.groupby("video").dlg.nunique()
st = st[st.video.isin(ndlg.index)]
by_c = {(v, k): g.time.values for (v, k), g in syn[syn.is_corr].groupby(["video", "dlg"])}
by_a = {(v, k): g.time.values for (v, k), g in syn.groupby(["video", "dlg"])}


def rate(df, d, post=3.0):
    return np.array([np.mean([((t := d.get((r.video, k), np.empty(0))) >= r.start).__and__(t <= r.end + post).any()
                              for k in range(ndlg[r.video])]) for r in df.itertuples()])


st["dur"] = st.end - st.start
st["syn_corr"] = rate(st, by_c)
st["syn_any"] = rate(st, by_a)
# placebo matched on duration: correct steps in the same duration range
mis, cor = st[st.mistake], st[~st.mistake]
bins = np.quantile(mis.dur, [0, .25, .5, .75, 1.0])
cor = cor[(cor.dur >= bins[0]) & (cor.dur <= bins[-1])]
w = np.histogram(mis.dur, bins)[0] / np.maximum(np.histogram(cor.dur, bins)[0], 1)
cor = cor.assign(wt=w[np.clip(np.digitize(cor.dur, bins[1:-1]), 0, 3)])


def vboot(B=2000):
    vids = st.video.unique()
    gm = mis.groupby("video").syn_corr.agg(["sum", "count"])
    gc = cor.assign(x=cor.syn_corr * cor.wt).groupby("video").agg(s=("x", "sum"), c=("wt", "sum"))
    out = []
    for _ in range(B):
        s = vids[rng.integers(0, len(vids), len(vids))]
        a = gm.reindex(s).dropna(); b = gc.reindex(s).dropna()
        out.append(a["sum"].sum() / a["count"].sum() - b.s.sum() / b.c.sum())
    return np.percentile(out, [2.5, 97.5])


lo, hi = vboot()
res = pd.DataFrame([dict(videos=st.video.nunique(), dialogues=int(ndlg.sum()), hours=None,
                         mistakes=len(mis), synthetic_corrects_mistake=mis.syn_corr.mean(),
                         synthetic_corrects_correct_step=np.average(cor.syn_corr, weights=cor.wt),
                         diff_ci=f"{lo:.2f} to {hi:.2f}", synthetic_speaks_during_mistake=mis.syn_any.mean(),
                         corrections_per_h=syn.is_corr.sum() / (st.groupby('video').end.max().sum() / 3600 * ndlg.mean()))])
print(res.round(3).T.to_string(header=False))
res.to_csv(TABLES / "proassist_a101.csv", index=False)
