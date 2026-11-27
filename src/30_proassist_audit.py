"""Audit of ProAssist's synthetic training dialogues (Zhang et al., EMNLP 2025) against the real
HoloAssist instructors they were generated from (Wang et al. 2023).

Question: when an LLM writes the "assistant" side of a task dialogue, does it speak as often as a real
instructor, and does it correct the mistakes that real instructors left for the person to fix?

Inputs  data/external/proassist/holo_generated_dialogs.zip  (10 synthetic dialogues per HoloAssist video)
        data/processed/holo_actions.parquet, holo_conv.parquet  (holoassist_parse.py)
Output  results/tables/proassist_audit_*.csv
Run with python -I (downloaded data)."""
import json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

ZIP = DATA / "external" / "proassist" / "holo_generated_dialogs.zip"
WIN_AFTER = 3.0          # a correction counts for a mistake if it falls in [start, end + 3 s]
rng = np.random.default_rng(0)


SOURCE = sys.argv[1] if len(sys.argv) > 1 else "filtered"   # "filtered" = the sets ProAssist trains/tests on


def _docs(z):
    if SOURCE == "filtered":
        for split in ("train", "val", "test"):
            for d in json.loads(z.read(f"generated_dialogs/{split}_filtered.json")):
                yield split, d
    else:
        for n in z.namelist():
            if n.endswith(".json") and n.count("/") == 2:
                yield n.split("/")[1], json.loads(z.read(n))


def load_synth():
    z = zipfile.ZipFile(ZIP)
    rows, meta = [], []
    for split, d in _docs(z):
        if "video_uid" not in d:
            continue
        vid = d["video_uid"]
        meta.append(dict(video=vid, split=split, duration=d["parsed_video_anns"]["duration"]))
        for k, c in enumerate(d["conversations"]):
            for t in c["conversation"]:
                if t["role"] != "assistant":
                    continue
                lab = t.get("labels") or ""
                rows.append(dict(video=vid, dlg=k, user_type=c["user_type"], time=float(t["time"]),
                                 correction="correction" in lab, initiative=lab.startswith("initiative"),
                                 text=t["content"]))
    return pd.DataFrame(rows), pd.DataFrame(meta).drop_duplicates("video")


def main():
    syn, meta = load_synth()
    acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet")
    conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
    vids = set(meta.video) & set(acts.video)
    meta = meta[meta.video.isin(vids)]
    syn, acts, conv = (x[x.video.isin(vids)] for x in (syn, acts, conv))
    ndlg = syn.groupby("video").dlg.nunique()
    print("videos", len(vids), "synthetic dialogues", int(ndlg.sum()), "hours", round(meta.duration.sum() / 3600, 1))

    # alignment check: first real instructor utterance vs first synthetic assistant turn
    inst = conv[conv.purpose.str.startswith("instructor")]
    real_corr = conv[conv.purpose.str.contains("correct the wrong action")]

    # ---------- 1. how much does each speaker talk ----------
    hours = meta.set_index("video").duration / 3600
    real_rate = inst.groupby("video").size().reindex(meta.video, fill_value=0) / hours
    real_corr_rate = real_corr.groupby("video").size().reindex(meta.video, fill_value=0) / hours
    s_per = syn.groupby(["video", "dlg", "user_type"]).agg(n=("time", "size"), nc=("correction", "sum")).reset_index()
    s_per["h"] = s_per.video.map(hours)
    rate = pd.DataFrame(dict(
        speaker=["real instructor", "synthetic (all)"] + [f"synthetic ({u})" for u in sorted(s_per.user_type.unique())],
        utterances_per_h=[(inst.groupby("video").size().sum()) / hours.sum(), s_per.n.sum() / s_per.h.sum()]
        + [g.n.sum() / g.h.sum() for _, g in sorted(s_per.groupby("user_type"))],
        corrections_per_h=[len(real_corr) / hours.sum(), s_per.nc.sum() / s_per.h.sum()]
        + [g.nc.sum() / g.h.sum() for _, g in sorted(s_per.groupby("user_type"))]))
    print(rate.round(1).to_string(index=False))
    rate.to_csv(TABLES / f"proassist_audit_{SOURCE}_rates.csv", index=False)

    # ---------- 2. which mistakes get corrected ----------
    m = acts[acts.correctness.str.startswith("Wrong Action", na=False)].copy()
    m["who"] = np.where(m.correctness.str.contains("instructor"), "instructor-corrected",
                        np.where(m.correctness.str.contains("student"), "self-corrected", "not corrected"))
    m["w0"], m["w1"] = m.start, m.end + WIN_AFTER

    def hit(times_by_vid, row):
        t = times_by_vid.get(row.video)
        if t is None or len(t) == 0:
            return False, np.nan
        sel = t[(t >= row.w0) & (t <= row.w1)]
        return (len(sel) > 0), (sel.min() - row.start if len(sel) else np.nan)

    rc = {v: g.start.values for v, g in real_corr.groupby("video")}
    out = []
    sc = syn[syn.correction]
    sc_by = {(v, k): g.time.values for (v, k), g in sc.groupby(["video", "dlg"])}
    for r in m.itertuples():
        h, lat = hit(rc, r)
        ks = range(ndlg.get(r.video, 0))
        hits, lats = [], []
        for k in ks:
            t = sc_by.get((r.video, k), np.array([]))
            sel = t[(t >= r.w0) & (t <= r.w1)]
            hits.append(len(sel) > 0)
            if len(sel):
                lats.append(sel.min() - r.start)
        out.append(dict(video=r.video, task=r.task, who=r.who, start=r.start, verb=r.verb, noun=r.noun, dur=r.end - r.start, real_hit=h, real_lat=lat,
                        syn_hit=np.mean(hits) if hits else np.nan, syn_lat=np.median(lats) if lats else np.nan))
    mm = pd.DataFrame(out)
    mm.to_csv(TABLES / f"proassist_audit_{SOURCE}_mistakes.csv", index=False)

    def boot(df, col, B=2000):
        g = df.groupby("video")[col].agg(["sum", "count"])
        vals = []
        for _ in range(B):
            s = g.iloc[rng.integers(0, len(g), len(g))]
            vals.append(s["sum"].sum() / s["count"].sum())
        return np.percentile(vals, [2.5, 97.5])

    rows = []
    for who, g in mm.groupby("who"):
        g = g.dropna(subset=["syn_hit"])
        lo, hi = boot(g, "syn_hit")
        rlo, rhi = boot(g.assign(real_hit=g.real_hit.astype(float)), "real_hit")
        rows.append(dict(mistakes=who, n=len(g), videos=g.video.nunique(),
                         real_instructor_corrects=g.real_hit.mean(), real_ci=f"{rlo:.2f}-{rhi:.2f}",
                         synthetic_corrects=g.syn_hit.mean(), syn_ci=f"{lo:.2f}-{hi:.2f}",
                         real_median_latency=g.real_lat.median(), syn_median_latency=g.syn_lat.median()))
    tab = pd.DataFrame(rows)
    print(tab.round(3).to_string(index=False))
    tab.to_csv(TABLES / f"proassist_audit_{SOURCE}_by_who.csv", index=False)

    # ---------- 3. synthetic corrections with no mistake nearby ----------
    win = {v: g[["w0", "w1"]].values for v, g in m.groupby("video")}

    def near(v, t):
        w = win.get(v)
        return False if w is None else bool(((t >= w[:, 0]) & (t <= w[:, 1])).any())

    sc = sc.assign(near_mistake=[near(v, t) for v, t in zip(sc.video, sc.time)])
    rc2 = real_corr.assign(near_mistake=[near(v, t) for v, t in zip(real_corr.video, real_corr.start)])
    ph = pd.DataFrame(dict(speaker=["real instructor", "synthetic"],
                           corrections=[len(rc2), len(sc)],
                           share_near_annotated_mistake=[rc2.near_mistake.mean(), sc.near_mistake.mean()]))
    print(ph.round(3).to_string(index=False))
    ph.to_csv(TABLES / f"proassist_audit_{SOURCE}_phantom.csv", index=False)


if __name__ == "__main__":
    main()
