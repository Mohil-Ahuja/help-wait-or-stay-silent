"""Does the trained ProAssist model (released eval outputs, 594zyc/ProAssist-Model-L4096-I{1,5,10}) inherit the
training data's blindness to who fixes a mistake?  For every HoloAssist val/test run in the eval zips:
P(model speaks within [start, end+3 s]) for instructor-corrected vs self-corrected mistakes, plus a placebo of
correct actions with matched duration, plus utterances per hour. Real instructors and the reference (synthetic)
dialogue are scored the same way. Run with python -I."""
import json, re, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

EV = DATA / "external" / "proassist_eval"
POST = 3.0
CORR_TXT = re.compile(r"\b(no[,.!]|not that|not those|wrong|instead|actually|wait[,.!]|careful|stop|other way|"
                      r"the other|try again|incorrect|mistake|don't)\b", re.I)
acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet")
conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
acts["kind"] = np.select([acts.correctness.str.contains("by instructor", na=False),
                          acts.correctness.str.contains("by student", na=False),
                          acts.correctness.eq("Correct Action")], ["instructor", "self", "correct"], "other")
inst = {v: g.start.values for v, g in conv[conv.purpose.str.startswith("instructor")].groupby("video")}


def score(times, videos):
    """times: dict video -> list of arrays (one per sample). Returns P(speak in window) per kind + rate/h."""
    a = acts[acts.video.isin(videos) & acts.kind.isin(["instructor", "self", "correct"])]
    out = defaultdict(list)
    for r in a.itertuples():
        for t in times.get(r.video, []):
            out[r.kind].append(bool(((t >= r.start) & (t <= r.end + POST)).any()))
    res = {k: np.mean(v) for k, v in out.items()}
    res["n_instr"], res["n_self"] = len(out["instructor"]) , len(out["self"])
    return res


rows = []
for zf in sorted(EV.glob("eval_I*.zip")):
    model = zf.stem.replace("eval_", "")
    z = zipfile.ZipFile(zf)
    runs = defaultdict(list)
    for n in z.namelist():
        if n.startswith("eval/holoassist") and "/results/" in n and n.endswith(".json"):
            runs[n.split("/results/")[0]].append(n)
    for run, files in sorted(runs.items()):
        _, ds, mode, thr = run.split("/")
        gen, gen_c, ref, dur = defaultdict(list), defaultdict(list), defaultdict(list), {}
        for f in files:
            d = json.loads(z.read(f))
            if "metadata" not in d:
                continue
            v = d["metadata"]["video_uid"]
            P = d["predictions"]
            ts = np.array([p["timestamp_in_stream"] for p in P])
            g = np.array([bool(p["gen"]) for p in P]); gc = np.array([bool(p["gen"]) and bool(CORR_TXT.search(p["gen"])) for p in P])
            rf = np.array([bool(p["ref"]) for p in P])
            gen[v].append(ts[g]); gen_c[v].append(ts[gc]); ref[v].append(ts[rf]); dur[v] = ts.max() - ts.min()
        vids = set(gen)
        if not vids:
            continue
        hours = sum(dur.values()) / 3600
        nrep = np.mean([len(x) for x in gen.values()])
        sg, sc, sr = score(gen, vids), score(gen_c, vids), score(ref, vids)
        si = score({v: [inst.get(v, np.empty(0))] for v in vids}, vids)
        rows.append(dict(model=model, set=ds.replace("holoassist-", ""), mode=mode, threshold=thr.split("-")[0],
                         videos=len(vids), hours=round(hours, 1),
                         model_utt_per_h=sum(len(x) for l in gen.values() for x in l) / hours / nrep,
                         ref_utt_per_h=sum(len(x) for l in ref.values() for x in l) / hours / nrep,
                         instr_utt_per_h=sum(len(inst.get(v, [])) for v in vids) / hours,
                         model_instr=sg.get("instructor"), model_self=sg.get("self"), model_placebo=sg.get("correct"),
                         modelcorr_instr=sc.get("instructor"), modelcorr_self=sc.get("self"), modelcorr_placebo=sc.get("correct"),
                         ref_instr=sr.get("instructor"), ref_self=sr.get("self"), ref_placebo=sr.get("correct"),
                         real_instr=si.get("instructor"), real_self=si.get("self"), real_placebo=si.get("correct"),
                         n_instr=si["n_instr"], n_self=si["n_self"]))
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1))
df = pd.DataFrame(rows)
df.to_csv(TABLES / "proassist_model.csv", index=False)
