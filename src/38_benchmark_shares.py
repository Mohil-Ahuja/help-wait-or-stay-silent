"""How much of ProAssist's benchmark sits on self-fixed mistakes?  For every HoloAssist streaming run in the
released eval zips: share of reference utterances, of matched reference utterances, and of model utterances
that fall inside [start, end+3 s] of self-fixed vs instructor-fixed mistakes (all, and without 'drop').
Run with python -I."""
import json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

POST = 3.0
acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet")
acts["kind"] = np.select([acts.correctness.str.contains("by instructor", na=False),
                          acts.correctness.str.contains("by student", na=False)], ["instr", "self"], "other")
W = {v: g for v, g in acts[acts.kind != "other"].groupby("video")}


def inwin(v, ts, kind, nodrop):
    g = W.get(v)
    if g is None or len(ts) == 0:
        return np.zeros(len(ts), bool)
    g = g[g.kind == kind]
    if nodrop:
        g = g[g.verb != "drop"]
    if len(g) == 0:
        return np.zeros(len(ts), bool)
    return ((ts[None] >= g.start.values[:, None]) & (ts[None] <= g.end.values[:, None] + POST)).any(0)


rows = []
for zf in sorted((DATA / "external" / "proassist_eval").glob("eval_I*.zip")):
    z = zipfile.ZipFile(zf)
    runs = sorted({n.split("/results/")[0] for n in z.namelist()
                   if n.startswith("eval/holoassist") and "/stream/" in n and "/results/" in n and n.endswith(".json")})
    for run in runs:
        recs = []
        for n in z.namelist():
            if n.startswith(run + "/results/") and n.endswith(".json"):
                d = json.loads(z.read(n))
                if "metadata" not in d:
                    continue
                P, mr = d["predictions"], d["match_result"]
                recs.append(dict(v=d["metadata"]["video_uid"],
                                 gen=np.array([p["timestamp_in_stream"] for p in P if p["gen"]]),
                                 ref=np.array([p["timestamp_in_stream"] for p in P if p["ref"]]),
                                 mref=np.array([m[1]["timestamp_in_stream"] for m in mr["matched"]])))
        if not recs:
            continue
        r = dict(model=zf.stem[5:], run=run.split("/")[1].replace("holoassist-", "") + "/" + run.split("/")[3].split("-")[0],
                 videos=len({x["v"] for x in recs}))
        for key in ("ref", "mref", "gen"):
            tot = sum(len(x[key]) for x in recs)
            for kind in ("self", "instr"):
                for nd in (False, True):
                    r[f"{key}_share_{kind}{'_nodrop' if nd else ''}"] = sum(inwin(x["v"], x[key], kind, nd).sum() for x in recs) / max(tot, 1)
        rows.append(r)
        print(pd.DataFrame([r]).round(4).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv(TABLES / "benchmark_shares.csv", index=False)
print("saved", len(rows))
