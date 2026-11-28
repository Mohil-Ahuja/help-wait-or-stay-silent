"""Exports every session of the main released run (ProAssist I5, HoloAssist klg_test, notalk 0.3) for the
session-replay demo: annotated mistakes (who fixed them), the real instructor's utterances, the model's
utterances, and what the deployable gate does (onset-only predictor, CAUSAL=1: verb, noun, time in session,
earlier mistakes; out-of-fold by session; tau 0.5).  No selection: all sessions in the run are exported.
Output: results/demo/replay.json.  Run with python -I from the project folder."""
import importlib.util, json, os, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

os.environ["CAUSAL"] = "1"
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("gate", HERE / "37_silence_gate.py")
G = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1] + ["0"]; spec.loader.exec_module(G)
from config import DATA, RESULTS

POST, TAU = 3.0, 0.5
RUN = "eval/holoassist-dialog-klg_test_L0_I5/stream/notalk0.3-maxlen_4k"
ZF = DATA / "external" / "proassist_eval" / "eval_I5.zip"
conv = pd.read_parquet(DATA / "processed" / "holo_conv.parquet")
VLEN = G.acts.groupby("video").end.max()

z = zipfile.ZipFile(ZF); gen = {}
for n in z.namelist():
    if n.startswith(RUN + "/results/") and n.endswith(".json"):
        d = json.loads(z.read(n))
        if "metadata" not in d:
            continue
        v = d["metadata"]["video_uid"]
        for p in d["predictions"]:
            if p["gen"]:
                gen.setdefault(v, {})[round(p["timestamp_in_stream"], 2)] = p["gen"]

out = []
for v in sorted(gen):
    m = G.W.get(v)
    if m is None:
        continue
    ts = np.array(sorted(gen[v]))
    gated = m[m.p_session > TAU]
    muted = ((ts[None] >= gated.start.values[:, None]) & (ts[None] <= gated.end.values[:, None] + POST)).any(0) \
        if len(gated) else np.zeros(len(ts), bool)
    mist = []
    for r in m.itertuples():
        spoke = ((ts >= r.start) & (ts <= r.end + POST))
        mist.append(dict(s=round(r.start, 2), e=round(r.end, 2), verb=r.verb, noun=r.noun, kind=r.kind,
                         p=round(float(r.p_session), 3), gate=bool(r.p_session > TAU),
                         spoke=bool(spoke.any()), spoke_after=bool((spoke & ~muted).any())))
    c = conv[conv.video == v].sort_values("start")
    out.append(dict(
        id=v, task=m.task.iloc[0], dur=round(float(VLEN.get(v, ts.max() if len(ts) else 0)), 1),
        mistakes=mist,
        instr=[dict(t=round(x.start, 2), text=x.text, who=x.purpose.split("-")[0], what=x.purpose.split("_")[-1])
               for x in c.itertuples()],
        model=[dict(t=float(t), text=gen[v][t], muted=bool(mu)) for t, mu in zip(ts, muted)]))

# headline counts over all exported sessions (one record per session, unlike the metric which counts samples)
k = pd.DataFrame([dict(kind=x["kind"], spoke=x["spoke"], after=x["spoke_after"]) for s in out for x in s["mistakes"]])
summ = k.groupby("kind")[["spoke", "after"]].agg(["sum", "count"])
print(len(out), "sessions;", sum(len(s["model"]) for s in out), "model utterances")
print(summ)
meta = dict(run="ProAssist I5 · HoloAssist klg_test · notalk 0.3", tau=TAU, post=POST,
            predictor="onset-only logistic (verb, noun, time in session, earlier mistakes), out-of-fold by session",
            n_sessions=len(out))
dest = RESULTS / "demo"; dest.mkdir(exist_ok=True)
(dest / "replay.json").write_text(json.dumps(dict(meta=meta, sessions=out), ensure_ascii=False), encoding="utf-8")
print("saved", dest / "replay.json", round((dest / "replay.json").stat().st_size / 1e3), "kB")
