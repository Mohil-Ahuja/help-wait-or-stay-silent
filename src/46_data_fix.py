"""Fix the training data, not just the output: a 'selective' version of ProAssist's synthetic HoloAssist dialogues,
and does a fixed test reference make the benchmark see selectivity?

Written Nov 29 before running.  Uses the who-fixed-it labels the generator had but ignored.
Part 1 - training data (filtered train/val/test sets).  A synthetic assistant turn labelled 'correction' is REMOVED if
  its time falls in [start, end + 3 s] of a mistake the person fixed alone and in no instructor-fixed window.
    fix 'oracle' : true labels (legitimate for data creation: HoloAssist has them)
    fix 'gate'   : onset-only gate, out-of-fold by session, P(self) > 0.5 (what a generator without such labels could do)
  Reported: correction rate on instructor- vs self-fixed mistakes (real instructors 0.78 / 0.03), share of corrections
  that land on self-fixed mistakes, share of corrections < 0.5 s after onset (clairvoyant), turns removed, and how often
  the removed turn is followed by a user turn within 5 s (a reply that would need rewriting).
Part 2 - benchmark.  ProAssist scores a model against the 'talk_some' dialogue of each test video.  We drop the same
  reference turns (oracle fix, corrections only; and a stronger variant: ALL reference speech in self-fixed-only
  windows).  Without re-matching: a match whose reference was dropped becomes an unmatched generation; dropped missed
  references leave the recall denominator (conservative: a freed generation could have matched something else).
  Conditions per run: released model, onset gate (p_session > 0.5), oracle gate, random removal of the same number of
  generations (20 draws).
  Bar B1: with the fixed reference, gate F1 > random F1 by more than 2 draw-SD in >= 30 / 38 runs
          (original reference: gate ~ random, i.e. the benchmark is blind).
Run with python -I from the project folder."""
import importlib.util, json, os, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
os.environ.setdefault("CAUSAL", "1")
spec = importlib.util.spec_from_file_location("gate", HERE / "37_silence_gate.py")
G = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1] + ["0"]; spec.loader.exec_module(G)
from config import DATA, TABLES

POST = 3.0
M = G.M.copy()
ZIP = DATA / "external" / "proassist" / "holo_generated_dialogs.zip"
z = zipfile.ZipFile(ZIP)


def windows(v, which):
    g = G.W.get(v)
    if g is None:
        return np.zeros((0, 2))
    if which == "self_true":
        g = g[g.kind == "self"]
    elif which == "self_gate":
        g = g[g.p_session > 0.5]
    elif which == "instr":
        g = g[g.kind == "instructor"]
    elif which == "nogate":                         # mistakes the gate does NOT silence
        g = g[g.p_session <= 0.5]
    return np.c_[g.start.values, g.end.values + POST]


def inside(t, W):
    t = np.asarray(t, float)
    if len(W) == 0 or len(t) == 0:
        return np.zeros(len(t), bool)
    return ((t[:, None] >= W[None, :, 0]) & (t[:, None] <= W[None, :, 1])).any(1)


def drop_mask(v, t, is_corr, fix):
    """True = this assistant turn is removed by the fix."""
    if fix == "none":
        return np.zeros(len(t), bool)
    if fix == "oracle":
        return is_corr & inside(t, windows(v, "self_true")) & ~inside(t, windows(v, "instr"))
    if fix == "gate":
        return is_corr & inside(t, windows(v, "self_gate")) & ~inside(t, windows(v, "nogate"))
    if fix == "oracle_all":                         # every reference turn in a self-fixed-only window
        return inside(t, windows(v, "self_true")) & ~inside(t, windows(v, "instr"))
    raise ValueError(fix)


# ---------------- Part 1: training data ----------------
def part1():
    turns, dlgs = [], []
    for split in ("train", "val", "test"):
        for d in json.loads(z.read(f"generated_dialogs/{split}_filtered.json")):
            v = d["video_uid"]
            if v not in G.W:
                continue
            for k, c in enumerate(d["conversations"]):
                conv = c["conversation"]
                ut = np.array([float(t["time"]) for t in conv if t["role"] == "user"])
                for t in conv:
                    if t["role"] == "assistant":
                        tt = float(t["time"])
                        turns.append(dict(split=split, video=v, dlg=k, user_type=c["user_type"], t=tt,
                                          is_corr="correction" in (t.get("labels") or ""),
                                          reply=bool(((ut > tt) & (ut <= tt + 5)).any())))
    T = pd.DataFrame(turns)
    print("synthetic assistant turns", len(T), "videos", T.video.nunique(), "corrections", int(T.is_corr.sum()))
    mist = M[M.video.isin(T.video.unique())]
    rows = []
    for fix in ("none", "oracle", "gate"):
        keep_corr = defaultdict(list); n_rm = n_rm_reply = n_rm_corr = 0
        for (v, k), g in T.groupby(["video", "dlg"]):
            dm = drop_mask(v, g.t.values, g.is_corr.values, fix)
            n_rm += dm.sum(); n_rm_reply += (dm & g.reply.values).sum(); n_rm_corr += (dm & g.is_corr.values).sum()
            keep_corr[v].append(g.t.values[g.is_corr.values & ~dm])
        hit, lat = [], []
        for x in mist.itertuples():
            hs = []
            for tc in keep_corr[x.video]:
                sel = tc[(tc >= x.start) & (tc <= x.end + POST)]
                hs.append(len(sel) > 0)
                if len(sel):
                    lat.append((x.kind, sel.min() - x.start))
            hit.append(np.mean(hs))
        hit = np.array(hit); kind = mist.kind.values
        L = pd.DataFrame(lat, columns=["kind", "lat"])
        allc = sum(len(a) for v in keep_corr for a in keep_corr[v])
        on_self = sum(((tc[:, None] >= W[None, :, 0]) & (tc[:, None] <= W[None, :, 1])).any(1).sum()
                      for v in keep_corr for tc in keep_corr[v] for W in [windows(v, "self_true")] if len(W) and len(tc))
        rows.append(dict(fix=fix, corrects_instructor_fixed=hit[kind == "instructor"].mean(), corrects_self_fixed=hit[kind == "self"].mean(),
                         selectivity=hit[kind == "instructor"].mean() - hit[kind == "self"].mean(),
                         corrections_kept=allc, share_on_self_fixed=on_self / max(allc, 1),
                         clairvoyant_share=(L.lat < 0.5).mean() if len(L) else np.nan,
                         turns_removed=n_rm, turns_removed_pct=100 * n_rm / len(T),
                         corrections_removed_pct=100 * n_rm_corr / max(T.is_corr.sum(), 1),
                         removed_with_user_reply_pct=100 * n_rm_reply / max(n_rm, 1)))
    D = pd.DataFrame(rows)
    D.loc[len(D)] = dict(fix="real instructors", corrects_instructor_fixed=0.78, corrects_self_fixed=0.03, selectivity=0.75)
    pd.set_option("display.width", 220)
    print(D.round(3).to_string(index=False))
    D.to_csv(TABLES / "data_fix_training.csv", index=False)
    # release the turn-level mask (video, dialogue index, time, removed?) so the fixed set can be rebuilt from the original files
    T["removed_oracle"] = np.concatenate([drop_mask(v, g.t.values, g.is_corr.values, "oracle") for (v, k), g in T.groupby(["video", "dlg"], sort=False)]) \
        if False else False
    parts = []
    for (v, k), g in T.groupby(["video", "dlg"]):
        parts.append(g.assign(removed_oracle=drop_mask(v, g.t.values, g.is_corr.values, "oracle"),
                              removed_gate=drop_mask(v, g.t.values, g.is_corr.values, "gate")))
    pd.concat(parts)[["split", "video", "dlg", "user_type", "t", "is_corr", "removed_oracle", "removed_gate"]].to_csv(
        TABLES / "data_fix_turn_mask.csv.gz", index=False)


# ---------------- Part 2: benchmark with a fixed reference ----------------
ref_lab = {}                                        # (video, ref text) -> is correction, from the talk_some dialogue
for d in json.loads(z.read("generated_dialogs/test_filtered.json")):
    for c in d["conversations"]:
        if c["user_type"] == "talk_some":
            for t in c["conversation"]:
                if t["role"] == "assistant":
                    ref_lab[(d["video_uid"], t["content"])] = "correction" in (t.get("labels") or "")


def load(zf, run):
    zz = zipfile.ZipFile(zf); recs = []
    for n in zz.namelist():
        if n.startswith(run + "/results/") and n.endswith(".json"):
            d = json.loads(zz.read(n))
            if "metadata" not in d:
                continue
            v = d["metadata"]["video_uid"]; mr = d["match_result"]
            gen = np.array([p["timestamp_in_stream"] for p in d["predictions"] if p["gen"]])
            mg = np.array([m[0]["timestamp_in_stream"] for m in mr["matched"]])
            mref_t = np.array([m[1]["timestamp_in_stream"] for m in mr["matched"]])
            mref_c = np.array([ref_lab.get((v, m[1]["ref"]), False) for m in mr["matched"]])
            miss_t = np.array([m["timestamp_in_stream"] for m in mr["missed"]])
            miss_c = np.array([ref_lab.get((v, m["ref"]), False) for m in mr["missed"]])
            recs.append(dict(v=v, gen=gen, mg=mg, mref_t=mref_t, mref_c=mref_c, miss_t=miss_t, miss_c=miss_c))
    return recs


def f1(recs, refix, gen_drop):
    ng = nm = nr = 0
    for r in recs:
        gd = gen_drop(r); removed = set(np.round(r["gen"][gd], 2))
        dm = drop_mask(r["v"], r["mref_t"], r["mref_c"], refix) if len(r["mref_t"]) else np.zeros(0, bool)
        dx = drop_mask(r["v"], r["miss_t"], r["miss_c"], refix) if len(r["miss_t"]) else np.zeros(0, bool)
        ng += (~gd).sum()
        nm += sum(1 for t, d in zip(r["mg"], dm) if not d and np.round(t, 2) not in removed)
        nr += (~dm).sum() + (~dx).sum()
    P = nm / max(ng, 1); R = nm / max(nr, 1)
    return 2 * P * R / max(P + R, 1e-9), nr


def run_one(arg):
    zf, run = arg
    recs = load(zf, run)
    if not recs:
        return []
    name = Path(zf).stem[5:] + " " + run.split("/")[1].replace("holoassist-", "") + "/" + run.split("/")[3].split("-")[0]
    rg = np.random.default_rng(abs(hash(name)) % 2**32)
    gate = lambda r: G.gated_mask(r["v"], r["gen"], "p_session", 0.5)
    orac = lambda r: G.gated_mask(r["v"], r["gen"], "p_oracle", 0.5)
    none = lambda r: np.zeros(len(r["gen"]), bool)
    tot = sum(len(r["gen"]) for r in recs); cuts = np.cumsum([0] + [len(r["gen"]) for r in recs])
    k = sum(gate(r).sum() for r in recs)
    out = []
    for refix in ("none", "oracle", "oracle_all"):
        f_none, nr = f1(recs, refix, none); f_gate, _ = f1(recs, refix, gate); f_or, _ = f1(recs, refix, orac)
        fr = []
        for _ in range(20):
            sel = np.zeros(tot, bool); sel[rg.choice(tot, k, replace=False)] = True
            ms = {id(r): sel[cuts[i]:cuts[i + 1]] for i, r in enumerate(recs)}
            fr.append(f1(recs, refix, lambda r: ms[id(r)])[0])
        out.append(dict(run=name, reference=refix, n_ref=nr, f1_released=f_none, f1_gate=f_gate, f1_oracle_gate=f_or,
                        f1_random=np.mean(fr), random_sd=np.std(fr)))
    return out


if __name__ == "__main__":
    part1()
    from multiprocessing import Pool
    with Pool(int(os.environ.get("NPROC", "8"))) as pool:
        res = pool.map(run_one, G.list_runs(), chunksize=1)
    B = pd.DataFrame([r for rs in res for r in rs])
    B["gate_minus_random"] = B.f1_gate - B.f1_random
    B["gate_wins"] = B.gate_minus_random > 2 * B.random_sd
    B.to_csv(TABLES / "data_fix_benchmark.csv", index=False)
    S = B.groupby("reference").agg(runs=("run", "size"), n_ref=("n_ref", "mean"), released=("f1_released", "mean"),
                                   gate=("f1_gate", "mean"), oracle_gate=("f1_oracle_gate", "mean"), random=("f1_random", "mean"),
                                   gate_minus_random=("gate_minus_random", "mean"), gate_wins=("gate_wins", "sum"))
    print(S.round(4).to_string())
    print(B[B.run.str.contains("I5 dialog-klg_test_L0_I5/notalk0.3")].round(4).to_string(index=False))
    nw = int(S.loc["oracle", "gate_wins"])
    print("B1 (fixed reference, corrections only): gate beats random in %d / %d runs -> %s" % (nw, int(S.loc["oracle", "runs"]), "PASS" if nw >= 30 else "FAIL"))
