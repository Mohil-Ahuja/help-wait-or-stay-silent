"""Silence gate on the released ProAssist outputs, scored two ways.
Gate: drop every model utterance inside [start, end+3 s] of a HoloAssist mistake whose out-of-fold
P(person fixes it alone) > tau.  Predictor: logistic on verb, noun, log duration, log time-in-session,
# earlier mistakes; GroupKFold(5) by session (sensitivity: leave-one-task-out). 'oracle' uses the true label.
Assumes mistake detection is given (annotated windows) -- isolates the WHO-fixes decision.
Scores: (1) human selectivity: P(speak | instructor-fixed), P(speak | self-fixed);
        (2) ProAssist's own matching F1 against its synthetic reference, recomputed from the released
            matched/missed/redundant pairs (a dropped generation turns its match into a miss).
Control: drop the same number of the model's utterances at random (same videos), 20 draws.
Run with python -I."""
import json, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, TABLES

POST = 3.0
rng = np.random.default_rng(5)
acts = pd.read_parquet(DATA / "processed" / "holo_actions.parquet").sort_values(["video", "start"])
acts["kind"] = np.select([acts.correctness.str.contains("by instructor", na=False),
                          acts.correctness.str.contains("by student", na=False)], ["instructor", "self"], "other")
M = acts[acts.kind != "other"].copy()
M["y"] = (M.kind == "self").astype(int)
M["dur"] = np.log1p(M.end - M.start); M["t_in"] = np.log1p(M.start); M["k_prev"] = M.groupby("video").cumcount()
feats, cat = ["verb", "noun", "dur", "t_in", "k_prev"], ["verb", "noun"]
import os
CAUSAL = os.environ.get("CAUSAL", "")   # deployable gate, only what is known at onset: "1" onset-only, "2" + person history
if CAUSAL:
    M = M.reset_index(drop=True)
    # duration is only known once the mistake is over -> drop it; add the person's earlier self-fix share
    # (earlier mistakes in this session that had ENDED before this one started; shrunk to 0.5 with 2 pseudo-counts)
    psr = np.full(len(M), 0.5); np_ = np.zeros(len(M))
    for _, g in M.reset_index().groupby("video"):
        st, en, yy, ix = g.start.values, g.end.values, g.kind.eq("self").values, g.index.values
        for j in range(len(g)):
            done = en[:j] < st[j]
            n = done.sum(); psr[ix[j]] = (yy[:j][done].sum() + 1) / (n + 2); np_[ix[j]] = n
    M["prev_self"] = psr; M["n_done"] = np.log1p(np_)
    feats = ["verb", "noun", "t_in", "k_prev"] + (["prev_self", "n_done"] if CAUSAL == "2" else [])


def oof(groups):
    pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat),
                                            ("n", StandardScaler(), [f for f in feats if f not in cat])]),
                         LogisticRegression(C=0.3, max_iter=3000))
    p = np.zeros(len(M)); k = min(5, groups.nunique())
    for tr, te in GroupKFold(n_splits=k).split(M, M.y, groups):
        pipe.fit(M.iloc[tr][feats], M.y.iloc[tr]); p[te] = pipe.predict_proba(M.iloc[te][feats])[:, 1]
    return p


M["p_session"] = oof(M.video)
M["p_task"] = oof(M.task)
M["p_oracle"] = M.y.astype(float)
from sklearn.metrics import roc_auc_score
print("predictor AUROC: by session %.3f, by task %.3f" % (roc_auc_score(M.y, M.p_session), roc_auc_score(M.y, M.p_task)))
W = {v: g for v, g in M.groupby("video")}


def gated_mask(v, ts, pcol, tau):
    g = W.get(v)
    if g is None or len(ts) == 0:
        return np.zeros(len(ts), bool)
    g = g[g[pcol] > tau]
    if len(g) == 0:
        return np.zeros(len(ts), bool)
    s, e = g.start.values[:, None], (g.end.values + POST)[:, None]
    return ((ts[None, :] >= s) & (ts[None, :] <= e)).any(0)


def list_runs():
    out = []
    for zf in sorted((DATA / "external" / "proassist_eval").glob("eval_I*.zip")):
        z = zipfile.ZipFile(zf)
        runs = {n.split("/results/")[0] for n in z.namelist()
                if n.startswith("eval/holoassist") and "/stream/" in n and "/results/" in n and n.endswith(".json")}
        out += [(str(zf), r) for r in sorted(runs)]
    return out


def load_run(zf, run):
    z = zipfile.ZipFile(zf); recs = []
    for n in z.namelist():
        if n.startswith(run + "/results/") and n.endswith(".json"):
            d = json.loads(z.read(n))
            if "metadata" not in d:
                continue
            mr = d["match_result"]
            recs.append(dict(v=d["metadata"]["video_uid"],
                             gen=np.array([p["timestamp_in_stream"] for p in d["predictions"] if p["gen"]]),
                             matched=np.array([m[0]["timestamp_in_stream"] for m in mr["matched"]]),
                             n_ref=len(mr["matched"]) + len(mr["missed"])))
    return Path(zf).stem[5:], run.split("/")[1].replace("holoassist-", "") + "/" + run.split("/")[3].split("-")[0], recs


def evaluate(recs, drop_fn, speak=True):
    """drop_fn(rec) -> boolean mask over rec['gen'] (True = removed). Returns F1 parts + selectivity."""
    n_gen = n_match = n_ref = 0
    keep = defaultdict(list)
    for r in recs:
        dm = drop_fn(r)
        kept = r["gen"][~dm]
        keep[r["v"]].append(kept)
        removed = set(np.round(r["gen"][dm], 2))
        n_gen += len(kept); n_ref += r["n_ref"]
        n_match += sum(1 for t in r["matched"] if np.round(t, 2) not in removed)
    P = n_match / max(n_gen, 1); R = n_match / max(n_ref, 1)
    if not speak:
        return dict(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9), n_gen=n_gen)
    sub = M[M.video.isin(keep)]
    sp = np.array([np.mean([((t >= x.start) & (t <= x.end + POST)).any() for t in keep[x.video]]) for x in sub.itertuples()])
    return dict(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9), n_gen=n_gen,
                speak_instr=sp[sub.kind.values == "instructor"].mean(), speak_self=sp[sub.kind.values == "self"].mean())


NDRAW = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def do_run(arg):
    model, run, recs = load_run(*arg)
    if not recs:
        return []
    rg = np.random.default_rng(abs(hash(run + model)) % 2**32)
    base = evaluate(recs, lambda r: np.zeros(len(r["gen"]), bool))
    rows = [dict(model=model, run=run, gate="none", tau=np.nan, **base, rand_f1=np.nan, rand_f1_sd=np.nan)]
    tot = sum(len(r["gen"]) for r in recs); cuts = np.cumsum([0] + [len(r["gen"]) for r in recs])
    for pcol, taus in (("p_session", [0.3, 0.5, 0.7]), ("p_task", [0.5]), ("p_oracle", [0.5])):
        for tau in taus:
            res = evaluate(recs, lambda r: gated_mask(r["v"], r["gen"], pcol, tau))
            n_drop = base["n_gen"] - res["n_gen"]; f1s = []
            for _ in range(NDRAW):
                sel = np.zeros(tot, bool); sel[rg.choice(tot, n_drop, replace=False)] = True
                masks = iter([sel[cuts[i]:cuts[i + 1]] for i in range(len(recs))])
                f1s.append(evaluate(recs, lambda r: next(masks), speak=False)["f1"])
            rows.append(dict(model=model, run=run, gate=pcol.replace("p_", ""), tau=tau, **res,
                             rand_f1=np.mean(f1s), rand_f1_sd=np.std(f1s)))
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    return rows


if __name__ == "__main__":
    from multiprocessing import Pool
    import os
    with Pool(int(os.environ.get("NPROC", "8"))) as pool:
        out = pool.map(do_run, list_runs(), chunksize=1)
    df = pd.DataFrame([r for rs in out for r in rs])
    df.to_csv(TABLES / "silence_gate.csv", index=False)
    print("saved", len(df))
