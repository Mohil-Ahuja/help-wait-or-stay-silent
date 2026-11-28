"""Impact in seconds: net time an assistant saves per hour of HoloAssist work, from what it says during mistakes.
Accounting, per (session, mistake) the model speaks on (first kept utterance at time t in [start, end+3 s]):
  saving = EFF * max(end - t, 0)        EFF = 0.28, measured instructor efficacy (27_holoassist_efficacy.py)
  cost   = c (one interruption per mistake spoken on; extra utterances on the same mistake are free -> generous)
Applied the same way to self-fixed and instructor-fixed mistakes (generous to speaking: a self-fixer probably gains
less).  Utterances outside mistake windows are ignored (normal step guidance).  c in the measured range 0.46-5.56 s.
Conditions: released model, random removal of utterances (count matched to the session gate, 20 draws), random
silencing of the same number of mistake windows as the gate (20 draws), session gate tau 0.5, oracle gate.  Hours = sum over evaluated sessions of the last annotated action end.
Run with python -I from the project folder."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("gate", HERE / "37_silence_gate.py")
G = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1] + ["0"]; spec.loader.exec_module(G)
from config import TABLES

POST, EFF, NDRAW = 3.0, 0.28, 20
COSTS = [0.46, 1.0, 1.7, 3.64, 5.56]
M = G.M.reset_index(drop=True)
MW = {v: g for v, g in M.groupby("video")}
VLEN = G.acts.groupby("video").end.max()


def pairs_of(recs):
    cuts = np.cumsum([0] + [len(r["gen"]) for r in recs]); out = []
    for i, r in enumerate(recs):
        g = MW.get(r["v"])
        if g is None:
            continue
        ts = r["gen"]
        for row, s, e in zip(g.index, g.start.values, g.end.values):
            idx = np.flatnonzero((ts >= s) & (ts <= e + POST))
            out.append((M.at[row, "y"], e, cuts[i] + idx, ts[idx]))
    return out


def mask_rows(r, chosen):
    g = MW.get(r["v"]); ts = r["gen"]
    if g is None or len(ts) == 0:
        return np.zeros(len(ts), bool)
    g = g[g.index.isin(chosen)]
    if len(g) == 0:
        return np.zeros(len(ts), bool)
    return ((ts[None] >= g.start.values[:, None]) & (ts[None] <= g.end.values[:, None] + POST)).any(0)


def account(pairs, drop):
    """-> spoken counts and total saving, split by self (y=1) / instructor (y=0)."""
    a = np.zeros(4)  # n_spoken_instr, save_instr, n_spoken_self, save_self
    for y, e, idx, t in pairs:
        k = ~drop[idx]
        if not k.any():
            continue
        s = EFF * max(e - t[k].min(), 0.0)
        a[2 * y] += 1; a[2 * y + 1] += s
    return a


rows = []
for arg in G.list_runs():
    model, run, recs = G.load_run(*arg)
    if not recs:
        continue
    pairs = pairs_of(recs); tot = sum(len(r["gen"]) for r in recs)
    hours = sum(VLEN.get(r["v"], 0) for r in recs) / 3600
    rg = np.random.default_rng(abs(hash(model + run)) % 2**32)
    conds = {"none": account(pairs, np.zeros(tot, bool))}
    for name, pcol in (("session", "p_session"), ("oracle", "p_oracle")):
        conds[name] = account(pairs, np.concatenate([G.gated_mask(r["v"], r["gen"], pcol, 0.5) for r in recs]))
    k = int(np.concatenate([G.gated_mask(r["v"], r["gen"], "p_session", 0.5) for r in recs]).sum())
    acc = []
    for _ in range(NDRAW):
        d = np.zeros(tot, bool); d[rg.choice(tot, k, replace=False)] = True; acc.append(account(pairs, d))
    conds["random"] = np.mean(acc, 0)
    # fairer control: silence the same NUMBER OF MISTAKES as the gate, chosen at random (ignores who fixes)
    vids = sorted({r["v"] for r in recs if r["v"] in MW})
    pool = np.concatenate([MW[v].index.values for v in vids])
    n_g = int(sum((MW[v].p_session > 0.5).sum() for v in vids)); acc = []
    for _ in range(NDRAW):
        chosen = set(rg.choice(pool, n_g, replace=False))
        d = np.concatenate([mask_rows(r, chosen) for r in recs]); acc.append(account(pairs, d))
    conds["random_mistakes"] = np.mean(acc, 0)
    for c, a in conds.items():
        for cost in COSTS:
            rows.append(dict(model=model, run=run, cond=c, c=cost, hours=hours,
                             interruptions_h=(a[0] + a[2]) / hours, unneeded_h=a[2] / hours,
                             saved_h=(a[1] + a[3]) / hours,
                             net_h=(a[1] + a[3] - cost * (a[0] + a[2])) / hours,
                             net_instr_h=(a[1] - cost * a[0]) / hours, net_self_h=(a[3] - cost * a[2]) / hours))

df = pd.DataFrame(rows)
df.to_csv(TABLES / (f"gate_impact_causal{G.CAUSAL}.csv" if G.CAUSAL else "gate_impact.csv"), index=False)
pd.set_option("display.width", 200)
print(df.groupby(["c", "cond"])[["interruptions_h", "unneeded_h", "saved_h", "net_h", "net_instr_h", "net_self_h"]]
      .mean().round(1).to_string())
main = df[df.run.str.startswith("dialog-klg_test") & (df.model == "I5")]
print("\nmain run (I5 klg_test):\n", main.pivot_table(index="c", columns="cond", values="net_h").round(1))
w = df.pivot_table(index=["model", "run", "c"], columns="cond", values="net_h", aggfunc="first")
print("\nsession gate beats released model on net time, share of runs by c:\n",
      (w.session > w.none).groupby(level="c").mean().round(2))
print("\nsession gate beats random silencing of the same number of mistakes, share of runs by c:\n",
      (w.session > w.random_mistakes).groupby(level="c").mean().round(2))
