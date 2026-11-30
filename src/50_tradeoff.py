"""Help-vs-intrude trade-off curve for the onset-only silence gate (CAUSAL=1), all 38 released ProAssist runs.

Written Nov 30 before running.  One number (SAS at tau 0.5) hides the trade-off; this sweeps the gate threshold.
For each run and tau: help = P(speak | instructor-fixed), intrude = P(speak | self-fixed), window [start, end+3 s].
Conditions: released model (one point), gate on annotated labels, gate on video-recognised labels (45, p_recognised),
random silencing of the same number of utterances as the annotated-label gate (20 draws), oracle.
Bar T1: averaged over the 38 runs, gate SAS > random SAS at every tau in 0.1..0.9.
Bar T2: main run (I5 klg_test notalk0.3), gate - random SAS video-bootstrap CI > 0 at tau 0.3, 0.5, 0.7.
Run with python -I from the project folder."""
import importlib.util, os, sys
from pathlib import Path
import numpy as np, pandas as pd

os.environ["CAUSAL"] = "1"
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("gate", HERE / "37_silence_gate.py")
G = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1] + ["0"]; spec.loader.exec_module(G)
from config import TABLES, FIGURES

POST, NDRAW, NBOOT = 3.0, 20, 1000
TAUS = np.round(np.arange(0.1, 0.91, 0.1), 2)
MAIN = ("I5", "dialog-klg_test_L0_I5/notalk0.3")
ext = pd.read_csv(TABLES / "p_recognised.csv").set_index("rid").p_session
G.M["p_rec"] = ext.reindex(G.M.index).fillna(0.0).values
G.W = {v: g for v, g in G.M.groupby("video")}
M = G.M.reset_index(drop=True); MW = {v: g for v, g in M.groupby("video")}
Y = M.y.values


def index_run(recs):
    cuts = np.cumsum([0] + [len(r["gen"]) for r in recs]); pairs = []
    for i, r in enumerate(recs):
        g = MW.get(r["v"])
        if g is None:
            continue
        for row, s, e in zip(g.index, g.start.values, g.end.values + POST):
            pairs.append((row, r["v"], cuts[i] + np.flatnonzero((r["gen"] >= s) & (r["gen"] <= e))))
    return cuts, pairs


def table(pairs, vids, drop):
    acc = {v: np.zeros(4) for v in vids}
    for row, v, idx in pairs:
        sp = float(len(idx) > 0 and (~drop[idx]).any())
        a = acc[v]
        if Y[row] == 1:
            a[2] += sp; a[3] += 1
        else:
            a[0] += sp; a[1] += 1
    return np.array([acc[v] for v in vids])


def hs(t):
    t = t.sum(0); return t[0] / t[1], t[2] / t[3]


rows, boots = [], []
for arg in G.list_runs():
    model, run, recs = G.load_run(*arg)
    if not recs:
        continue
    cuts, pairs = index_run(recs); tot = cuts[-1]; vids = sorted({p[1] for p in pairs})
    rg = np.random.default_rng(abs(hash(model + run)) % 2**32)
    none = np.zeros(tot, bool)
    h, i_ = hs(table(pairs, vids, none)); rows.append(dict(model=model, run=run, cond="released", tau=np.nan, help=h, intrude=i_))
    drop = np.concatenate([G.gated_mask(r["v"], r["gen"], "p_oracle", 0.5) for r in recs])
    h, i_ = hs(table(pairs, vids, drop)); rows.append(dict(model=model, run=run, cond="oracle", tau=np.nan, help=h, intrude=i_))
    is_main = (model, run) == MAIN
    if is_main:
        B = rg.integers(0, len(vids), (NBOOT, len(vids))); Wb = np.stack([np.bincount(b, minlength=len(vids)) for b in B])
        bj = lambda t: (Wb @ t)[:, 0] / (Wb @ t)[:, 1] - (Wb @ t)[:, 2] / (Wb @ t)[:, 3]
    for tau in TAUS:
        tabs = {}
        for c, col in (("gate annotated labels", "p_session"), ("gate video-recognised labels", "p_rec")):
            d = np.concatenate([G.gated_mask(r["v"], r["gen"], col, tau) for r in recs])
            tabs[c] = (table(pairs, vids, d), int(d.sum()))
        k = tabs["gate annotated labels"][1]; rt = []
        for _ in range(NDRAW):
            d = np.zeros(tot, bool); d[rg.choice(tot, k, replace=False)] = True; rt.append(table(pairs, vids, d))
        tabs["random silencing"] = (np.mean(rt, 0), k)
        for c, (t, n) in tabs.items():
            h, i_ = hs(t); rows.append(dict(model=model, run=run, cond=c, tau=tau, help=h, intrude=i_, n_muted=n))
        if is_main:
            dd = bj(tabs["gate annotated labels"][0]) - bj(tabs["random silencing"][0])
            de = bj(tabs["gate video-recognised labels"][0]) - bj(tabs["random silencing"][0])
            boots.append(dict(tau=tau, gate_minus_random=np.nanmean(dd), lo=np.nanpercentile(dd, 2.5), hi=np.nanpercentile(dd, 97.5),
                              recog_minus_random=np.nanmean(de), recog_lo=np.nanpercentile(de, 2.5), recog_hi=np.nanpercentile(de, 97.5)))
    print(model, run, flush=True)

R = pd.DataFrame(rows); R["sas"] = R.help - R.intrude
R.to_csv(TABLES / "tradeoff_curve.csv", index=False)
Bt = pd.DataFrame(boots); Bt.to_csv(TABLES / "tradeoff_main_boot.csv", index=False)
mean = R.groupby(["cond", "tau"], dropna=False)[["help", "intrude", "sas"]].mean().reset_index()
pd.set_option("display.width", 200)
print(mean.round(3).to_string(index=False)); print(Bt.round(3).to_string(index=False))
g = mean[mean.cond == "gate annotated labels"].set_index("tau").sas; r = mean[mean.cond == "random silencing"].set_index("tau").sas
print("T1 gate > random at every tau (mean of 38 runs):", "PASS" if (g - r > 0).all() else "FAIL", (g - r).round(3).to_dict())
print("T2 main run CI > 0 at tau 0.3/0.5/0.7:", "PASS" if (Bt.set_index("tau").loc[[0.3, 0.5, 0.7], "lo"] > 0).all() else "FAIL")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":"); ax.text(0.62, 0.55, "no selectivity (score 0)", color="#777777", fontsize=8, rotation=40)
for c, col, mk in (("gate annotated labels", "#222222", "o"), ("gate video-recognised labels", "#6E8EF7", "s"), ("random silencing", "#AAAAAA", "^")):
    m = mean[mean.cond == c].sort_values("tau")
    ax.plot(m.intrude, m.help, marker=mk, color=col, lw=1.8, ms=5, label=c)
    if c == "gate annotated labels":
        for _, q in m.iterrows():
            if q.tau in (0.1, 0.5, 0.9):
                ax.annotate(f"τ {q.tau:.1f}", (q.intrude, q.help), textcoords="offset points", xytext=(6, -10), fontsize=8)
for c, col, mk in (("released", "#F26B3A", "X"), ("oracle", "#25AE82", "*")):
    m = mean[mean.cond == c]; ax.scatter(m.intrude, m.help, color=col, marker=mk, s=120, zorder=5, label=c + (" ProAssist" if c == "released" else " (true labels)"))
ax.set_xlabel("intrude: P(speaks | person fixes it alone)"); ax.set_ylabel("help: P(speaks | instructor had to fix it)")
ax.set_xlim(-0.02, 0.7); ax.set_ylim(-0.02, 0.7); ax.legend(fontsize=8, loc="lower right", frameon=False)
ax.set_title("Silence gate: trade-off across thresholds (mean of 38 runs)", fontsize=10)
fig.tight_layout(); fig.savefig(FIGURES / "tradeoff_curve.png", dpi=160)
