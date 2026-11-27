"""Watchful waiting: when should an assistant speak about an error it has seen?

Assistants and human instructors intervene at error onset (HoloAssist instructors
correct critical mistakes within ~5 s). On uncensored data we can ask whether that
is right. If error durations have a *decreasing hazard* -- the longer an error has
lasted, the longer it is expected to last -- then waiting w seconds and speaking
only if the error is still unfolding filters out the many cheap, self-resolving
errors while keeping most of the costly ones.

1. MECHANISM. Mean residual life MRL(w) = E[D - w | D > w] of error cost, with a
   participant-bootstrap CI, on IMPACT and Assembly101. Increasing MRL means
   waiting is informative.

2. BREAK-EVEN MAP. Net seconds saved per hour of work,
       net = sum over helped errors of eff * max(cost - w - latency, 0) - c * interruptions
   over interruption cost c (0.5-5 s) and help efficacy eff (0.25-1), latency 1 s.
   Policies (all tuned on training participants only, nested LOPO):
       always              speak at onset on every error
       forecast            speak at onset if the predicted cost clears a threshold
       wait                speak at w s if the error is still ongoing (w tuned)
       wait + forecast     both (w and threshold tuned jointly)
       oracle              speak at onset exactly when it pays
   Cost = loose bound (error + rework), validated by 22_counterfactual_cost.py.

3. REPLICATION on Assembly101 (no forecaster: always / wait / oracle).

Outputs
    results/tables/mrl.csv
    results/tables/breakeven_impact.csv, breakeven_a101.csv
    results/figures/mrl.png, breakeven.png
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FEATURES, TABLES, FIGURES, RANDOM_STATE, DATA
from person_model import load_episodes, trial_table

LATENCY_S = 1.0
WAITS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0)
COSTS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
EFFS = (0.25, 0.5, 0.75, 1.0)
MRL_W = np.arange(0, 10.01, 0.5)
A101_DIR = DATA / "external" / "assembly101-mistake-detection" / "annots"
A101_FPS = 30.0


# ------------------------------------------------------------------ data
def a101_episodes() -> tuple[pd.DataFrame, pd.Series]:
    """One row per mistake: its own segment time (duration) plus the correction
    segments that follow it before the next mistake (rework)."""
    eps, hours = [], {}
    for f in glob.glob(str(A101_DIR / "*.csv")):
        actor = re.search(r"action_both_(\d+)-", os.path.basename(f)).group(1)
        d = pd.read_csv(f, header=None, names=["start", "end", "verb", "this", "that", "label", "remark"])
        d = d[d.end > d.start].sort_values("start")
        hours[actor] = hours.get(actor, 0) + (d.end.max() - d.start.min()) / A101_FPS
        cur = None
        for _, r in d.iterrows():
            dur = (r.end - r.start) / A101_FPS
            if r.label == "mistake":
                if cur:
                    eps.append(cur)
                cur = dict(participant_id=actor, anomaly_duration=dur, rework_s=0.0)
            elif r.label == "correction" and cur:
                cur["rework_s"] += dur
        if cur:
            eps.append(cur)
    e = pd.DataFrame(eps)
    e["cost_loose"] = e.anomaly_duration + e.rework_s
    return e, pd.Series(hours)          # seconds of task time per actor


# ------------------------------------------------------------------ mechanism
def mrl(e: pd.DataFrame, name: str, rng) -> pd.DataFrame:
    """Mean residual cost given the error is still ongoing at w."""
    def f(x):
        return [np.mean(x.cost_loose[x.anomaly_duration > w] - w)
                if (x.anomaly_duration > w).sum() >= 5 else np.nan for w in MRL_W]
    est = f(e)
    groups = e.groupby("participant_id").indices
    pids = np.array(list(groups))
    boots = np.array([f(e.iloc[np.concatenate([groups[p] for p in rng.choice(pids, len(pids))])])
                      for _ in range(500)])
    return pd.DataFrame(dict(dataset=name, w=MRL_W, mrl=est,
                             lo=np.nanpercentile(boots, 2.5, axis=0),
                             hi=np.nanpercentile(boots, 97.5, axis=0),
                             still_ongoing=[(e.anomaly_duration > w).mean() for w in MRL_W],
                             share_of_cost=[e.cost_loose[e.anomaly_duration > w].sum() / e.cost_loose.sum()
                                            for w in MRL_W]))


# ------------------------------------------------------------------ policy helpers
def value(cost, dur, w, c, eff):
    """Per-error net value of speaking at w (0 if the error already ended)."""
    on = dur > w
    return np.where(on, eff * np.clip(cost - w - LATENCY_S, 0, None) - c, 0.0), on


def best_thr(score, v):
    order = np.argsort(-score, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(v[order])])
    k = int(np.argmax(cum))
    return np.inf if k == 0 else score[order][k - 1]


def evaluate(e: pd.DataFrame, hours_by_p: pd.Series, pred=None, inner=None):
    """Net value for every (c, eff, policy), thresholds and w tuned leave-one-participant-out."""
    cost, dur, pids = e.cost_loose.to_numpy(), e.anomaly_duration.to_numpy(), e.participant_id.to_numpy()
    expert = e.is_expert.to_numpy() if "is_expert" in e else np.zeros(len(e))
    tot_h = hours_by_p.sum() / 3600
    rows = []
    for c in COSTS:
        for eff in EFFS:
            V = {w: value(cost, dur, w, c, eff) for w in WAITS}
            out = {k: np.zeros(len(e)) for k in ("always", "wait", "oracle")}
            spoke = {k: np.zeros(len(e), bool) for k in out}
            out["always"], spoke["always"] = V[0.0]
            v0 = V[0.0][0]
            out["oracle"] = np.where(v0 > 0, v0, 0.0); spoke["oracle"] = v0 > 0
            if pred is not None:
                for k in ("forecast", "wait + forecast"):
                    out[k] = np.zeros(len(e)); spoke[k] = np.zeros(len(e), bool)
            chosen_w = []
            for p in np.unique(pids):
                te, tr = pids == p, pids != p
                # wait: pick w on training people
                w_best = max(WAITS, key=lambda w: V[w][0][tr].sum())
                chosen_w.append(w_best)
                out["wait"][te] = V[w_best][0][te]; spoke["wait"][te] = V[w_best][1][te]
                if pred is None:
                    continue
                tr_idx, inn = inner[p]
                t0 = best_thr(inn, v0[tr_idx])
                s = pred[te] >= t0
                out["forecast"][te] = np.where(s, v0[te], 0); spoke["forecast"][te] = s
                best = (-np.inf, 0.0, np.inf)
                for w in WAITS:
                    vw, on = V[w]
                    vtr = np.where(on[tr_idx], vw[tr_idx], 0.0)
                    thr = best_thr(np.where(on[tr_idx], inn, -np.inf), vtr)
                    tot = vtr[np.where(on[tr_idx], inn, -np.inf) >= thr].sum() if np.isfinite(thr) else 0
                    if tot > best[0]:
                        best = (tot, w, thr)
                _, w2, thr2 = best
                vw, on = V[w2]
                s = on[te] & (pred[te] >= thr2)
                out["wait + forecast"][te] = np.where(s, vw[te], 0); spoke["wait + forecast"][te] = s
            for k in out:
                r = dict(interrupt_cost_s=c, efficacy=eff, policy=k,
                         net_s_per_hour=out[k].sum() / tot_h,
                         interruptions_per_hour=spoke[k].sum() / tot_h,
                         share_errors_spoken=spoke[k].mean(),
                         median_w=float(np.median(chosen_w)) if k.startswith("wait") else 0.0)
                if expert.any():
                    hp = hours_by_p
                    for g, m in (("novice", expert == 0), ("expert", expert == 1)):
                        ph = hp[pd.Index(np.unique(pids[m]))].sum() / 3600
                        r[f"{g}_net_s_per_hour"] = out[k][m].sum() / ph
                        r[f"{g}_interruptions_per_hour"] = spoke[k][m].sum() / ph
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    # ---- IMPACT
    d = load_episodes().reset_index(drop=True)
    t = trial_table()
    hours_imp = t.groupby("participant_id").duration_s.sum()
    a, hours_a = a101_episodes()
    print(f"IMPACT {len(d)} errors, {hours_imp.sum()/3600:.1f} h | Assembly101 {len(a)} mistakes, "
          f"{a.participant_id.nunique()} actors, {hours_a.sum()/3600:.1f} h")

    m = pd.concat([mrl(d, "IMPACT", rng), mrl(a, "Assembly101", rng)])
    m.to_csv(TABLES / "mrl.csv", index=False)
    print("\nMEAN RESIDUAL COST given still ongoing at w")
    print(m[m.w.isin([0, 1, 2, 3, 5, 8])].round(2).to_string(index=False))

    spec = importlib.util.spec_from_file_location("pol", Path(__file__).parent / "19_policy.py")
    pol = importlib.util.module_from_spec(spec); spec.loader.exec_module(pol)
    cols = [c for c in json.loads((FEATURES / "feature_groups.json").read_text())["A_procedural"]
            if c in d.columns]
    print("\nnested cost forecast ...")
    pred, inner = pol.nested_predictions(d, cols)

    bi = evaluate(d, hours_imp, pred, inner)
    ba = evaluate(a.assign(is_expert=0), hours_a)
    bi.to_csv(TABLES / "breakeven_impact.csv", index=False)
    ba.to_csv(TABLES / "breakeven_a101.csv", index=False)

    pd.set_option("display.width", 220)
    for name, b in (("IMPACT", bi), ("Assembly101", ba)):
        print(f"\n== {name}: net seconds saved per hour (efficacy 1.0)")
        print(b[b.efficacy == 1.0].pivot(index="interrupt_cost_s", columns="policy",
                                         values="net_s_per_hour").round(0).to_string())
        print(f"-- {name}: interruptions per hour (efficacy 1.0)")
        print(b[b.efficacy == 1.0].pivot(index="interrupt_cost_s", columns="policy",
                                         values="interruptions_per_hour").round(0).to_string())
        print(f"-- {name}: chosen wait (s)")
        print(b[(b.efficacy == 1.0) & b.policy.str.startswith("wait")].pivot(
            index="interrupt_cost_s", columns="policy", values="median_w").to_string())
        print(f"-- {name}: net per hour at c = 2 s by efficacy")
        print(b[b.interrupt_cost_s == 2.0].pivot(index="efficacy", columns="policy",
                                                 values="net_s_per_hour").round(0).to_string())
    print("\nIMPACT by expertise, c = 2 s, efficacy 1.0")
    print(bi[(bi.interrupt_cost_s == 2.0) & (bi.efficacy == 1.0)][
        ["policy", "novice_net_s_per_hour", "novice_interruptions_per_hour",
         "expert_net_s_per_hour", "expert_interruptions_per_hour"]].round(1).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, col in (("IMPACT", "#B8501E"), ("Assembly101", "#2E6F9E")):
        s = m[m.dataset == name]
        ax.plot(s.w, s.mrl, color=col, lw=2.2, label=name)
        ax.fill_between(s.w, s.lo, s.hi, color=col, alpha=0.15)
    ax.set_xlabel("Seconds the error has already lasted")
    ax.set_ylabel("Expected remaining cost (s)")
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGURES / "mrl.png", dpi=160)


if __name__ == "__main__":
    main()
