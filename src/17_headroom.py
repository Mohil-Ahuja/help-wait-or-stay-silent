"""The ceiling on assistance: how much could an assembly assistant ever save?

IMPACT participants were never assisted, so every error runs its natural course
and its full cost is observed. Assisted datasets (HoloAssist, instructor-guided
corpora) cannot measure this: the helper's early correction censors what the
error would have cost. This script turns that uncensored record into an upper
bound on what proactive help can achieve, and asks how much of the bound a
realistic forecaster captures per interruption.

COST OF AN ERROR LEFT ALONE
    loose  = anomaly time + explicit rework (recovery phase)
    strict = explicit rework only
Both are upper bounds on what help could save. "Loose" counts all time spent in
an anomaly as saveable, although some of it is productive (HelpNeed's
"strategic" long-but-efficient work); "strict" counts only the time spent undoing
the error. The truth lies at or below the loose bound.

WHAT HELP SAVES
Help delivered h seconds after onset saves max(cost - h, 0) * efficacy.
The ceiling uses h = 0 and efficacy = 1: perfect help, instantly, always heeded.
Sensitivity runs use h = 1 s (a realistic detect-and-speak latency) and
efficacy = 0.5.

RANKERS, given a budget of k interventions
    oracle               the k errors with the largest true saveable cost
    forecast: escalation the existing P(escalate) from 13_policy.py (held out)
    forecast: cost       a new held-out regressor that predicts the cost itself
    random               the expected value of choosing k errors at random
Every learned ranker is leave-one-participant-out, as everywhere else.

NET VALUE
Each interruption is charged c seconds (c = 1, 2, 3) for the disruption it
causes. Net = saved - c * interventions. The budget maximising net value says
how often an assistant should speak at all, and whether it should ever speak to
an expert.

Outputs
    results/tables/headroom_summary.csv
    results/tables/headroom_curve.csv
    results/tables/headroom_net.csv
    results/figures/headroom_curve.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES, TABLES, FIGURES, RANDOM_STATE

BUDGETS = np.round(np.arange(0.0, 1.0001, 0.02), 2)
INTERRUPT_COST_S = (1.0, 2.0, 3.0)
N_BOOT = 2000


# ------------------------------------------------------------------ data
def load() -> pd.DataFrame:
    lab = pd.read_csv(PROCESSED / "struggle_labels.csv")
    tlx = pd.read_csv(PROCESSED / "nasa_tlx.csv")[["execution_id", "is_expert"]]
    pol = pd.read_csv(PROCESSED / "policy_decisions_v2.csv")[["event_id", "p_escalate"]]
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    d = lab.merge(tlx, on="execution_id", how="left").merge(pol, on="event_id", how="left")
    d = d.merge(fm, on="event_id", how="left", suffixes=("", "_fm"))
    d["rework_s"] = (d.recovery_duration - d.anomaly_duration).clip(lower=0)
    d["cost_loose"] = d.anomaly_duration + d.rework_s
    d["cost_strict"] = d.rework_s
    return d


def feature_cols(d: pd.DataFrame) -> list[str]:
    groups = json.loads((FEATURES / "feature_groups.json").read_text())
    return [c for c in groups["A_procedural"] if c in d.columns]


# ------------------------------------------------------------------ cost forecast
def oof_cost_forecast(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Held-out prediction of log(1 + loose cost) from pre-onset features."""
    from xgboost import XGBRegressor
    X = d[cols].apply(pd.to_numeric, errors="coerce")
    y = np.log1p(d.cost_loose.to_numpy())
    out = np.full(len(d), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, d.participant_id):
        m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         tree_method="hist", random_state=RANDOM_STATE)
        m.fit(X.iloc[tr], y[tr])
        out[te] = m.predict(X.iloc[te])
    return out


# ------------------------------------------------------------------ curves
def saved_if_helped(cost: np.ndarray, latency: float, efficacy: float) -> np.ndarray:
    return np.clip(cost - latency, 0, None) * efficacy


def curve(score: np.ndarray | None, gain: np.ndarray) -> np.ndarray:
    """Seconds saved when helping the top-k errors by score, for each budget."""
    n = len(gain)
    if score is None:                       # random: expected value is linear
        return np.array([gain.sum() * b for b in BUDGETS])
    order = np.argsort(-score, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(gain[order])])
    return np.array([cum[int(round(b * n))] for b in BUDGETS])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


# ------------------------------------------------------------------ main
def main() -> None:
    d = load()
    cols = feature_cols(d)
    trials = pd.read_csv(PROCESSED / "trials.csv").merge(
        pd.read_csv(PROCESSED / "nasa_tlx.csv")[["execution_id", "is_expert"]],
        on="execution_id", how="left")
    print(f"episodes {len(d)} | trials {len(trials)} | features {len(cols)}")

    # ---- 1. the ceiling, overall and by expertise, with participant bootstrap
    rows = []
    rng = np.random.default_rng(RANDOM_STATE)
    per_p = (d.groupby("participant_id")[["cost_loose", "cost_strict"]].sum()
             .join(trials.groupby("participant_id").agg(time=("duration_s", "sum"),
                                                        is_expert=("is_expert", "max")),
                   how="right").fillna(0))
    for name, sub in [("all", per_p), ("novice", per_p[per_p.is_expert == 0]),
                      ("expert", per_p[per_p.is_expert == 1])]:
        for kind in ("cost_loose", "cost_strict"):
            share = sub[kind].sum() / sub.time.sum()
            idx = np.arange(len(sub))
            boots = []
            for _ in range(N_BOOT):
                s = sub.iloc[rng.choice(idx, len(idx), replace=True)]
                boots.append(s[kind].sum() / s.time.sum())
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(group=name, bound=kind.replace("cost_", ""),
                             participants=len(sub), task_hours=sub.time.sum() / 3600,
                             saveable_s=sub[kind].sum(), share_of_task_time=share,
                             ci_low=lo, ci_high=hi,
                             saveable_s_per_trial_min=60 * sub[kind].sum() / sub.time.sum()))
    summary = pd.DataFrame(rows)

    # ---- 2. how concentrated is the ceiling?
    g = np.sort(d.cost_loose.to_numpy())[::-1]
    top = {f"top_{int(q*100)}pct_errors_share": g[: int(round(q * len(g)))].sum() / g.sum()
           for q in (0.1, 0.2, 0.5)}
    print("\nconcentration of the loose ceiling:",
          {k: f"{v:.0%}" for k, v in top.items()})

    # ---- 3. rankers
    print("fitting the held-out cost forecast (13 folds) ...")
    d["pred_cost"] = oof_cost_forecast(d, cols)
    rankers = {"oracle": None, "forecast: cost": d.pred_cost.to_numpy(),
               "forecast: escalation": d.p_escalate.fillna(d.p_escalate.median()).to_numpy(),
               "random": None}
    print(f"rank agreement with true loose cost: cost forecast "
          f"rho={spearman(d.pred_cost, d.cost_loose):.2f}, escalation forecast "
          f"rho={spearman(d.p_escalate.fillna(0), d.cost_loose):.2f}")

    curves, net_rows = [], []
    for bound in ("loose", "strict"):
        cost = d[f"cost_{bound}"].to_numpy()
        for latency, eff in [(0.0, 1.0), (1.0, 1.0), (1.0, 0.5)]:
            gain = saved_if_helped(cost, latency, eff)
            for rname, score in rankers.items():
                sc = gain if rname == "oracle" else score
                c = curve(sc, gain)
                for b, s in zip(BUDGETS, c):
                    curves.append(dict(bound=bound, latency_s=latency, efficacy=eff,
                                       ranker=rname, budget=b,
                                       interventions=int(round(b * len(d))),
                                       saved_s=s, share_of_ceiling=s / gain.sum()))
    cdf = pd.DataFrame(curves)

    # ---- 4. net value: is speaking ever worth it, and to whom?
    base = cdf[(cdf.latency_s == 1.0) & (cdf.efficacy == 1.0)]
    for (bound, rname), s in base.groupby(["bound", "ranker"]):
        for c in INTERRUPT_COST_S:
            net = s.saved_s - c * s.interventions
            i = int(np.argmax(net.to_numpy()))
            net_rows.append(dict(bound=bound, ranker=rname, interrupt_cost_s=c,
                                 best_budget=s.budget.iloc[i],
                                 best_interventions=s.interventions.iloc[i],
                                 best_net_s=net.iloc[i],
                                 net_if_always_help=net.iloc[-1]))
    # expertise split for the oracle: worth interrupting experts at all?
    for grp, m in [("novice", d.is_expert == 0), ("expert", d.is_expert == 1)]:
        cost = d.loc[m, "cost_loose"].to_numpy()
        for c in INTERRUPT_COST_S:
            gain = saved_if_helped(cost, 1.0, 1.0)
            worth = gain > c
            net_rows.append(dict(bound="loose", ranker=f"oracle, {grp}s only",
                                 interrupt_cost_s=c, best_budget=worth.mean(),
                                 best_interventions=int(worth.sum()),
                                 best_net_s=float((gain[worth] - c).sum()),
                                 net_if_always_help=float((gain - c).sum())))
    ndf = pd.DataFrame(net_rows)

    summary.to_csv(TABLES / "headroom_summary.csv", index=False)
    cdf.to_csv(TABLES / "headroom_curve.csv", index=False)
    ndf.to_csv(TABLES / "headroom_net.csv", index=False)

    # ---- report
    pd.set_option("display.width", 200)
    print("\nCEILING (share of task time a perfect assistant could save)")
    print(summary[["group", "bound", "participants", "saveable_s", "share_of_task_time",
                   "ci_low", "ci_high", "saveable_s_per_trial_min"]].round(3).to_string(index=False))
    print("\nSHARE OF CEILING CAPTURED (loose bound, 1 s latency, full efficacy)")
    piv = base[base.bound == "loose"].pivot(index="budget", columns="ranker",
                                             values="share_of_ceiling")
    print(piv.loc[[0.1, 0.2, 0.3, 0.5]].round(2).to_string())
    print("\nSHARE OF CEILING CAPTURED (strict bound, 1 s latency, full efficacy)")
    piv2 = base[base.bound == "strict"].pivot(index="budget", columns="ranker",
                                               values="share_of_ceiling")
    print(piv2.loc[[0.1, 0.2, 0.3, 0.5]].round(2).to_string())
    print("\nNET VALUE (saved minus interruption cost)")
    print(ndf.round(2).to_string(index=False))

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    styles = {"oracle": ("#1f3b57", "-"), "forecast: cost": ("#c8553d", "-"),
              "forecast: escalation": ("#e0a458", "--"), "random": ("#8a8a8a", ":")}
    for ax, bound, title in [(axes[0], "loose", "Error + rework time (upper bound)"),
                             (axes[1], "strict", "Rework time only (strict)")]:
        s = base[base.bound == bound]
        for rname, (col, ls) in styles.items():
            r = s[s.ranker == rname]
            ax.plot(r.budget * 100, r.share_of_ceiling * 100, color=col, ls=ls, lw=2.2,
                    label=rname)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Errors the assistant speaks up on (%)", fontsize=11)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Share of the ceiling captured (%)", fontsize=11)
    axes[0].legend(frameon=False, fontsize=10, loc="lower right")
    fig.suptitle("How much of the achievable saving each strategy captures "
                 "(held out by participant)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "headroom_curve.png", dpi=160)
    print(f"\nwrote {FIGURES / 'headroom_curve.png'}")


if __name__ == "__main__":
    main()
