"""Step 1 after Check-in 2: does knowing the *person* help forecast error cost?

17_headroom.py showed a cost forecast built on the 29 procedural features
captures 34% of the ceiling at a 20% intervention budget (oracle 73%). The
ceiling-dynamics analysis showed the cost of errors depends strongly on where
the worker is in their learning: it falls with repetition and jumps on a new
variant. So we add a person model (src/person_model.py): practice counters and
a behavioural history of this worker's earlier error cost.

Compared feature sets (XGBoost regressor on log(1 + loose cost), held out by
participant):
    procedural            the 29 features used so far
    person only           practice + history (12)
    procedural + practice
    procedural + person   all 41

Metrics
    share of ceiling captured at 10/20/30% budget (loose and strict bounds,
        1 s latency), the headline metric since Check-in 2
    Spearman rho between predicted and true cost
    AUPRC for "costly error" (top 20% by loose cost; base rate 0.20)
    95% CI of the gain over "procedural" from a participant bootstrap

Outputs
    results/tables/person_forecast.csv
    results/tables/person_forecast_boot.csv
    data/processed/person_forecast_oof.csv   (held-out predictions, for 19_policy)
    results/figures/person_forecast.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES, TABLES, FIGURES, RANDOM_STATE
from person_model import PRACTICE, PERSON, load_episodes, add_person_features

BUDGETS = (0.1, 0.2, 0.3)
N_BOOT = 2000
LATENCY_S = 1.0
N_SEEDS = 5


def oof(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    from xgboost import XGBRegressor
    X = d[cols].apply(pd.to_numeric, errors="coerce")
    y = np.log1p(d.cost_loose.to_numpy())
    out = np.zeros(len(d))
    for seed in range(N_SEEDS):          # average seeds: less noise in comparisons
        for tr, te in LeaveOneGroupOut().split(X, y, d.participant_id):
            m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                             tree_method="hist", random_state=RANDOM_STATE + seed)
            m.fit(X.iloc[tr], y[tr])
            out[te] += m.predict(X.iloc[te]) / N_SEEDS
    return out


def captured(score: np.ndarray, gain: np.ndarray, budget: float) -> float:
    k = int(round(budget * len(gain)))
    return gain[np.argsort(-score, kind="stable")[:k]].sum() / gain.sum()


def rho(a, b) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def main() -> None:
    d = add_person_features(load_episodes()).reset_index(drop=True)
    proc = [c for c in json.loads((FEATURES / "feature_groups.json").read_text())
            ["A_procedural"] if c in d.columns]
    sets = {"procedural": proc, "person only": PERSON,
            "procedural + practice": proc + PRACTICE, "procedural + person": proc + PERSON}
    print(f"episodes {len(d)}; feature sets: " + ", ".join(f"{k} ({len(v)})" for k, v in sets.items()))

    costly = (d.cost_loose >= d.cost_loose.quantile(0.8)).astype(int).to_numpy()
    gains = {b: np.clip(d[f"cost_{b}"].to_numpy() - LATENCY_S, 0, None)
             for b in ("loose", "strict")}
    preds = {}
    for name, cols in sets.items():
        print(f"  fitting {name} ...")
        preds[name] = oof(d, cols)
    preds["escalation (old)"] = d.p_escalate.fillna(d.p_escalate.median()).to_numpy()

    rows = []
    for name, p in preds.items():
        r = dict(model=name, rho=rho(p, d.cost_loose),
                 auprc_costly=average_precision_score(costly, p))
        for bound, g in gains.items():
            for b in BUDGETS:
                r[f"{bound}@{int(b*100)}"] = captured(p, g, b)
        rows.append(r)
    for bound, g in gains.items():                      # reference rows
        rows.append({"model": f"oracle ({bound})", **{f"{bound}@{int(b*100)}": captured(g, g, b)
                                                      for b in BUDGETS}})
    rows.append({"model": "random", "auprc_costly": costly.mean(),
                 **{f"{bd}@{int(b*100)}": b for bd in gains for b in BUDGETS}})
    res = pd.DataFrame(rows)

    # participant bootstrap of the gain over the procedural model (loose @20%)
    rng = np.random.default_rng(RANDOM_STATE)
    groups = d.groupby("participant_id").indices
    pids = np.array(list(groups))
    g = gains["loose"]
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[p] for p in rng.choice(pids, len(pids))])
        base = captured(preds["procedural"][idx], g[idx], 0.2)
        boot.append({k: captured(v[idx], g[idx], 0.2) - base for k, v in preds.items()})
    bdf = pd.DataFrame(boot)
    ci = bdf.quantile([0.025, 0.5, 0.975]).T.rename(columns={0.025: "lo", 0.5: "median",
                                                             0.975: "hi"})
    ci["p_gain_gt_0"] = (bdf > 0).mean()

    pd.set_option("display.width", 200)
    print("\nHELD-OUT RESULTS (share of ceiling captured; loose and strict bounds)")
    print(res.round(3).to_string(index=False))
    print("\nGAIN OVER PROCEDURAL at 20% budget, loose bound (participant bootstrap)")
    print(ci.round(3).to_string())

    res.to_csv(TABLES / "person_forecast.csv", index=False)
    ci.to_csv(TABLES / "person_forecast_boot.csv")
    out = d[["event_id", "participant_id", "execution_id", "is_expert", "cost_loose",
             "cost_strict", "p_escalate"] + PERSON].copy()
    out["pred_proc"] = preds["procedural"]
    out["pred_person"] = preds["procedural + person"]
    out["pred_person_only"] = preds["person only"]
    out.to_csv(PROCESSED / "person_forecast_oof.csv", index=False)

    # figure: capture curve for each model
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bs = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    sty = {"oracle": ("#14213D", "-"), "procedural + person": ("#B8501E", "-"),
           "procedural": ("#2E6F9E", "--"), "escalation (old)": ("#D99A45", "--")}
    for name, (col, ls) in sty.items():
        sc = g if name == "oracle" else preds[name]
        ax.plot(bs * 100, [100 * captured(sc, g, b) for b in bs], color=col, ls=ls, lw=2.2,
                label=name)
    ax.plot([0, 100], [0, 100], color="#9AA3AF", ls=":", lw=2, label="random")
    ax.axvline(20, color="#B8501E", lw=1, alpha=0.5)
    ax.set_xlabel("Errors the assistant speaks up on (%)")
    ax.set_ylabel("Share of ceiling captured (%)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "person_forecast.png", dpi=160)


if __name__ == "__main__":
    main()
