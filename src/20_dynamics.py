"""Ceiling dynamics: does the room for help shrink with practice and return on novelty?

Replaces the ad-hoc Check-in 2 analysis with a model. Unit = trial (novices and
experts separately). Outcomes:
    share_loose   share of trial time in error + rework (the trial's ceiling)
    cost_per_err  mean cost of one error (s)
    err_per_min   errors per minute

Model (OLS, participant fixed effects, SEs clustered by participant):
    outcome ~ log(1 + reps of this task-variant) + new_variant + session_rank
              + task + C(participant)

`session_rank` absorbs a general order or fatigue trend, so `new_variant`
measures the jump on a new variant *beyond* where the trial sits in the session.
Variant B always follows A in IMPACT, so novelty and order cannot be fully
separated; but an order trend alone predicts a *fall* (practice) or a slow rise
(fatigue), not a step up at the switch.

Outputs
    results/tables/dynamics_trials.csv
    results/tables/dynamics_model.csv
    results/figures/dynamics.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).parent))
from config import TABLES, FIGURES
from person_model import trial_table


# reps and session rank are nearly collinear (rank ~ 2 x reps within variant A),
# so the full model splits one practice effect across two terms; the two
# reduced specifications each carry one of them
SPECS = {"practice": ["log_reps", "new_variant"],
         "order": ["rank", "new_variant"],
         "full": ["log_reps", "new_variant", "rank"]}


def switch_test(t: pd.DataFrame) -> pd.DataFrame:
    """Paired: last practised trial of variant A vs first trial of B, same task."""
    from scipy.stats import binomtest, wilcoxon
    rows = []
    for (p, task), g in t.groupby(["participant_id", "task"]):
        a, b = g[g.variant == "A"], g[g.variant == "B"]
        if len(a) and len(b):
            rows.append(dict(participant_id=p, task=task, is_expert=g.is_expert.iloc[0],
                             last_A=a.share_loose.iloc[-1], first_B=b.share_loose.iloc[0]))
    sw = pd.DataFrame(rows)
    for grp, s in [("novice", sw[sw.is_expert == 0]), ("expert", sw[sw.is_expert == 1])]:
        if len(s):
            up = int((s.first_B > s.last_A).sum())
            print(f"switch {grp}: {up}/{len(s)} rise, mean {s.last_A.mean():.3f} -> "
                  f"{s.first_B.mean():.3f}, sign test p={binomtest(up, len(s)).pvalue:.4f}"
                  + (f", Wilcoxon p={wilcoxon(s.first_B, s.last_A).pvalue:.4f}" if len(s) > 5 else ""))
    return sw


def main() -> None:
    t = trial_table()
    t["err_per_min"] = 60 * t.n_err / t.duration_s
    t["cost_per_err"] = t.cost_loose / t.n_err.replace(0, np.nan)
    t["log_reps"] = np.log1p(t.reps_same_tv)
    t["rank"] = t.session_rank - 1
    t.to_csv(TABLES / "dynamics_trials.csv", index=False)

    rows = []
    for grp, sub in [("novice", t[t.is_expert == 0]), ("expert", t[t.is_expert == 1])]:
        for y in ("share_loose", "cost_per_err", "err_per_min"):
          s = sub.dropna(subset=[y])
          for spec, terms in SPECS.items():
            m = smf.ols(f"{y} ~ {' + '.join(terms)} + C(task) + C(participant_id)",
                        data=s).fit(cov_type="cluster",
                                    cov_kwds={"groups": s.participant_id.astype("category").cat.codes})
            for term in terms:
                lo, hi = m.conf_int().loc[term]
                rows.append(dict(group=grp, outcome=y, spec=spec, term=term, coef=m.params[term],
                                 ci_lo=lo, ci_hi=hi, p=m.pvalues[term], n_trials=len(s),
                                 outcome_mean=s[y].mean()))
    res = pd.DataFrame(rows)
    switch_test(t).to_csv(TABLES / "dynamics_switch.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    res.to_csv(TABLES / "dynamics_model.csv", index=False)

    # descriptive means for the slide
    n = t[t.is_expert == 0]
    desc = (n[n.new_variant == 0].groupby(n.reps_same_tv.clip(upper=3))
            [["share_loose", "cost_per_err", "err_per_min"]].mean())
    print("\nnovices, same variant, by repetition\n", desc.round(3))
    print("novices, first trial of new variant\n",
          n[n.new_variant == 1][["share_loose", "cost_per_err", "err_per_min"]].mean().round(3))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(4), 100 * desc.share_loose, color="#2E6F9E")
    ax.bar(4.4, 100 * n[n.new_variant == 1].share_loose.mean(), color="#B8501E")
    ax.set_xticks([0, 1, 2, 3, 4.4], ["1st", "2nd", "3rd", "4th+", "new variant"])
    ax.set_ylabel("Saveable share of trial time (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "dynamics.png", dpi=160)


if __name__ == "__main__":
    main()
