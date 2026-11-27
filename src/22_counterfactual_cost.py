"""Is the "loose" cost bound real? A counterfactual check from step times.

17_headroom.py treats error + rework time as an *upper* bound on what help could
save, and rework alone as a strict lower one. The results of 19_policy.py depend
on which is closer to the truth. Here we estimate an error's cost without using
the anomaly annotation's length at all: how much longer does a procedure step
take when an error starts inside it, compared with the same step done cleanly?

    log(step duration) ~ has_error + step + participant [+ practice]  (or + trial)

with SEs clustered by participant. exp(b) is the slowdown of an error step; the
implied excess time over all error steps, dur * (1 - exp(-b)), is compared with
the loose and strict bounds on the same steps.

Step boundaries come from IMPACT's procedure-step annotations (psr_steps.csv,
90 of 112 trials). Observational: a step can be slow *and* error-prone because it
was hard that day. The trial fixed-effect model removes trial-level slowness but
not step-level difficulty within a trial.

Outputs: results/tables/counterfactual_cost.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, TABLES
from person_model import load_episodes, trial_table

MODELS = {
    "step + person": "ld ~ has_err + C(step_id) + C(participant_id)",
    "step + person + practice": "ld ~ has_err + C(step_id) + C(participant_id) + lreps + new_variant + session_rank",
    "step + trial": "ld ~ has_err + C(step_id) + C(execution_id)",
}


def steps() -> pd.DataFrame:
    ps = pd.read_csv(PROCESSED / "psr_steps.csv").sort_values(["execution_id", "time_s"]).reset_index(drop=True)
    ps["dur"] = ps.time_s - ps.groupby("execution_id").time_s.shift(1).fillna(0)
    ep = load_episodes()
    ep = ep[ep.execution_id.isin(ps.execution_id)]
    for c in ("n_err", "err_loose", "err_strict"):
        ps[c] = 0.0
    for ex, g in ps.groupby("execution_id"):
        times = g.time_s.to_numpy()
        for _, x in ep[ep.execution_id == ex].iterrows():
            k = g.index[min(np.searchsorted(times, x.onset_s), len(g) - 1)]
            ps.loc[k, ["n_err", "err_loose", "err_strict"]] += [1, x.cost_loose, x.cost_strict]
    t = trial_table()[["execution_id", "participant_id", "is_expert", "session_rank",
                       "reps_same_tv", "new_variant"]]
    ps = ps.merge(t, on="execution_id")
    ps = ps[ps.dur > 0.2].copy()
    ps["has_err"] = (ps.n_err > 0).astype(int)
    ps["ld"] = np.log(ps.dur)
    ps["lreps"] = np.log1p(ps.reps_same_tv)
    return ps


def main() -> None:
    ps = steps()
    rows = []
    for grp, sub in [("all", ps), ("novice", ps[ps.is_expert == 0]), ("expert", ps[ps.is_expert == 1])]:
        err = sub[sub.has_err == 1]
        for name, f in MODELS.items():
            m = smf.ols(f, data=sub).fit(cov_type="cluster", cov_kwds={
                "groups": sub.participant_id.astype("category").cat.codes})
            b = m.params["has_err"]
            lo, hi = m.conf_int().loc["has_err"]
            excess = float((err.dur * (1 - np.exp(-b))).sum())
            rows.append(dict(group=grp, model=name, error_steps=len(err), steps=len(sub),
                             slowdown=np.exp(b), slowdown_lo=np.exp(lo), slowdown_hi=np.exp(hi),
                             excess_s=excess, loose_s=err.err_loose.sum(), strict_s=err.err_strict.sum(),
                             excess_over_loose=excess / err.err_loose.sum(),
                             excess_over_strict=excess / max(err.err_strict.sum(), 1e-9)))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.round(2).to_string(index=False))
    res.to_csv(TABLES / "counterfactual_cost.csv", index=False)
    matched_and_placebo(ps)


def matched_and_placebo(ps: pd.DataFrame) -> None:
    """Matched pairs: an error step against the same person's clean execution of
    the same step, same variant, within 2 trials. Placebo: a clean step that sits
    right before an error step, matched the same way. If error steps are slow only
    because the moment was hard, the placebo step would be slow too."""
    o = pd.read_csv(PROCESSED / "trial_order.csv")[["execution_id", "variant"]]
    ps = ps.merge(o, on="execution_id").sort_values(["execution_id", "time_s"])
    ps["next_err"] = ps.groupby("execution_id").has_err.shift(-1).fillna(0)
    m, pl = [], []
    for _, g in ps.groupby(["participant_id", "step_id", "variant"]):
        clean = g[g.has_err == 0]
        for _, x in g[g.has_err == 1].iterrows():
            nb = clean[(clean.session_rank - x.session_rank).abs() <= 2]
            if len(nb):
                m.append(dict(participant_id=x.participant_id, excess=x.dur - nb.dur.median(),
                              loose=x.err_loose))
        cl2 = g[(g.has_err == 0) & (g.next_err == 0)]
        for _, x in g[(g.has_err == 0) & (g.next_err == 1)].iterrows():
            nb = cl2[(cl2.session_rank - x.session_rank).abs() <= 2]
            if len(nb):
                pl.append(dict(participant_id=x.participant_id, excess=x.dur - nb.dur.median()))
    m, pl = pd.DataFrame(m), pd.DataFrame(pl)
    rng = np.random.default_rng(0)
    idx = m.groupby("participant_id").indices
    keys = np.array(list(idx))
    b = [m.iloc[np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])]
         for _ in range(2000)]
    ratio = [x.excess.sum() / x.loose.sum() for x in b]
    adj = (m.excess.mean() - pl.excess.mean()) / m.loose.mean()
    out = pd.DataFrame([dict(matched_error_steps=len(m), excess_mean=m.excess.mean(),
                             loose_mean=m.loose.mean(), ratio=m.excess.sum() / m.loose.sum(),
                             ratio_lo=np.percentile(ratio, 2.5), ratio_hi=np.percentile(ratio, 97.5),
                             excess_median=m.excess.median(), loose_median=m.loose.median(),
                             placebo_steps=len(pl), placebo_excess_mean=pl.excess.mean(),
                             placebo_excess_median=pl.excess.median(),
                             ratio_after_placebo=adj)])
    print("\nMATCHED STEPS AND PLACEBO\n", out.round(2).T.to_string())
    out.to_csv(TABLES / "counterfactual_matched.csv", index=False)


if __name__ == "__main__":
    main()
