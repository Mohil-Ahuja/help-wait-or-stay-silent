"""Step 2: the combined help policy, scored in net seconds saved.

Earlier policy scripts (13, 14) scored "escalations caught". Since Check-in 2 the
target is what an error costs, so a policy is scored the way a worker would feel
it: seconds of error and rework it removes, minus the disruption of every
interruption it makes.

    net = sum over helped errors of max(cost - latency, 0)  -  c * interruptions

with latency 1 s (detect and speak) and c = 1, 2 or 3 s per interruption. Both
cost bounds from 17_headroom.py are reported: loose (error + rework, an upper
bound) and strict (rework only).

POLICIES
    silent                never speak (net = 0 by definition)
    always                speak on every error
    fade (rule)           speak on every error, but only on a person's first trial
                          of each task-variant; no model at all
    escalation forecast   threshold on the old P(escalate)
    cost forecast         threshold on the predicted cost (procedural features)
    combined              cost forecast with separate thresholds for fresh and
                          practised trials: the person model enters as *when*
                          to be willing to speak, not as a ranking feature
                          (18_person_forecast.py showed it does not improve ranking)
    combined + defer      as combined, but help is held to the next natural pause
                          when one is <= 3 s away; it then arrives later (saves
                          less) but costs c/2 (ASSUMPTION, after Iqbal & Bailey
                          2008: interruptions at breakpoints are cheaper)
    oracle                speak exactly when the true saving exceeds c

NO LEAKAGE IN THRESHOLDS
Every threshold is chosen to maximise net value on the *training* participants
only, using inner leave-one-participant-out predictions for them, then applied
unchanged to the held-out participant. (The escalation baseline reuses the
stored held-out P(escalate) from 13_policy.py for its inner predictions; that
is a small optimistic leak in the baseline's favour.)

Outputs
    results/tables/policy_net.csv            net seconds per hour, per policy
    results/tables/policy_net_by_group.csv   the same split novice / expert
    results/tables/policy_net_boot.csv       participant-bootstrap CIs
    results/figures/policy_net.png
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES, TABLES, FIGURES, RANDOM_STATE
from person_model import load_episodes, add_person_features, trial_table

LATENCY_S = 1.0
INTERRUPT_COST_S = (1.0, 2.0, 3.0)
DEFER_MAX_WAIT_S = 3.0
PAUSE_COST_FACTOR = 0.5
N_BOOT = 2000


def _deferral_helpers():
    spec = importlib.util.spec_from_file_location(
        "deferral", Path(__file__).parent / "14_deferral.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.wait_to_next_pause


def _fit_predict(Xtr, ytr, Xte):
    from xgboost import XGBRegressor
    m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, n_jobs=-1, tree_method="hist",
                     random_state=RANDOM_STATE)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def nested_predictions(d: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, dict]:
    """Outer held-out predictions, plus for every outer fold the inner held-out
    predictions on its training participants (for choosing thresholds)."""
    X = d[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    y = np.log1p(d.cost_loose.to_numpy())
    g = d.participant_id.to_numpy()
    outer = np.full(len(d), np.nan)
    inner = {}
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        outer[te] = _fit_predict(X[tr], y[tr], X[te])
        inn = np.full(len(tr), np.nan)
        for itr, ite in LeaveOneGroupOut().split(X[tr], y[tr], g[tr]):
            inn[ite] = _fit_predict(X[tr][itr], y[tr][itr], X[tr][ite])
        inner[g[te][0]] = (tr, inn)
    return outer, inner


def best_threshold(score: np.ndarray, gain: np.ndarray, c: float) -> float:
    """Threshold on score maximising sum(gain - c) over errors with score >= t."""
    order = np.argsort(-score, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(gain[order] - c)])
    k = int(np.argmax(cum))
    if k == 0:
        return np.inf                      # staying silent is best
    return score[order][k - 1]


def main() -> None:
    d = add_person_features(load_episodes()).reset_index(drop=True)
    d = d.merge(_deferral_helpers()(), on="event_id", how="left")
    d["wait_s"] = d.wait_s.fillna(np.inf)
    d["fresh"] = (d.pm_reps_same_tv == 0).to_numpy()
    cols = [c for c in json.loads((FEATURES / "feature_groups.json").read_text())
            ["A_procedural"] if c in d.columns]
    t = trial_table()
    hours = t.duration_s.sum() / 3600
    hours_by = {0: t[t.is_expert == 0].duration_s.sum() / 3600,
                1: t[t.is_expert == 1].duration_s.sum() / 3600}
    p_hours = t.groupby("participant_id").duration_s.sum() / 3600

    print("nested held-out cost forecast (13 outer x 12 inner folds) ...")
    pred, inner = nested_predictions(d, cols)
    pesc = d.p_escalate.fillna(d.p_escalate.median()).to_numpy()
    pids = d.participant_id.to_numpy()
    fresh = d.fresh.to_numpy()
    defer = (d.wait_s <= DEFER_MAX_WAIT_S).to_numpy()

    rows, per_err = [], {}
    for bound in ("loose", "strict"):
        cost = d[f"cost_{bound}"].to_numpy()
        gain_now = np.clip(cost - LATENCY_S, 0, None)
        gain_pause = np.clip(cost - np.maximum(d.wait_s.to_numpy(), LATENCY_S), 0, None)
        for c in INTERRUPT_COST_S:
            speak = {k: np.zeros(len(d), bool) for k in
                     ("always", "fade (rule)", "escalation forecast", "cost forecast",
                      "combined", "combined + defer", "oracle")}
            speak["always"][:] = True
            speak["fade (rule)"][:] = fresh
            speak["oracle"][:] = gain_now > c
            for p, (tr, inn) in inner.items():
                te = pids == p
                g_tr = gain_now[tr]
                speak["escalation forecast"][te] = pesc[te] >= best_threshold(pesc[tr], g_tr, c)
                speak["cost forecast"][te] = pred[te] >= best_threshold(inn, g_tr, c)
                for f in (True, False):
                    m_tr, m_te = fresh[tr] == f, te & (fresh == f)
                    speak["combined"][m_te] = pred[m_te] >= best_threshold(
                        inn[m_tr], g_tr[m_tr], c)
                    # deferral: tune on the per-error value under deferred delivery
                    gd = np.where(defer[tr], gain_pause[tr] - c * PAUSE_COST_FACTOR + c,
                                  g_tr)[m_tr]
                    speak["combined + defer"][m_te] = pred[m_te] >= best_threshold(
                        inn[m_tr], gd, c)
            for name, s in speak.items():
                if name == "combined + defer":
                    v = np.where(defer, gain_pause - c * PAUSE_COST_FACTOR, gain_now - c)
                else:
                    v = gain_now - c
                val = np.where(s, v, 0.0)
                per_err[(bound, c, name)] = val
                row = dict(bound=bound, interrupt_cost_s=c, policy=name,
                           net_s_per_hour=val.sum() / hours,
                           interruptions_per_hour=s.sum() / hours,
                           share_errors_spoken=s.mean(),
                           net_pct_of_task_time=val.sum() / (hours * 3600))
                for e in (0, 1):
                    m = d.is_expert.to_numpy() == e
                    row[f"{'expert' if e else 'novice'}_net_s_per_hour"] = val[m].sum() / hours_by[e]
                    row[f"{'expert' if e else 'novice'}_interruptions_per_hour"] = s[m].sum() / hours_by[e]
                rows.append(row)
    res = pd.DataFrame(rows)

    # participant bootstrap: net per hour, and difference from the cost forecast
    rng = np.random.default_rng(RANDOM_STATE)
    up = np.unique(pids)
    boot_rows = []
    for (bound, c, name), val in per_err.items():
        per_p = pd.Series(val).groupby(pids).sum().reindex(up, fill_value=0)
        ref = pd.Series(per_err[(bound, c, "cost forecast")]).groupby(pids).sum().reindex(up, fill_value=0)
        hp = p_hours.reindex(up).to_numpy()
        bs, bd = [], []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(up), len(up))
            bs.append(per_p.to_numpy()[i].sum() / hp[i].sum())
            bd.append((per_p.to_numpy()[i] - ref.to_numpy()[i]).sum() / hp[i].sum())
        boot_rows.append(dict(bound=bound, interrupt_cost_s=c, policy=name,
                              net_lo=np.percentile(bs, 2.5), net_hi=np.percentile(bs, 97.5),
                              p_net_gt_0=float(np.mean(np.array(bs) > 0)),
                              diff_vs_cost_lo=np.percentile(bd, 2.5),
                              diff_vs_cost_hi=np.percentile(bd, 97.5)))
    boot = pd.DataFrame(boot_rows)
    res = res.merge(boot, on=["bound", "interrupt_cost_s", "policy"])

    pd.set_option("display.width", 250)
    show = ["policy", "net_s_per_hour", "net_lo", "net_hi", "interruptions_per_hour",
            "share_errors_spoken", "novice_net_s_per_hour", "expert_net_s_per_hour",
            "expert_interruptions_per_hour", "diff_vs_cost_lo", "diff_vs_cost_hi"]
    for bound in ("loose", "strict"):
        for c in INTERRUPT_COST_S:
            print(f"\n== {bound} bound, interruption costs {c:.0f} s  "
                  f"(task time {hours:.1f} h; per-hour figures)")
            print(res[(res.bound == bound) & (res.interrupt_cost_s == c)][show]
                  .round(2).to_string(index=False))
    res.to_csv(TABLES / "policy_net.csv", index=False)

    # figure: net seconds saved per hour, loose bound, c = 2 s
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    for ax, bound in zip(axes, ("loose", "strict")):
        s = res[(res.bound == bound) & (res.interrupt_cost_s == 2.0)]
        y = np.arange(len(s))
        ax.barh(y, s.net_s_per_hour, xerr=[s.net_s_per_hour - s.net_lo,
                                           s.net_hi - s.net_s_per_hour],
                color=["#B8501E" if p.startswith("combined") else "#2E6F9E" for p in s.policy])
        ax.set_yticks(y, s.policy)
        ax.axvline(0, color="k", lw=0.8)
        ax.invert_yaxis()
        ax.set_title(f"{bound} bound, 2 s per interruption")
        ax.set_xlabel("Net seconds saved per hour of work")
    fig.tight_layout()
    fig.savefig(FIGURES / "policy_net.png", dpi=160)


if __name__ == "__main__":
    main()
