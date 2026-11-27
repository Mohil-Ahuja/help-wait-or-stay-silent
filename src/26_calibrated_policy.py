"""The policy evaluation with measured, not assumed, inputs.

Two inputs were assumptions until now:
  efficacy        how much of an error's remaining cost help removes
  interrupt cost  what one interruption costs the worker

Here both are measured:
  efficacy(w)     from HoloAssist (Wang et al. 2023), where real instructors
                  corrected real mistakes (src/27_holoassist_efficacy.py). Share
                  of remaining error time removed when the instructor speaks w s
                  after onset, against self-corrected mistakes of the same task
                  still ongoing at the same moment (a conservative estimate):
                      w < 1 s: 0.09   1-2 s: 0.33   2-4 s: 0.45   > 4 s: 0.28
  interrupt cost  resumption lags measured in the literature: 0.46, 1.0, 1.7 s
                  (Iqbal & Bailey 2006) and 3.64, 5.56 s (Edwards et al. 2019)

Policies on IMPACT and Assembly101 (wait tuned leave-one-participant-out):
  silent, always (speak at onset), wait (speak at w if the error persists), oracle
  (speak only on errors where it pays, at the best w for that error).
Net seconds per hour of work, participant-bootstrap CIs for wait vs silent and
wait vs always.

Output: results/tables/calibrated_policy.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import TABLES, RANDOM_STATE
from person_model import load_episodes, add_person_features, trial_table

LATENCY_S = 1.0
WAITS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0)
COSTS = (0.46, 1.0, 1.7, 3.64, 5.56)
EFF_BINS = [(0, 1, 0.09), (1, 2, 0.33), (2, 4, 0.45), (4, 1e9, 0.28)]
N_BOOT = 2000


def eff_at(w: float, flat: float | None = None) -> float:
    if flat is not None:
        return flat
    return next(e for lo, hi, e in EFF_BINS if lo <= w < hi)


def values(cost, dur, w, c, flat=None):
    on = dur > w
    return np.where(on, eff_at(w, flat) * np.clip(cost - w - LATENCY_S, 0, None) - c, 0.0)


def run(name, e, hours_p, flat=None, rng=None):
    cost, dur, pids = e.cost_loose.to_numpy(), e.anomaly_duration.to_numpy(), e.participant_id.to_numpy()
    up = np.unique(pids)
    hp = hours_p.reindex(up).to_numpy() / 3600
    rows = []
    for c in COSTS:
        V = {w: values(cost, dur, w, c, flat) for w in WAITS}
        out = {"silent": np.zeros(len(e)), "always": V[0.0]}
        best_or = np.max(np.stack([np.maximum(V[w], 0) for w in WAITS]), axis=0)
        out["oracle"] = best_or
        wait = np.zeros(len(e)); ws = []
        for p in up:
            tr, te = pids != p, pids == p
            w_best = max(WAITS, key=lambda w: V[w][tr].sum())
            if V[w_best][tr].sum() <= 0:          # silence beats every wait on training people
                ws.append(np.inf); continue
            ws.append(w_best); wait[te] = V[w_best][te]
        out["wait (tuned)"] = wait
        per = {k: pd.Series(v).groupby(pids).sum().reindex(up).to_numpy() for k, v in out.items()}
        boot = rng.integers(0, len(up), (N_BOOT, len(up)))
        def ci(x):
            s = x[boot].sum(1) / hp[boot].sum(1); return np.percentile(s, [2.5, 97.5])
        for k, v in per.items():
            lo, hi = ci(v)
            r = dict(dataset=name, efficacy="measured by wait" if flat is None else f"flat {flat}",
                     interrupt_cost_s=c, policy=k, net_s_per_hour=v.sum() / hp.sum(), lo=lo, hi=hi)
            if k == "wait (tuned)":
                r["median_wait_s"] = float(np.median(ws))
                r["silent_folds"] = int(np.sum(np.isinf(ws)))
                dlo, dhi = ci(v - per["always"]); r["vs_always_lo"], r["vs_always_hi"] = dlo, dhi
            rows.append(r)
    return rows


def main() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    spec = importlib.util.spec_from_file_location("ww", Path(__file__).parent / "23_watchful_waiting.py")
    ww = importlib.util.module_from_spec(spec); spec.loader.exec_module(ww)
    d = add_person_features(load_episodes())
    t = trial_table()
    hours_imp = t.groupby("participant_id").duration_s.sum()
    a, hours_a = ww.a101_episodes()
    nov_new = d[(d.is_expert == 0) & (d.pm_reps_same_tv == 0)]
    tn = t[(t.is_expert == 0) & (t.reps_same_tv == 0)].groupby("participant_id").duration_s.sum()
    exp_ = d[d.is_expert == 1]
    te_ = t[t.is_expert == 1].groupby("participant_id").duration_s.sum()
    rows = []
    for name, e, h in (("IMPACT", d, hours_imp), ("IMPACT novices, new variant", nov_new, tn),
                       ("IMPACT experts", exp_, te_), ("Assembly101", a, hours_a)):
        rows += run(name, e, h, None, rng)
        rows += run(name, e, h, 0.28, rng)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "calibrated_policy.csv", index=False)
    pd.set_option("display.width", 220)
    m = res[res.efficacy == "measured by wait"]
    print(m.pivot_table(index=["dataset", "interrupt_cost_s"], columns="policy",
                        values="net_s_per_hour").round(0).to_string())
    w = m[m.policy == "wait (tuned)"][["dataset", "interrupt_cost_s", "net_s_per_hour", "lo", "hi",
                                       "median_wait_s", "silent_folds", "vs_always_lo", "vs_always_hi"]]
    print("\nWAIT POLICY, with 95% CI and CI of the gain over always-on")
    print(w.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
