"""The break-even rule: when is an interruption worth it, and for whom?

Speaking on every error of a group pays off exactly when
    c  <  efficacy * E[max(cost - latency, 0)]
i.e. when one interruption costs less than the average saving it buys. This
script reports that break-even interruption cost c* (at efficacy 1; halve it for
efficacy 0.5) per group, with participant-bootstrap CIs. Cost = loose bound,
validated by 22_counterfactual_cost.py.

Output: results/tables/breakeven_rule.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import TABLES, RANDOM_STATE
from person_model import load_episodes, add_person_features

LATENCY_S = 1.0


def saving(x: pd.DataFrame) -> float:
    return float(np.clip(x.cost_loose - LATENCY_S, 0, None).mean())


def main() -> None:
    spec = importlib.util.spec_from_file_location("ww", Path(__file__).parent / "23_watchful_waiting.py")
    ww = importlib.util.module_from_spec(spec); spec.loader.exec_module(ww)
    d = add_person_features(load_episodes())
    a, _ = ww.a101_episodes()
    rng = np.random.default_rng(RANDOM_STATE)
    nov = d[d.is_expert == 0]
    groups = [("IMPACT all", d), ("IMPACT novice", nov), ("IMPACT expert", d[d.is_expert == 1]),
              ("IMPACT novice, new task-variant", nov[nov.pm_reps_same_tv == 0]),
              ("IMPACT novice, practised", nov[nov.pm_reps_same_tv > 0]),
              ("Assembly101 all", a)]
    rows = []
    for name, x in groups:
        idx = x.groupby("participant_id").indices
        p = np.array(list(idx))
        b = [saving(x.iloc[np.concatenate([idx[q] for q in rng.choice(p, len(p))])]) for _ in range(1000)]
        rows.append(dict(group=name, errors=len(x), people=len(p), breakeven_c_eff1=saving(x),
                         ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5),
                         breakeven_c_eff05=saving(x) / 2))
    r = pd.DataFrame(rows)
    print(r.round(2).to_string(index=False))
    r.to_csv(TABLES / "breakeven_rule.csv", index=False)


if __name__ == "__main__":
    main()
