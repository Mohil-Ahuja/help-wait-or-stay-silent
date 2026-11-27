"""What real help does, measured on HoloAssist (Wang et al. 2023, CDLAv2).

HoloAssist pairs a task performer with a live instructor. Every fine-grained
action is labelled correct, "wrong, corrected by instructor verbally" or "wrong,
corrected by student"; every utterance has a purpose such as "correct the wrong
action". That lets us measure two inputs our policy otherwise assumes.

1. TIMING. Each instructor-corrected mistake is linked to the first "correct the
   wrong action" utterance that starts between 1 s before the mistake and 15 s
   after it ends. Delay = utterance start - mistake start.

2. EFFICACY (landmark matching). For an utterance made d s into a still-ongoing
   mistake, the remaining mistake time after it is compared with the mean
   remaining time of self-corrected mistakes of the same task (or same task and
   verb) that were still ongoing at d. Efficacy = 1 - remaining_helped / remaining_cf.
   Conservative: instructors pick mistakes the performer had not noticed, which
   would likely have run longer, so the counterfactual is if anything too short.
   Measures only the wrong action itself, not any later rework.

CI: bootstrap over recording sessions.
Outputs: results/tables/holo_instructor_timing.csv, holo_efficacy.csv, holo_efficacy_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, TABLES
from holoassist_parse import load

BINS = [(0, 1), (1, 2), (2, 4), (4, 1e9)]


def timing(a, c):
    corr = c[c.purpose.str.contains("correct the wrong action", na=False)]
    ins = a[a.correctness.str.startswith("Wrong Action, corrected by instructor", na=False)]
    cg = corr.groupby("video")
    rows = []
    for v, g in ins.groupby("video"):
        if v not in cg.groups:
            continue
        u = cg.get_group(v).sort_values("start")
        for _, x in g.iterrows():
            m = u[(u.start >= x.start - 1) & (u.start <= x.end + 15)]
            if len(m):
                rows.append(dict(video=v, task=x.task, verb=x.verb, start=x.start, end=x.end,
                                 speak=m.start.iloc[0]))
    L = pd.DataFrame(rows)
    L["delay"] = L.speak - L.start
    L["after_end"] = L.speak > L.end
    return L


def efficacy(L, slf, keys):
    L = L[~L.after_end & (L.delay >= 0)]
    pools = {(k if isinstance(k, tuple) else (k,)): g for k, g in slf.groupby(keys)}
    res = []
    for _, x in L.iterrows():
        k = tuple(x[keys])
        pool = pools.get(k)
        if pool is None:
            continue
        pool = pool[pool.dur > x.delay]
        if len(pool) >= 5:
            res.append(dict(video=x.video, delay=x.delay, rem_help=x.end - x.speak,
                            rem_cf=(pool.dur - x.delay).mean()))
    return pd.DataFrame(res)


def eff_ci(r, rng):
    idx = r.groupby("video").indices
    vids = np.array(list(idx))
    b = []
    for _ in range(2000):
        s = r.iloc[np.concatenate([idx[v] for v in rng.choice(vids, len(vids))])]
        b.append(1 - s.rem_help.sum() / s.rem_cf.sum())
    return 1 - r.rem_help.sum() / r.rem_cf.sum(), *np.percentile(b, [2.5, 97.5])


def main() -> None:
    a, c = load()
    a["dur"] = a.end - a.start
    slf = a[a.correctness.str.startswith("Wrong Action, corrected by student", na=False)]
    L = timing(a, c)
    L.to_csv(TABLES / "holo_instructor_timing.csv", index=False)
    print(f"instructor-corrected mistakes linked to a correction utterance: {len(L)}")
    print("delay quantiles (s):", L.delay.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
    print(f"within 1 s {np.mean(L.delay <= 1):.0%}, within 2 s {np.mean(L.delay <= 2):.0%}, "
          f"after the mistake ended {L.after_end.mean():.0%}")
    rng = np.random.default_rng(0)
    rows = []
    for name, keys in (("same task", ["task"]), ("same task and verb", ["task", "verb"])):
        r = efficacy(L, slf, keys)
        if name == "same task":
            r.to_csv(TABLES / "holo_efficacy.csv", index=False)
        e, lo, hi = eff_ci(r, rng)
        rows.append(dict(matching=name, delay="all", n=len(r), efficacy=e, lo=lo, hi=hi))
        for b0, b1 in BINS:
            s = r[(r.delay >= b0) & (r.delay < b1)]
            e, lo, hi = eff_ci(s, rng)
            rows.append(dict(matching=name, delay=f"{b0}-{b1 if b1 < 1e8 else 'inf'} s", n=len(s),
                             efficacy=e, lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    print(out.round(2).to_string(index=False))
    out.to_csv(TABLES / "holo_efficacy_summary.csv", index=False)


if __name__ == "__main__":
    main()
