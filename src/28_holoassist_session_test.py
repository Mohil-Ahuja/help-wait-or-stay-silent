"""End-to-end check of the claim on real human help (HoloAssist).

Our claim: speaking at error onset is worse than waiting ~2 s and speaking only
if the error persists. HoloAssist instructors differ in how long they wait, so
we compare SESSIONS by the instructor's habitual delay.

Predictions, stated before running (from the claim):
  P1  more of the session's mistakes are corrected by the performer themselves
  P2  fewer "correct the wrong action" utterances per mistake (fewer interruptions)
  P3  the task takes no longer (log session duration, same task)
  P4  the share of session time spent in wrong actions is no higher

Exposure: median delay (s) from mistake onset to the instructor's correction
utterance, over that session's instructor-corrected mistakes (>= 2 linked).
Groups: instant < 1 s, ~2 s = 1-3 s, late > 3 s (reference: instant).
Models: OLS with task fixed effects, HC3 SEs; controls log(#actions) and the
mistake rate (mistakes per action), so a session is compared with sessions of
the same task, amount of work and error-proneness.
Robustness: continuous delay with a quadratic term; dropping the 20% longest
sessions; requiring >= 4 linked corrections.

Observational: instructors were not assigned their delay. Performer identity is
not in the session names, so performer fixed effects are impossible.

Outputs: results/tables/holo_sessions.csv, holo_session_test.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, TABLES

OUTCOMES = {"P1_self_share": "share of mistakes self-corrected",
            "P2_corr_per_mistake": "correction utterances per mistake",
            "P3_log_duration": "log session duration (s)",
            "P4_err_share": "share of time in wrong actions"}


def sessions() -> pd.DataFrame:
    a = pd.read_parquet(PROCESSED / "holo_actions.parquet")
    c = pd.read_parquet(PROCESSED / "holo_conv.parquet")
    L = pd.read_csv(TABLES / "holo_instructor_timing.csv")
    a["dur"] = a.end - a.start
    wrong = a.correctness.str.startswith("Wrong Action", na=False)
    a["is_wrong"] = wrong
    a["is_self"] = a.correctness.str.contains("corrected by student", na=False)
    a["is_instr"] = a.correctness.str.contains("corrected by instructor", na=False)
    a["wrong_dur"] = np.where(wrong, a.dur, 0.0)
    s = a.groupby("video").agg(task=("task", "first"), n_actions=("dur", "size"),
                               start=("start", "min"), end=("end", "max"),
                               n_wrong=("is_wrong", "sum"), n_self=("is_self", "sum"),
                               n_instr=("is_instr", "sum"), wrong_time=("wrong_dur", "sum"))
    corr = c[c.purpose.str.contains("correct the wrong action", na=False)].groupby("video").size()
    s["n_corr_utt"] = corr.reindex(s.index).fillna(0)
    s["duration"] = s.end - s.start
    d = L[L.delay >= 0].groupby("video").delay.agg(["median", "size"]).rename(
        columns={"median": "delay", "size": "n_linked"})
    s = s.join(d, how="inner")
    s = s[(s.n_linked >= 2) & (s.duration > 0)]
    s["P1_self_share"] = s.n_self / (s.n_self + s.n_instr)
    s["P2_corr_per_mistake"] = s.n_corr_utt / s.n_wrong
    s["P3_log_duration"] = np.log(s.duration)
    s["P4_err_share"] = s.wrong_time / s.duration
    s["log_actions"] = np.log(s.n_actions)
    s["mistake_rate"] = s.n_wrong / s.n_actions
    s["grp"] = pd.cut(s.delay, [-0.01, 1, 3, 1e9], labels=["instant", "about2s", "late"])
    return s


def fit(s, y, spec):
    f = {"groups": f"{y} ~ C(grp, Treatment('instant')) + C(task) + log_actions + mistake_rate",
         "quadratic": f"{y} ~ delay + I(delay**2) + C(task) + log_actions + mistake_rate"}[spec]
    return smf.ols(f, data=s).fit(cov_type="HC3")


def main() -> None:
    s = sessions()
    s.to_csv(TABLES / "holo_sessions.csv")
    print(f"sessions {len(s)}, tasks {s.task.nunique()}; groups: {s.grp.value_counts().to_dict()}")
    print(s.groupby("grp")[list(OUTCOMES) + ["n_wrong", "duration", "mistake_rate"]].mean().round(3).to_string())
    rows = []
    variants = {"main": s, "drop longest 20%": s[s.duration <= s.duration.quantile(0.8)],
                ">= 4 linked": s[s.n_linked >= 4]}
    for vname, sv in variants.items():
        for y in OUTCOMES:
            m = fit(sv, y, "groups")
            for g in ("about2s", "late"):
                term = f"C(grp, Treatment('instant'))[T.{g}]"
                lo, hi = m.conf_int().loc[term]
                rows.append(dict(variant=vname, outcome=y, term=f"{g} vs instant", coef=m.params[term],
                                 lo=lo, hi=hi, p=m.pvalues[term], n=int(m.nobs)))
            if vname == "main":
                q = fit(sv, y, "quadratic")
                b1, b2 = q.params["delay"], q.params["I(delay ** 2)"]
                rows.append(dict(variant=vname, outcome=y, term="quadratic: delay", coef=b1,
                                 lo=q.conf_int().loc["delay"][0], hi=q.conf_int().loc["delay"][1],
                                 p=q.pvalues["delay"], n=int(q.nobs),
                                 vertex_s=(-b1 / (2 * b2)) if b2 != 0 else np.nan))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))
    res.to_csv(TABLES / "holo_session_test.csv", index=False)


if __name__ == "__main__":
    main()
