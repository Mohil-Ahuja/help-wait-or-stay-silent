"""Person-model features: what an assistant could know about *this* worker.

Every feature uses only information available before the error begins:
earlier trials of the same person, and earlier moments of the current trial.
Nothing from the current error, the current trial's future, or other people's
outcomes on the held-out person leaks in.

Practice (the "ceiling dynamics" finding: saveable time falls with repetition
and jumps back on a new variant)
    pm_session_rank        trials this person has started before this one
    pm_reps_same_tv        earlier trials of the same task and variant
    pm_new_variant         first trial of a variant after practising another one
    pm_reps_same_task      earlier trials of the same task (any variant)

History (a behavioural skill estimate; gaze failed at this in 12_skill_from_gaze)
    pm_prev_trials_err_per_min   errors per minute over all earlier trials
    pm_prev_trials_cost_share    share of earlier trial time spent in error + rework
    pm_prev_trials_mean_cost     mean cost of one earlier error (s)
    pm_prev_same_tv_cost_share   the same, only over earlier trials of this task+variant
    pm_prev_trial_cost_share     the immediately preceding trial alone
    pm_has_history               0 on a person's first trial (all history is NaN)

Within the trial (cost-based versions of the existing count-based features)
    pm_trial_cost_so_far_s       error + rework seconds earlier in this trial
    pm_trial_prev_cost_s         cost of the previous error in this trial
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES

PRACTICE = ["pm_session_rank", "pm_reps_same_tv", "pm_new_variant", "pm_reps_same_task"]
HISTORY = ["pm_prev_trials_err_per_min", "pm_prev_trials_cost_share",
           "pm_prev_trials_mean_cost", "pm_prev_same_tv_cost_share",
           "pm_prev_trial_cost_share", "pm_has_history",
           "pm_trial_cost_so_far_s", "pm_trial_prev_cost_s"]
PERSON = PRACTICE + HISTORY


def load_episodes() -> pd.DataFrame:
    """Error episodes with costs, expertise, the old escalation forecast and features."""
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


def trial_table() -> pd.DataFrame:
    """One row per trial with its order in the session and its realised error cost."""
    t = pd.read_csv(PROCESSED / "trial_order.csv")[
        ["execution_id", "participant_id", "task", "variant", "duration_s", "session_rank"]]
    t = t.merge(pd.read_csv(PROCESSED / "nasa_tlx.csv")[["execution_id", "is_expert"]],
                on="execution_id", how="left")
    lab = pd.read_csv(PROCESSED / "struggle_labels.csv")
    rework = (lab.recovery_duration - lab.anomaly_duration).clip(lower=0)
    lab = lab.assign(cost_loose=lab.anomaly_duration + rework, cost_strict=rework)
    per = lab.groupby("execution_id").agg(n_err=("event_id", "size"),
                                          cost_loose=("cost_loose", "sum"),
                                          cost_strict=("cost_strict", "sum"))
    t = t.merge(per, on="execution_id", how="left").fillna(
        {"n_err": 0, "cost_loose": 0.0, "cost_strict": 0.0})
    t = t.sort_values(["participant_id", "session_rank"]).reset_index(drop=True)
    t["tv"] = t.task + "_" + t.variant
    t["share_loose"] = t.cost_loose / t.duration_s
    t["share_strict"] = t.cost_strict / t.duration_s
    # practice indicators
    t["reps_same_tv"] = t.groupby(["participant_id", "tv"]).cumcount()
    t["reps_same_task"] = t.groupby(["participant_id", "task"]).cumcount()
    first_var = t.groupby("participant_id").variant.transform("first")
    t["new_variant"] = ((t.variant != first_var) & (t.reps_same_tv == 0)).astype(int)
    return t


def _history(t: pd.DataFrame) -> pd.DataFrame:
    """Per-trial history features computed from strictly earlier trials."""
    rows = []
    for _, g in t.groupby("participant_id"):
        g = g.sort_values("session_rank")
        for i in range(len(g)):
            cur, prev = g.iloc[i], g.iloc[:i]
            same = prev[prev.tv == cur.tv]
            dur = prev.duration_s.sum()
            rows.append(dict(
                execution_id=cur.execution_id,
                pm_session_rank=i,
                pm_reps_same_tv=int(cur.reps_same_tv),
                pm_new_variant=int(cur.new_variant),
                pm_reps_same_task=int(cur.reps_same_task),
                pm_has_history=int(i > 0),
                pm_prev_trials_err_per_min=60 * prev.n_err.sum() / dur if i else np.nan,
                pm_prev_trials_cost_share=prev.cost_loose.sum() / dur if i else np.nan,
                pm_prev_trials_mean_cost=(prev.cost_loose.sum() / prev.n_err.sum()
                                          if prev.n_err.sum() else np.nan),
                pm_prev_same_tv_cost_share=(same.cost_loose.sum() / same.duration_s.sum()
                                            if len(same) else np.nan),
                pm_prev_trial_cost_share=prev.share_loose.iloc[-1] if i else np.nan,
            ))
    return pd.DataFrame(rows)


def add_person_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(_history(trial_table()), on="execution_id", how="left")
    # an earlier error's cost is only known once it has ended, so only errors
    # whose recovery finished before this onset count
    so_far = pd.Series(0.0, index=d.index)
    prev = pd.Series(np.nan, index=d.index)
    for _, g in d.groupby("execution_id"):
        ends, costs = g.recovery_end_s.to_numpy(), g.cost_loose.to_numpy()
        for idx, onset in zip(g.index, g.onset_s.to_numpy()):
            done = ends <= onset
            so_far[idx] = costs[done].sum()
            if done.any():
                prev[idx] = costs[done][np.argmax(ends[done])]
    d["pm_trial_cost_so_far_s"] = so_far
    d["pm_trial_prev_cost_s"] = prev
    return d
