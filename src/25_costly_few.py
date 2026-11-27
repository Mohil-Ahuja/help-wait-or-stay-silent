"""The costly few: detect the errors worth an interruption, directly.

Earlier rankers predict an error's cost and threshold it. Here the target is the
decision itself: at wait w after onset, is the error still unfolding AND will
speaking now save more than an interruption costs?

    y_w = 1  if  anomaly_duration > w  and  (cost - w - latency) > c

Classifiers are trained only on errors still ongoing at w (that is all an
assistant at time w would act on). Interruption cost c in {2, 4} s: resumption
lags measured in the literature run 0.46-1.7 s (Iqbal & Bailey 2006, desktop
tasks) to 3.6-5.6 s (Edwards et al. 2019, language tasks), before the time to
hear the message itself.

Feature sets: procedural (29) · + gaze, 10 s window (20) · + person model (12)
Models: XGBoost classifier · L2 logistic regression · and, as reference, the
        cost regressor of 17/19 (procedural)
Evaluation: AUPRC on held-out participants (outer LOPO), and net seconds per
        hour with the decision threshold tuned on inner LOPO predictions of the
        training participants only.

Output: results/tables/costly_few.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import FEATURES, TABLES, RANDOM_STATE
from person_model import PERSON, load_episodes, add_person_features, trial_table

LATENCY_S = 1.0
WAITS = (0.0, 2.0, 3.0)
COSTS = (2.0, 4.0)


def make_model(kind: str, pos_rate: float):
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=3, n_jobs=-1,
                             tree_method="hist", eval_metric="logloss",
                             scale_pos_weight=(1 - pos_rate) / max(pos_rate, 1e-3),
                             random_state=RANDOM_STATE)
    if kind == "logit":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
    if kind == "cost-reg":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, n_jobs=-1, tree_method="hist",
                            random_state=RANDOM_STATE)
    raise ValueError(kind)


def fit_predict(kind, X, y, ycost, tr, te):
    m = make_model(kind, y[tr].mean())
    if kind == "cost-reg":
        m.fit(X[tr], ycost[tr]); return m.predict(X[te])
    if y[tr].min() == y[tr].max():
        return np.full(len(te), y[tr].mean())
    m.fit(X[tr], y[tr]); return m.predict_proba(X[te])[:, 1]


def best_thr(score, v):
    order = np.argsort(-score, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(v[order])])
    k = int(np.argmax(cum))
    return np.inf if k == 0 else score[order][k - 1]


def main() -> None:
    d = add_person_features(load_episodes()).reset_index(drop=True)
    groups = json.loads((FEATURES / "feature_groups.json").read_text())
    proc = [c for c in groups["A_procedural"] if c in d.columns]
    gaze = [c for c in groups["B_procedural_gaze"] if c not in proc and c in d.columns]
    sets = {"procedural": proc, "+ gaze": proc + gaze, "+ person": proc + PERSON}
    hours = trial_table().duration_s.sum() / 3600
    pids_all = d.participant_id.to_numpy()

    rows = []
    for c in COSTS:
        for w in WAITS:
            on = (d.anomaly_duration > w).to_numpy()
            sub = d[on].reset_index(drop=True)
            gain = np.clip(sub.cost_loose.to_numpy() - w - LATENCY_S, 0, None)
            v = gain - c                                     # value of speaking
            y = (v > 0).astype(int)
            ycost = np.log1p(sub.cost_loose.to_numpy())
            g = sub.participant_id.to_numpy()
            base = dict(interrupt_cost_s=c, wait_s=w, ongoing=len(sub), positives=int(y.sum()),
                        base_rate=y.mean())
            # reference policies on this (c, w)
            rows.append({**base, "features": "-", "model": "speak on all ongoing",
                         "net_s_per_hour": v.sum() / hours, "auprc": y.mean()})
            rows.append({**base, "features": "-", "model": "oracle",
                         "net_s_per_hour": v[v > 0].sum() / hours, "auprc": 1.0})
            for fs, cols in sets.items():
                X = sub[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
                for kind in ("xgb", "logit", "cost-reg"):
                    if kind == "cost-reg" and fs != "procedural":
                        continue
                    outer = np.zeros(len(sub))
                    net = np.zeros(len(sub))
                    for tr, te in LeaveOneGroupOut().split(X, y, g):
                        outer[te] = fit_predict(kind, X, y, ycost, tr, te)
                        inner = np.zeros(len(tr))
                        for itr, ite in LeaveOneGroupOut().split(X[tr], y[tr], g[tr]):
                            inner[ite] = fit_predict(kind, X[tr], y[tr], ycost[tr], itr, ite)
                        thr = best_thr(inner, v[tr])
                        net[te] = np.where(outer[te] >= thr, v[te], 0.0)
                    rows.append({**base, "features": fs, "model": kind,
                                 "net_s_per_hour": net.sum() / hours,
                                 "auprc": average_precision_score(y, outer),
                                 "spoken_per_hour": float((net != 0).sum() / hours)})
                    print(f"c={c} w={w} {fs:11s} {kind:8s} AUPRC {rows[-1]['auprc']:.3f} "
                          f"(base {y.mean():.3f})  net {rows[-1]['net_s_per_hour']:.0f} s/h", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "costly_few.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
