"""Permutation importance for the escalation forecast.

results/tables/permutation_importance.csv came from 06_ablation.py, which ran
against the ORIGINAL regression target (log recovery_duration) and scored the
drop in R-squared. That target was abandoned when 10_struggle_label_eda.py
showed duration mislabels long-but-clean errors, so those importances describe a
model the project no longer uses.

This recomputes importance for the model we actually report: XGBoost on the 29
procedural features, predicting label A (did the error escalate into an explicit
recovery), scored as the drop in average precision - the same metric the forecast
is reported in.

Held out by participant, as everywhere else. A fold is scored only when its test
split has enough positives for average precision to mean anything.

Outputs
    results/tables/permutation_importance_escalation.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES, TABLES, RANDOM_STATE

MIN_TEST_ROWS = 20
MIN_TEST_POS = 3
N_REPEATS = 10


def main() -> None:
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    labels = pd.read_csv(PROCESSED / "struggle_labels.csv")
    groups = json.loads((FEATURES / "feature_groups.json").read_text())

    df = fm.merge(labels[["event_id", "label_A_escalated"]], on="event_id")
    cols = [c for c in groups["A_procedural"] if c in df.columns]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    y = df.label_A_escalated.to_numpy(int)

    from xgboost import XGBClassifier
    est = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        random_state=RANDOM_STATE, n_jobs=-1,
                        tree_method="hist", eval_metric="logloss")

    rows, used, skipped = [], [], []
    for tr, te in LeaveOneGroupOut().split(X, y, df.participant_id):
        pid = df.participant_id.iloc[te[0]]
        if len(te) < MIN_TEST_ROWS or y[te].sum() < MIN_TEST_POS:
            skipped.append(pid)
            continue
        m = clone(est).fit(X.iloc[tr], y[tr])
        pi = permutation_importance(m, X.iloc[te], y[te], n_repeats=N_REPEATS,
                                    scoring="average_precision",
                                    random_state=RANDOM_STATE, n_jobs=1)
        used.append(pid)
        for c, mu in zip(cols, pi.importances_mean):
            rows.append(dict(fold=pid, feature=c, importance=mu))

    perm = (pd.DataFrame(rows).groupby("feature")
            .importance.agg(["mean", "std", "count"]).reset_index()
            .sort_values("mean", ascending=False))
    perm.to_csv(TABLES / "permutation_importance_escalation.csv", index=False)

    print(f"folds scored {len(used)} | skipped for too few positives {len(skipped)}")
    print("drop in average precision when the feature is shuffled\n")
    print(perm.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
