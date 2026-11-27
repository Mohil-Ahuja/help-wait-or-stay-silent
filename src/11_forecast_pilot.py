"""Check-in 2 - first forecast of unproductive struggle, under LOSO-CV.

Predicts, from pre-onset evidence only, whether an anomaly episode becomes
unproductive struggle (label B from 10_struggle_label_eda.py) or is escalated to
an explicit recovery (label A). Reports AUPRC against the base rate, because the
positive class is rare and accuracy would be meaningless.

Feature groups, as in the written plan:
    A  procedural context only
    B  A + pre-onset gaze
    C  B + prior-trial workload

Groups are compared twice: on all episodes, and on the subset where gaze is
usable, so A/B/C are judged on identical rows rather than different samples.

Outputs
    results/tables/forecast_pilot.csv
    results/figures/forecast_pilot_pr.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES, TABLES, FIGURES, RANDOM_STATE, MIN_GAZE_COVERAGE

TARGETS = {"B_unproductive": "label_B_unproductive", "A_escalated": "label_A_escalated"}


def models() -> dict:
    from xgboost import XGBClassifier
    return {
        "logistic": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=RANDOM_STATE)),
        ]),
        "xgboost": XGBClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_STATE,
            n_jobs=-1, tree_method="hist", eval_metric="logloss"),
    }


def loso_predict(df: pd.DataFrame, cols: list[str], y: np.ndarray, est) -> np.ndarray:
    """Out-of-fold probabilities, holding out one participant at a time."""
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    oof = np.full(len(df), np.nan)
    logo = LeaveOneGroupOut()
    for tr, te in logo.split(X, y, df.participant_id):
        if len(np.unique(y[tr])) < 2:          # a fold with one class cannot train
            continue
        m = clone(est)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    base = float(y.mean())
    if len(np.unique(y)) < 2:
        return dict(n=int(len(y)), base_rate=base, auprc=np.nan, lift=np.nan,
                    auroc=np.nan, brier=np.nan)
    ap = float(average_precision_score(y, p))
    return dict(n=int(len(y)), base_rate=base, auprc=ap, lift=ap / base,
                auroc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)))


def main() -> None:
    labels = pd.read_csv(PROCESSED / "struggle_labels.csv")
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    groups = json.loads((FEATURES / "feature_groups.json").read_text())

    df = fm.merge(labels[["event_id", "label_A_escalated", "label_B_unproductive"]],
                  on="event_id", how="inner")
    print(f"episodes matched to features: {len(df)} / {len(labels)}")

    gcol = "g_w10_coverage"
    gaze_ok = df[gcol].fillna(0) >= MIN_GAZE_COVERAGE if gcol in df else pd.Series(False, index=df.index)

    A = [c for c in groups["A_procedural"] if c in df.columns]
    G = [c for c in groups["gaze_primary_window"] if c in df.columns]
    W = [c for c in groups["workload"] if c in df.columns]
    feature_sets = {"A procedural": A, "B A+gaze": A + G, "C A+gaze+workload": A + G + W}

    rows, curves = [], {}
    for tname, tcol in TARGETS.items():
        y_all = df[tcol].to_numpy(int)
        for subset_name, mask in (("all episodes", pd.Series(True, index=df.index)),
                                  ("gaze-usable subset", gaze_ok)):
            sub = df[mask].reset_index(drop=True)
            y = sub[tcol].to_numpy(int)
            if y.sum() < 20:
                continue
            for fname, cols in feature_sets.items():
                if subset_name == "all episodes" and fname != "A procedural":
                    pass  # gaze is mostly NaN here; still run, trees handle it
                for mname, est in models().items():
                    p = loso_predict(sub, cols, y, est)
                    res = evaluate(y, p)
                    rows.append(dict(target=tname, subset=subset_name, features=fname,
                                     model=mname, **res))
                    if (tname == "B_unproductive" and subset_name == "gaze-usable subset"
                            and mname == "xgboost"):
                        curves[fname] = (y[np.isfinite(p)], p[np.isfinite(p)])

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "forecast_pilot.csv", index=False)

    print("\n=== forecast of unproductive struggle (LOSO-CV, out-of-fold) ===")
    print("AUPRC vs base rate; lift = AUPRC / base rate (1.0 = no better than chance)\n")
    for tname in TARGETS:
        t = out[out.target == tname]
        if t.empty:
            continue
        print(f"--- target: {tname} ---")
        print(t[["subset", "features", "model", "n", "base_rate", "auprc",
                 "lift", "auroc", "brier"]].round(3).to_string(index=False))
        print()

    if curves:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for fname, (y, p) in curves.items():
            prec, rec, _ = precision_recall_curve(y, p)
            ax.plot(rec, prec, label=f"{fname} (AP={average_precision_score(y,p):.3f})")
        base = float(np.mean(list(curves.values())[0][0]))
        ax.axhline(base, ls="--", color="#888", label=f"base rate = {base:.3f}")
        ax.set_xlabel("recall"); ax.set_ylabel("precision")
        ax.set_title("Unproductive struggle, out-of-fold (XGBoost)")
        ax.legend(fontsize=9)
        fig.tight_layout(); fig.savefig(FIGURES / "forecast_pilot_pr.png", dpi=150)
        plt.close(fig)

    print(f"wrote {TABLES/'forecast_pilot.csv'} and {FIGURES/'forecast_pilot_pr.png'}")


if __name__ == "__main__":
    main()
