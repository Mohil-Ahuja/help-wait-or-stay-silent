"""Phase 3 - baselines and interpretable models under LOSO-CV.

Trains the naive baselines (Step 3.2) and Ridge / Random Forest / XGBoost
(Step 3.3) on the full feature set, reports MAE / RMSE / R^2 / Spearman
(Step 3.4), and runs the error analysis (Step 3.7).

Outputs
    results/tables/model_comparison.csv
    results/tables/model_folds.csv
    results/tables/error_analysis_by_type.csv
    results/tables/error_analysis_worst_events.csv
    data/processed/oof_predictions.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FEATURES, PROCESSED, TABLES, TARGET, ANOMALY_TYPES
from modeling import make_models, run_loso, summarise


def load_matrix() -> tuple[pd.DataFrame, dict]:
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    groups = json.loads((FEATURES / "feature_groups.json").read_text())
    return fm, groups


def error_analysis(fm: pd.DataFrame, preds: pd.DataFrame, model: str) -> None:
    p = preds[preds.model == model].merge(
        fm[["event_id", "participant_id", "execution_id", "task", "onset_s",
            "p_trial_elapsed_frac", "p_prior_anomalies_in_trial",
            *[f"p_type_{t}" for t in ANOMALY_TYPES]]],
        on="event_id", how="left")
    p["abs_error"] = (p.y_true - p.y_pred).abs()
    p["signed_error"] = p.y_pred - p.y_true

    rows = []
    for t in ANOMALY_TYPES:
        s = p[p[f"p_type_{t}"] == 1]
        if len(s):
            rows.append(dict(stratum=f"type:{t}", n=len(s),
                             mae=s.abs_error.mean(), bias=s.signed_error.mean(),
                             mean_true=s.y_true.mean()))
    for pid, s in p.groupby("participant_id"):
        rows.append(dict(stratum=f"participant:{pid}", n=len(s),
                         mae=s.abs_error.mean(), bias=s.signed_error.mean(),
                         mean_true=s.y_true.mean()))
    for label, s in (("trial_half:early", p[p.p_trial_elapsed_frac < 0.5]),
                     ("trial_half:late", p[p.p_trial_elapsed_frac >= 0.5]),
                     ("first_anomaly_in_trial", p[p.p_prior_anomalies_in_trial == 0]),
                     ("later_anomaly_in_trial", p[p.p_prior_anomalies_in_trial > 0]),
                     ("task:Disassembly", p[p.task == "Disassembly"]),
                     ("task:Reassembly", p[p.task == "Reassembly"])):
        if len(s):
            rows.append(dict(stratum=label, n=len(s), mae=s.abs_error.mean(),
                             bias=s.signed_error.mean(), mean_true=s.y_true.mean()))
    ea = pd.DataFrame(rows).sort_values("mae", ascending=False)
    ea.to_csv(TABLES / "error_analysis_by_type.csv", index=False)

    worst = p.nlargest(25, "abs_error")[
        ["event_id", "participant_id", "task", "y_true", "y_pred",
         "abs_error", "onset_s", "p_trial_elapsed_frac"]]
    worst.to_csv(TABLES / "error_analysis_worst_events.csv", index=False)

    print(f"\n--- error analysis ({model}) ---")
    print(ea.head(12).round(3).to_string(index=False))
    print("\nworst-predicted events:")
    print(worst.head(8).round(2).to_string(index=False))


def main() -> None:
    fm, groups = load_matrix()
    feats = groups["C_full"]
    feats = [c for c in feats if c in fm.columns]
    print(f"events {len(fm)} | participants {fm.participant_id.nunique()} | "
          f"features {len(feats)}")
    print(f"target: {TARGET}  mean {fm[TARGET].mean():.2f}s  "
          f"median {fm[TARGET].median():.2f}s  sd {fm[TARGET].std():.2f}s")

    folds, preds = run_loso(fm, feats, make_models(), include_baselines=True)
    summary = summarise(folds, preds)

    folds.to_csv(TABLES / "model_folds.csv", index=False)
    summary.to_csv(TABLES / "model_comparison.csv", index=False)
    preds.to_csv(PROCESSED / "oof_predictions.csv", index=False)

    cols = ["model", "mae_mean", "mae_sd", "rmse_mean", "r2_mean",
            "spearman_mean", "pooled_mae", "pooled_rmse", "pooled_r2",
            "pooled_spearman"]
    print("\n=== LOSO-CV model comparison (target in seconds) ===")
    print(summary[cols].round(3).to_string(index=False))

    print("\n=== per-fold MAE (seconds) ===")
    pivot = folds.pivot(index="fold", columns="model", values="mae")
    n_by_fold = folds.groupby("fold").n.first()
    pivot.insert(0, "n_events", n_by_fold)
    print(pivot.round(2).to_string())

    error_analysis(fm, preds, "xgboost")
    print(f"\nwrote {TABLES/'model_comparison.csv'}")


if __name__ == "__main__":
    main()
