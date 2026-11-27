"""Shared LOSO-CV harness, estimators and metrics.

Design notes
------------
*Target transform.* `recovery_duration` is strongly right-skewed (median 2.6 s,
max 195 s), so every regressor is fitted on log1p(y) and its predictions are
mapped back with expm1. All reported errors are in seconds.

*Splitting.* `LeaveOneGroupOut` over `participant_id` only - 13 folds, never a
random event-level split.

*Baseline 3.* The plan asks for a per-participant-mean baseline. Under strict
LOSO the held-out participant contributes nothing to training, so a mean over
their own events is not computable from the training fold. We instead use the
deployable analogue that carries the same intent: the participant's mean recovery
duration over their own *previously completed trials* (`h_prior_mean_recovery`),
falling back to the training-set mean before their first trial. This is available
to a real system at decision time and is reported as `prior_history_mean`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import RANDOM_STATE, TARGET

GROUP = "participant_id"


# ------------------------------------------------------------------ estimators
def make_models() -> dict:
    from xgboost import XGBRegressor
    return {
        "ridge": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=200, max_depth=10, min_samples_leaf=5,
                random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "xgboost": XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_STATE,
            n_jobs=-1, tree_method="hist"),
    }


# --------------------------------------------------------------------- metrics
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < 2:
        return dict(n=len(y_true), mae=np.nan, rmse=np.nan, r2=np.nan,
                    spearman=np.nan, mae_log=np.nan)
    rho = spearmanr(y_true, y_pred).statistic if np.std(y_pred) > 0 else np.nan
    return dict(
        n=int(len(y_true)),
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        r2=float(r2_score(y_true, y_pred)),
        spearman=float(rho) if rho is not None else np.nan,
        mae_log=float(mean_absolute_error(np.log1p(y_true), np.log1p(np.clip(y_pred, 0, None)))),
    )


# ---------------------------------------------------------------------- splits
def loso_splits(df: pd.DataFrame):
    logo = LeaveOneGroupOut()
    groups = df[GROUP].to_numpy()
    for tr, te in logo.split(df, df[TARGET], groups):
        yield df[GROUP].iloc[te[0]], tr, te


# ------------------------------------------------------------------- baselines
def baseline_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Naive predictors the model has to beat (Step 3.2)."""
    from config import ANOMALY_TYPES
    y_tr = train[TARGET].to_numpy()
    log_mean = float(np.expm1(np.mean(np.log1p(y_tr))))
    preds = {"global_mean": np.full(len(test), float(y_tr.mean())),
             "global_median": np.full(len(test), float(np.median(y_tr)))}

    # per-anomaly-type mean, over the multi-label type indicators
    type_cols = [f"p_type_{t}" for t in ANOMALY_TYPES if f"p_type_{t}" in train.columns]
    if type_cols:
        means = {}
        for c in type_cols:
            m = train.loc[train[c] == 1, TARGET]
            means[c] = float(np.expm1(np.mean(np.log1p(m)))) if len(m) else log_mean
        rows = []
        for _, r in test.iterrows():
            hit = [means[c] for c in type_cols if r[c] == 1]
            rows.append(float(np.mean(hit)) if hit else log_mean)
        preds["anomaly_type_mean"] = np.asarray(rows)

    # participant history (see module docstring)
    if "h_prior_mean_recovery" in test.columns:
        preds["prior_history_mean"] = (
            test["h_prior_mean_recovery"].fillna(float(y_tr.mean())).to_numpy())
    return preds


# ------------------------------------------------------------------- CV driver
def run_loso(df: pd.DataFrame, feature_cols: list[str], models: dict,
             include_baselines: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-fold metrics, per-event out-of-fold predictions)."""
    fold_rows, pred_rows = [], []
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_all = df[TARGET].to_numpy(float)

    for pid, tr_idx, te_idx in loso_splits(df):
        train, test = df.iloc[tr_idx], df.iloc[te_idx]
        Xtr, Xte = X_all.iloc[tr_idx], X_all.iloc[te_idx]
        ytr_log = np.log1p(y_all[tr_idx])
        yte = y_all[te_idx]

        fold_preds = {}
        if include_baselines:
            fold_preds.update(baseline_predictions(train, test))
        for name, est in models.items():
            from sklearn.base import clone
            m = clone(est)
            if name == "xgboost":
                m.fit(Xtr, ytr_log)                     # native NaN handling
            else:
                m.fit(Xtr, ytr_log)
            fold_preds[name] = np.expm1(m.predict(Xte))

        for name, yp in fold_preds.items():
            yp = np.clip(np.asarray(yp, float), 0.0, None)
            fold_rows.append(dict(fold=pid, model=name, **regression_metrics(yte, yp)))
            for eid, yt, p in zip(test.event_id, yte, yp):
                pred_rows.append(dict(fold=pid, model=name, event_id=eid,
                                      y_true=float(yt), y_pred=float(p)))

    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows)


def summarise(folds: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- sd across folds, plus pooled out-of-fold metrics.

    Per-fold R^2 is unstable when a fold holds few events, so the pooled columns
    (computed once over all out-of-fold predictions) are the headline numbers.
    """
    agg = (folds.groupby("model")
           .agg(folds_n=("fold", "nunique"),
                mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
                rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"))
           .reset_index())
    pooled = (preds.groupby("model")
              .apply(lambda g: pd.Series(regression_metrics(g.y_true, g.y_pred)),
                     include_groups=False)
              .add_prefix("pooled_").reset_index())
    return agg.merge(pooled, on="model").sort_values("pooled_mae")
