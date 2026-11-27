"""Phase 3.5 / 3.6 - feature-group ablation and SHAP feature importance.

Ablation (Step 3.5) retrains the primary model under LOSO-CV on
    A  procedural context only
    B  A + pre-onset gaze
    C  B + prior-trial workload
which is the direct test of H1 (A beats naive), H2 (gaze adds) and H3 (workload
adds). A gaze-window sweep repeats B at each pre-onset window length, and a
gaze-only variant checks that gaze carries signal on its own.

Because gaze is only available for the subset of events with enough pre-onset
tracker coverage, every ablation row is also recomputed on the common subset of
events for which *all* groups are defined, so A / B / C are compared on identical
rows rather than on different samples.

Importance (Step 3.6): SHAP TreeExplainer on out-of-fold XGBoost models plus a
permutation-importance cross-check.

Outputs
    results/tables/ablation.csv
    results/tables/ablation_windows.csv
    results/tables/permutation_importance.csv
    results/shap/shap_summary.png, shap_bar.png, shap_dependence_*.png
    results/shap/shap_mean_abs.csv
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
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).parent))
from config import (FEATURES, TABLES, SHAP_DIR, TARGET, RANDOM_STATE,
                    PRE_ONSET_WINDOWS_S, MIN_GAZE_COVERAGE, PRIMARY_WINDOW_S)
from modeling import make_models, run_loso, summarise, loso_splits

PRIMARY = "xgboost"


def gaze_usable_mask(fm: pd.DataFrame, window: float) -> pd.Series:
    col = f"g_w{int(window)}_coverage"
    if col not in fm.columns:
        return pd.Series(False, index=fm.index)
    return fm[col].fillna(0) >= MIN_GAZE_COVERAGE


def run_group(fm: pd.DataFrame, cols: list[str], label: str,
              subset: pd.Series | None = None) -> dict:
    df = fm if subset is None else fm[subset].reset_index(drop=True)
    cols = [c for c in cols if c in df.columns]
    if df[TARGET].nunique() < 3 or df.participant_id.nunique() < 3:
        return {}
    folds, preds = run_loso(df, cols, {PRIMARY: make_models()[PRIMARY]},
                            include_baselines=False)
    s = summarise(folds, preds).iloc[0]
    return dict(group=label, n_events=len(df), n_features=len(cols),
                n_participants=df.participant_id.nunique(),
                mae_mean=s.mae_mean, mae_sd=s.mae_sd, rmse_mean=s.rmse_mean,
                r2_mean=s.r2_mean, spearman_mean=s.spearman_mean,
                pooled_mae=s.pooled_mae, pooled_rmse=s.pooled_rmse,
                pooled_r2=s.pooled_r2, pooled_spearman=s.pooled_spearman)


def ablation(fm: pd.DataFrame, groups: dict) -> pd.DataFrame:
    A = groups["A_procedural"]
    Bg = groups["gaze_primary_window"]
    W = groups["workload"]
    have_gaze = bool(Bg) and any(c in fm.columns for c in Bg)
    common = gaze_usable_mask(fm, PRIMARY_WINDOW_S) if have_gaze else None

    rows = []
    for label, cols, sub in [
        ("A_procedural", A, None),
        ("B_procedural_gaze", A + Bg, None),
        ("C_full", A + Bg + W, None),
        ("gaze_only", Bg, None),
        ("workload_only", W, None),
    ]:
        if not have_gaze and label in ("B_procedural_gaze", "gaze_only"):
            continue
        r = run_group(fm, cols, label + " [all events]", sub)
        if r:
            rows.append(r)

    if have_gaze and common is not None and common.sum() >= 60:
        for label, cols in [("A_procedural", A), ("B_procedural_gaze", A + Bg),
                            ("C_full", A + Bg + W), ("gaze_only", Bg)]:
            r = run_group(fm, cols, label + " [gaze-usable subset]", common)
            if r:
                rows.append(r)
    return pd.DataFrame(rows)


def window_sweep(fm: pd.DataFrame, groups: dict) -> pd.DataFrame:
    A = groups["A_procedural"]
    rows = []
    for w in PRE_ONSET_WINDOWS_S:
        cols = [c for c in fm.columns if c.startswith(f"g_w{int(w)}_")]
        if not cols:
            continue
        mask = gaze_usable_mask(fm, w)
        if mask.sum() < 60:
            continue
        base = run_group(fm, A, f"A only (w={int(w)}s subset)", mask)
        both = run_group(fm, A + cols, f"A + gaze w={int(w)}s", mask)
        if base and both:
            both["delta_mae_vs_A"] = both["pooled_mae"] - base["pooled_mae"]
            both["delta_r2_vs_A"] = both["pooled_r2"] - base["pooled_r2"]
            rows += [base, both]
    return pd.DataFrame(rows)


def shap_and_permutation(fm: pd.DataFrame, cols: list[str]) -> None:
    import shap

    cols = [c for c in cols if c in fm.columns]
    X = fm[cols].apply(pd.to_numeric, errors="coerce")
    y = np.log1p(fm[TARGET].to_numpy(float))

    # out-of-fold SHAP: each event explained by the model that did not see it
    shap_all = np.zeros((len(fm), len(cols)))
    perm_rows = []
    for pid, tr, te in loso_splits(fm):
        m = clone(make_models()[PRIMARY])
        m.fit(X.iloc[tr], y[tr])
        expl = shap.TreeExplainer(m)
        shap_all[te] = expl.shap_values(X.iloc[te])
        if len(te) >= 20:
            pi = permutation_importance(m, X.iloc[te], y[te], n_repeats=10,
                                        random_state=RANDOM_STATE, n_jobs=1)
            for c, mu, sd in zip(cols, pi.importances_mean, pi.importances_std):
                perm_rows.append(dict(fold=pid, feature=c, importance=mu, sd=sd))

    mean_abs = pd.DataFrame({"feature": cols,
                             "mean_abs_shap": np.abs(shap_all).mean(axis=0)}
                            ).sort_values("mean_abs_shap", ascending=False)
    mean_abs.to_csv(SHAP_DIR / "shap_mean_abs.csv", index=False)

    perm = (pd.DataFrame(perm_rows).groupby("feature")
            .importance.agg(["mean", "std", "count"]).reset_index()
            .sort_values("mean", ascending=False))
    perm.to_csv(TABLES / "permutation_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(shap_all, X, feature_names=cols, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(SHAP_DIR / "shap_summary.png", dpi=150); plt.close()

    plt.figure()
    shap.summary_plot(shap_all, X, feature_names=cols, plot_type="bar",
                      show=False, max_display=20)
    plt.tight_layout(); plt.savefig(SHAP_DIR / "shap_bar.png", dpi=150); plt.close()

    for feat in mean_abs.feature.head(3):
        plt.figure()
        shap.dependence_plot(cols.index(feat), shap_all, X, feature_names=cols,
                             show=False)
        plt.tight_layout()
        plt.savefig(SHAP_DIR / f"shap_dependence_{feat}.png", dpi=150)
        plt.close()

    print("\n=== top 15 features by mean |SHAP| (out-of-fold) ===")
    print(mean_abs.head(15).round(4).to_string(index=False))
    print("\n=== top 10 by permutation importance (cross-check) ===")
    print(perm.head(10).round(4).to_string(index=False))


def main() -> None:
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    groups = json.loads((FEATURES / "feature_groups.json").read_text())

    ab = ablation(fm, groups)
    ab.to_csv(TABLES / "ablation.csv", index=False)
    print("=== ablation (XGBoost, LOSO-CV) ===")
    print(ab[["group", "n_events", "n_features", "pooled_mae", "pooled_rmse",
              "pooled_r2", "pooled_spearman", "mae_mean", "mae_sd"]]
          .round(3).to_string(index=False))

    ws = window_sweep(fm, groups)
    if len(ws):
        ws.to_csv(TABLES / "ablation_windows.csv", index=False)
        print("\n=== pre-onset gaze window sweep ===")
        print(ws[["group", "n_events", "pooled_mae", "pooled_r2",
                  "pooled_spearman"]].round(3).to_string(index=False))

    full = [c for c in groups["C_full"] if c in fm.columns]
    shap_and_permutation(fm, full)
    print(f"\nwrote {TABLES/'ablation.csv'} and {SHAP_DIR}")


if __name__ == "__main__":
    main()
