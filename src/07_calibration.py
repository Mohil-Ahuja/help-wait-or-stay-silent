"""Phase 4.1 - turn the burden forecast into a calibrated, thresholdable score.

Two products, both from out-of-fold predictions only:

1. A Low / Medium / High burden classifier. Tertile cut-points are taken from the
   *training* fold each time, never from the pooled data, so the held-out
   participant never influences its own bins. Probabilities come from a
   multinomial logistic head fitted on the training fold and calibrated with
   `CalibratedClassifierCV` (isotonic and sigmoid are both reported). We report
   the calibration curve, Expected Calibration Error and Brier score.

2. A continuous risk score in [0, 1] for the policy layer: the percentile rank of
   the predicted duration within the training fold's predicted distribution. Rank
   normalisation is monotone, so it preserves the model's ordering (the property
   the policy actually needs) while giving the threshold T a stable scale.

Outputs
    results/tables/calibration_metrics.csv
    results/figures/calibration_curve.png, burden_score_distribution.png
    data/processed/burden_scores.csv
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, roc_auc_score,
                             average_precision_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import (FEATURES, PROCESSED, TABLES, FIGURES, TARGET,
                    RANDOM_STATE, BURDEN_BINS)
from modeling import make_models, loso_splits

CLASSES = ["Low", "Medium", "High"]
N_CAL_BINS = 8


def expected_calibration_error(y_true_bin: np.ndarray, p: np.ndarray,
                               n_bins: int = N_CAL_BINS) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(y_true_bin[m].mean() - p[m].mean())
    return float(ece)


def main() -> None:
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    groups = json.loads((FEATURES / "feature_groups.json").read_text())
    feats = [c for c in groups["C_full"] if c in fm.columns]
    X = fm[feats].apply(pd.to_numeric, errors="coerce")
    y = fm[TARGET].to_numpy(float)

    reg = make_models()["xgboost"]
    clf_base = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        # sklearn >= 1.7 fits multinomial by default for multiclass targets
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])

    rows = []
    for pid, tr, te in loso_splits(fm):
        # tertile cut-points from the TRAINING fold only
        q1, q2 = np.quantile(y[tr], [1 / 3, 2 / 3])
        ytr_cls = np.digitize(y[tr], [q1, q2])
        yte_cls = np.digitize(y[te], [q1, q2])

        r = clone(reg)
        r.fit(X.iloc[tr], np.log1p(y[tr]))
        pred_tr = np.expm1(r.predict(X.iloc[tr]))
        pred_te = np.clip(np.expm1(r.predict(X.iloc[te])), 0, None)

        # risk score = percentile rank within the training fold's predictions
        risk = np.searchsorted(np.sort(pred_tr), pred_te, side="right") / len(pred_tr)

        probs = {}
        if len(np.unique(ytr_cls)) == BURDEN_BINS:
            for method in ("isotonic", "sigmoid"):
                try:
                    cal = CalibratedClassifierCV(clone(clf_base), method=method, cv=3)
                    cal.fit(X.iloc[tr], ytr_cls)
                    probs[method] = cal.predict_proba(X.iloc[te])
                except Exception:                       # noqa: BLE001
                    pass
            c = clone(clf_base)
            c.fit(X.iloc[tr], ytr_cls)
            probs["uncalibrated"] = c.predict_proba(X.iloc[te])

        for i, ev_i in enumerate(te):
            row = dict(event_id=fm.event_id.iloc[ev_i], fold=pid,
                       participant_id=fm.participant_id.iloc[ev_i],
                       y_true=float(y[ev_i]), y_pred=float(pred_te[i]),
                       burden_score=float(risk[i]),
                       true_class=int(yte_cls[i]),
                       cut_low=float(q1), cut_high=float(q2))
            for method, P in probs.items():
                for k in range(P.shape[1]):
                    row[f"p_{method}_{CLASSES[k]}"] = float(P[i, k])
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "burden_scores.csv", index=False)

    # ------------------------------------------------------------- metrics
    metrics = []
    for method in ("uncalibrated", "isotonic", "sigmoid"):
        cols = [f"p_{method}_{c}" for c in CLASSES]
        if not all(c in out.columns for c in cols):
            continue
        sub = out.dropna(subset=cols)
        if sub.empty:
            continue
        P = sub[cols].to_numpy()
        P = P / P.sum(axis=1, keepdims=True)
        yt = sub.true_class.to_numpy()
        yhat = P.argmax(axis=1)
        rec = dict(method=method, n=len(sub),
                   balanced_accuracy=balanced_accuracy_score(yt, yhat))
        try:
            rec["auroc_ovr"] = roc_auc_score(yt, P, multi_class="ovr",
                                             average="macro")
        except ValueError:
            rec["auroc_ovr"] = np.nan
        eces, briers, auprcs = [], [], []
        for k, name in enumerate(CLASSES):
            bin_true = (yt == k).astype(int)
            eces.append(expected_calibration_error(bin_true, P[:, k]))
            briers.append(brier_score_loss(bin_true, P[:, k]))
            auprcs.append(average_precision_score(bin_true, P[:, k]))
            rec[f"ece_{name}"] = eces[-1]
            rec[f"brier_{name}"] = briers[-1]
            rec[f"auprc_{name}"] = auprcs[-1]
        rec["ece_macro"] = float(np.mean(eces))
        rec["brier_macro"] = float(np.mean(briers))
        rec["auprc_macro"] = float(np.mean(auprcs))
        metrics.append(rec)

    md = pd.DataFrame(metrics)
    md.to_csv(TABLES / "calibration_metrics.csv", index=False)
    print("=== burden classification + calibration (LOSO out-of-fold) ===")
    if len(md):
        print(md[["method", "n", "balanced_accuracy", "auroc_ovr", "auprc_macro",
                  "ece_macro", "brier_macro"]].round(4).to_string(index=False))
        best = md.sort_values("ece_macro").iloc[0].method
        cols = [f"p_{best}_{c}" for c in CLASSES]
        P = out[cols].to_numpy()
        print(f"\nconfusion matrix ({best}, rows=true, cols=pred, "
              f"{'/'.join(CLASSES)}):")
        print(confusion_matrix(out.true_class, P.argmax(axis=1)))

        # ------------------------------------------------------ figures
        fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for k, name in enumerate(CLASSES):
            for method in ("uncalibrated", "isotonic", "sigmoid"):
                c = f"p_{method}_{name}"
                if c not in out.columns:
                    continue
                p = out[c].to_numpy()
                t = (out.true_class == k).astype(int).to_numpy()
                edges = np.linspace(0, 1, N_CAL_BINS + 1)
                xs, ys = [], []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = (p > lo) & (p <= hi)
                    if m.sum() >= 10:
                        xs.append(p[m].mean()); ys.append(t[m].mean())
                ax[k].plot(xs, ys, "o-", label=method)
            ax[k].plot([0, 1], [0, 1], "k--", lw=1)
            ax[k].set_title(f"{name} burden"); ax[k].set_xlabel("predicted prob.")
        ax[0].set_ylabel("observed frequency"); ax[0].legend(fontsize=8)
        fig.suptitle("Calibration curves, leave-one-subject-out")
        fig.tight_layout(); fig.savefig(FIGURES / "calibration_curve.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(out.burden_score, bins=25, color="#4C72B0")
    ax[0].set_xlabel("burden score U (train-fold percentile rank)")
    ax[0].set_ylabel("events")
    for k, name in enumerate(CLASSES):
        ax[1].scatter(out[out.true_class == k].burden_score,
                      out[out.true_class == k].y_true, s=8, alpha=0.5, label=name)
    ax[1].set_yscale("log"); ax[1].set_xlabel("burden score U")
    ax[1].set_ylabel("true recovery duration (s)"); ax[1].legend(title="true class")
    fig.tight_layout(); fig.savefig(FIGURES / "burden_score_distribution.png", dpi=150)
    plt.close(fig)

    print(f"\nburden score U: mean {out.burden_score.mean():.3f} "
          f"sd {out.burden_score.std():.3f}")
    print(f"Spearman(U, true duration) = "
          f"{out.burden_score.corr(out.y_true, method='spearman'):.3f}")
    print(f"\nwrote {PROCESSED/'burden_scores.csv'} and "
          f"{TABLES/'calibration_metrics.csv'}")


if __name__ == "__main__":
    main()
