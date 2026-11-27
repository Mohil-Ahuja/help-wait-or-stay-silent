"""Improving the escalation forecast - the bottleneck in the whole pipeline.

The current forecast reaches AUPRC 0.279 against a 12.6% base rate (2.2x chance,
AUROC 0.70). That is enough to rank errors but too blunt for the policy to use
urgency: scaling the deferral tolerance by predicted urgency changed nothing
(32 vs 33 escalations deferred), because the model cannot separate urgent from
non-urgent sharply enough.

So this script asks whether better pre-onset features help. The hypothesis comes
from the data itself: wrong-tool and wrong-part errors escalate most (26% and
24%), and those are errors about WHICH OBJECT is in the worker's hands. The
current feature set never looks at the object - it counts actions and steps but
not what is being held. We add:

  * what is in each hand at onset (tool vs part, and which tool)
  * whether a tool was picked up recently, and how long ago
  * how many distinct tools have been handled in this trial so far
  * the verb of the action in progress (align, tighten, insert, ...)
  * recent activity: actions in the last 5 / 15 / 30 seconds
  * whether the two hands are doing different things

Everything is computed strictly before the onset frame. Evaluated exactly as
before - leave one participant out, AUPRC against base rate - so the comparison
with the existing model is like for like.

Outputs
    data/features/feature_matrix_v2.csv
    results/tables/forecast_v2.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES, TABLES, RANDOM_STATE

TOOLS = {"phillips_screwdriver", "torx_screwdriver", "flat_head_screwdriver",
         "combination_wrench", "tool"}
WINDOWS = (5.0, 15.0, 30.0)


def object_features(events: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """What the hands are holding and doing just before each error begins."""
    rows = []
    seg_by_ex = dict(tuple(segments.groupby("execution_id")))
    for _, ev in events.iterrows():
        seg = seg_by_ex.get(ev.execution_id)
        eid = f"{ev.execution_id}#{int(ev.event_index_in_trial)}"
        if seg is None:
            rows.append({"event_id": eid})
            continue
        onset_f, onset_t = ev.onset_frame, ev.onset_s
        before = seg[(seg.start_frame < onset_f) & (~seg.is_null)]
        spanning = seg[(~seg.is_null) & (seg.start_frame <= onset_f) &
                       (seg.end_frame >= onset_f)]

        r = {"event_id": eid}
        # --- what is in hand right now
        held = set(spanning.noun.dropna())
        r["o_holding_tool"] = int(bool(held & TOOLS))
        r["o_holding_part"] = int(bool(held - TOOLS))
        r["o_n_objects_in_hand"] = len(held)
        verbs = list(spanning.verb.dropna())
        r["o_verb_is_fastening"] = int(any(v in {"tighten", "loosen", "thread",
                                                 "hand_tighten", "hand_loosen"}
                                           for v in verbs))
        r["o_verb_is_placing"] = int(any(v in {"place", "insert", "mount", "seat",
                                               "align"} for v in verbs))
        r["o_verb_is_transport"] = int(any(v in {"pick_up", "store", "transfer"}
                                           for v in verbs))
        # --- both hands busy on different things?
        r["o_hands_busy"] = int(spanning.entity.nunique())
        r["o_hands_differ"] = int(spanning.action_name.nunique() > 1)

        # --- tool history in this trial so far
        tool_rows = before[before.noun.isin(TOOLS)]
        r["o_tools_handled_so_far"] = int(tool_rows.noun.nunique())
        r["o_tool_events_so_far"] = int(len(tool_rows))
        if len(tool_rows):
            last = tool_rows.sort_values("end_frame").iloc[-1]
            r["o_time_since_tool_event"] = float(onset_t - last.end_s)
            r["o_last_tool_was_pickup"] = int(last.verb == "pick_up")
        else:
            r["o_time_since_tool_event"] = float(onset_t)
            r["o_last_tool_was_pickup"] = 0

        # --- recent tempo
        for w in WINDOWS:
            recent = before[before.end_s >= onset_t - w]
            r[f"o_actions_last_{int(w)}s"] = int(len(recent))
            r[f"o_distinct_actions_last_{int(w)}s"] = int(recent.action_name.nunique())
        # --- how repetitive has the recent work been?
        rec = before[before.end_s >= onset_t - 30.0]
        r["o_repeat_ratio_30s"] = float(
            1 - rec.action_name.nunique() / len(rec)) if len(rec) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def loso_eval(df: pd.DataFrame, cols: list[str], y: np.ndarray, est, name: str) -> dict:
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    oof = np.full(len(df), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, df.participant_id):
        if len(np.unique(y[tr])) < 2:
            continue
        m = clone(est)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    ok = np.isfinite(oof)
    base = y[ok].mean()
    ap = average_precision_score(y[ok], oof[ok])
    return dict(model=name, n_features=len(cols), n=int(ok.sum()), base_rate=base,
                auprc=ap, lift=ap / base, auroc=roc_auc_score(y[ok], oof[ok]))


def main() -> None:
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    labels = pd.read_csv(PROCESSED / "struggle_labels.csv")
    events = pd.read_csv(PROCESSED / "anomaly_events.csv")
    segments = pd.read_csv(PROCESSED / "segments.csv")
    groups = json.loads((FEATURES / "feature_groups.json").read_text())

    print("building object-level pre-onset features ...")
    obj = object_features(events, segments)
    df = (fm.merge(labels[["event_id", "label_A_escalated"]], on="event_id")
            .merge(obj, on="event_id", how="left"))
    df.to_csv(FEATURES / "feature_matrix_v2.csv", index=False)

    y = df.label_A_escalated.to_numpy(int)
    base_cols = [c for c in groups["A_procedural"] if c in df.columns]
    new_cols = [c for c in df.columns if c.startswith("o_")]
    print(f"episodes {len(df)} | escalations {y.sum()} ({y.mean():.1%})")
    print(f"existing features {len(base_cols)} | new object features {len(new_cols)}\n")

    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE,
                        n_jobs=-1, tree_method="hist", eval_metric="logloss")
    logit = Pipeline([("i", SimpleImputer(strategy="median")),
                      ("s", StandardScaler()),
                      ("m", LogisticRegression(max_iter=2000, class_weight="balanced",
                                               random_state=RANDOM_STATE))])

    res = []
    for est, tag in ((xgb, "xgboost"), (logit, "logistic")):
        res.append(loso_eval(df, base_cols, y, est, f"{tag}: existing features"))
        res.append(loso_eval(df, new_cols, y, est, f"{tag}: object features only"))
        res.append(loso_eval(df, base_cols + new_cols, y, est, f"{tag}: both"))
    out = pd.DataFrame(res).sort_values("auprc", ascending=False)
    out.to_csv(TABLES / "forecast_v2.csv", index=False)
    print("=== leave-one-participant-out, escalation forecast ===")
    print(out[["model", "n_features", "base_rate", "auprc", "lift", "auroc"]]
          .round(3).to_string(index=False))

    best = out.iloc[0]
    prev = out[out.model.str.contains("existing")].auprc.max()
    print(f"\nbest now: {best.model} — AUPRC {best.auprc:.3f} (lift {best.lift:.2f})")
    print(f"best with existing features only: AUPRC {prev:.3f}")
    delta = best.auprc - prev
    verdict = ("the object features help" if delta > 0.02 else
               "no meaningful gain — the ceiling is not the feature set")
    print(f"difference {delta:+.3f} : {verdict}")


if __name__ == "__main__":
    main()
