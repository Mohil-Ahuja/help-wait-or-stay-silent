"""Phase 7.1 - assemble every results table into report/RESULTS.md.

Reads only what the pipeline actually produced, so the results section can never
drift from the numbers on disk. Missing tables are reported as missing rather
than skipped silently. Prose interpretation lives in report/REPORT.md; this file
is the evidence it cites.

    python src/make_report.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import (ROOT, TABLES, FIGURES, SHAP_DIR, PROCESSED, FEATURES,
                    SYSTEM_SKILL_DEFAULT, PRIMARY_WINDOW_S, MIN_GAZE_COVERAGE)

REPORT = ROOT / "report"
OUT = REPORT / "RESULTS.md"


def md_table(df: pd.DataFrame, cols: list[str] | None = None, nd: int = 3) -> str:
    if cols:
        cols = [c for c in cols if c in df.columns]
        df = df[cols]
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(nd)
    return df.to_markdown(index=False)


def section(title: str, path: Path, render, note: str = "") -> str:
    out = [f"\n## {title}\n"]
    if note:
        out.append(note + "\n")
    if not path.is_file():
        out.append(f"*Not generated — `{path.relative_to(ROOT)}` is missing. "
                   f"Run the corresponding pipeline stage.*\n")
        return "\n".join(out)
    out.append(render(pd.read_csv(path)))
    out.append(f"\n<sub>source: `{path.relative_to(ROOT)}`</sub>\n")
    return "\n".join(out)


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    parts = [
        "# Results\n",
        f"*Generated {date.today().isoformat()} by `src/make_report.py` from the "
        f"tables in `results/`. Do not edit by hand — re-run the script.*\n",
    ]

    # ------------------------------------------------------------- corpus
    ev_path = PROCESSED / "anomaly_events.csv"
    if ev_path.is_file():
        e = pd.read_csv(ev_path)
        d = e.recovery_duration
        parts.append("\n## 1. Corpus and target\n")
        parts.append(
            f"- **{len(e)} anomaly episodes** over {e.execution_id.nunique()} of "
            f"112 executions, {e.participant_id.nunique()} participants.\n"
            f"- LOSO fold sizes span "
            f"{e.participant_id.value_counts().min()}–"
            f"{e.participant_id.value_counts().max()} events.\n"
            f"- An annotated `recovery` run is present for "
            f"{e.has_annotated_recovery.sum()} episodes "
            f"({e.has_annotated_recovery.mean():.1%}); for the rest the burden "
            f"interval is the anomaly interval itself, so the target is best read "
            f"as *time from onset to the end of annotated abnormality*.\n"
            f"- `recovery_duration`: mean {d.mean():.2f}s, median {d.median():.2f}s, "
            f"sd {d.std():.2f}s, max {d.max():.2f}s — strongly right-skewed, so "
            f"models are fitted on `log1p(y)` and reported in seconds.\n"
            f"- Tertile cut-points (Low/Medium/High): "
            f"{d.quantile(1/3):.2f}s and {d.quantile(2/3):.2f}s.\n")

    # -------------------------------------------------------- gaze coverage
    al = PROCESSED / "et_alignment.csv"
    fm_path = FEATURES / "feature_matrix.csv"
    if al.is_file():
        a = pd.read_csv(al)
        parts.append("\n## 2. Eye-tracking alignment\n")
        parts.append(
            f"The gaze-to-video mapping is undocumented in IMPACT v1.1 and was "
            f"reconstructed by cross-correlating ego-video optical flow against the "
            f"glasses gyroscope (`docs/EYE_TRACKING_ALIGNMENT.md`).\n\n"
            f"- Aligned **{len(a)}/112** trials; median peak correlation "
            f"**{a['corr'].median():.3f}**, {(a['corr'] >= 0.5).sum()} at r >= 0.5.\n"
            f"- Per-trial offsets range {a.offset_s.min():+.1f}s to "
            f"{a.offset_s.max():+.1f}s — no single global rule fits.\n"
            f"- Median gaze coverage of a trial: **{a.coverage.median():.1%}**.\n")
        if fm_path.is_file():
            fm = pd.read_csv(fm_path)
            col = f"g_w{int(PRIMARY_WINDOW_S)}_coverage"
            if col in fm.columns:
                u = (fm[col].fillna(0) >= MIN_GAZE_COVERAGE).sum()
                parts.append(
                    f"- Events with a usable {int(PRIMARY_WINDOW_S)}s pre-onset "
                    f"window: **{u}/{len(fm)}** ({u/len(fm):.1%}). The ablation "
                    f"therefore reports each feature group twice: on all events, "
                    f"and on the gaze-usable subset, so A/B/C are compared on "
                    f"identical rows.\n")

    # ------------------------------------------------------------- models
    parts.append(section(
        "3. Model comparison (LOSO-CV, target in seconds)",
        TABLES / "model_comparison.csv",
        lambda df: md_table(df, ["model", "mae_mean", "mae_sd", "rmse_mean",
                                 "r2_mean", "spearman_mean", "pooled_mae",
                                 "pooled_rmse", "pooled_r2", "pooled_spearman"]),
        "`*_mean ± *_sd` are across the 13 leave-one-subject-out folds; `pooled_*` "
        "are computed once over all out-of-fold predictions. Fold sizes differ by "
        "two orders of magnitude, so the pooled columns are the headline numbers "
        "and per-fold R² is unstable by construction."))

    parts.append(section(
        "3b. Per-fold MAE (seconds)", TABLES / "model_folds.csv",
        lambda df: md_table(
            df.pivot(index="fold", columns="model", values="mae")
              .join(df.groupby("fold").n.first().rename("n_events"))
              .reset_index(), nd=2)))

    # ------------------------------------------------------------ ablation
    parts.append(section(
        "4. Feature-group ablation (XGBoost)", TABLES / "ablation.csv",
        lambda df: md_table(df, ["group", "n_events", "n_features", "pooled_mae",
                                 "pooled_rmse", "pooled_r2", "pooled_spearman",
                                 "mae_mean", "mae_sd"]),
        "H1 asks whether A beats the naive baselines, H2 whether gaze adds to A, "
        "H3 whether prior workload adds to B. Compare rows **within** a bracket "
        "(`[all events]` vs `[gaze-usable subset]`), never across."))

    parts.append(section(
        "4b. Pre-onset gaze window sweep", TABLES / "ablation_windows.csv",
        lambda df: md_table(df, ["group", "n_events", "pooled_mae", "pooled_r2",
                                 "pooled_spearman", "delta_mae_vs_A",
                                 "delta_r2_vs_A"])))

    # ---------------------------------------------------------- importance
    parts.append(section(
        "5. Feature importance — mean |SHAP|, out-of-fold",
        SHAP_DIR / "shap_mean_abs.csv",
        lambda df: md_table(df.head(20), nd=4),
        "Each event is explained by the fold model that did not see its "
        "participant. Plots: `results/shap/shap_summary.png`, `shap_bar.png`, "
        "`shap_dependence_*.png`."))

    parts.append(section(
        "5b. Permutation importance (cross-check)",
        TABLES / "permutation_importance.csv",
        lambda df: md_table(df.head(12), nd=4)))

    # ------------------------------------------------------ error analysis
    parts.append(section(
        "6. Error analysis", TABLES / "error_analysis_by_type.csv",
        lambda df: md_table(df.head(16), nd=3),
        "`bias` is mean(predicted − true): a negative bias means the model "
        "under-predicts burden for that stratum."))

    parts.append(section(
        "6b. Worst-predicted events",
        TABLES / "error_analysis_worst_events.csv",
        lambda df: md_table(df.head(10), nd=2)))

    # ------------------------------------------------------- calibration
    parts.append(section(
        "7. Burden classification and calibration",
        TABLES / "calibration_metrics.csv",
        lambda df: md_table(df, ["method", "n", "balanced_accuracy", "auroc_ovr",
                                 "auprc_macro", "ece_macro", "brier_macro"], nd=4),
        "Low/Medium/High tertiles are cut on the **training** fold each time. "
        "Chance balanced accuracy is 0.333. Curves: "
        "`results/figures/calibration_curve.png`."))

    # ------------------------------------------------------------- policy
    dec_path = TABLES / "policy_decisions.csv"
    if dec_path.is_file():
        dec = pd.read_csv(dec_path)
        parts.append(f"\n## 8. Policy simulation on IMPACT (s_r = "
                     f"{SYSTEM_SKILL_DEFAULT})\n")
        parts.append(md_table(pd.read_csv(TABLES / "policy_simulation.csv")
                              .groupby("policy")
                              .agg(n=("n", "sum"),
                                   intervention_rate=("intervention_rate", "mean"),
                                   guidance_rate=("guidance_rate", "mean"),
                                   unnecessary_avoided=("unnecessary_avoided", "sum"),
                                   missed_high=("missed_high", "sum"),
                                   correct_escalation=("correct_escalation", "sum"),
                                   false_alarm_on_low=("false_alarm_on_low", "sum"),
                                   weighted_cost=("weighted_cost", "mean"))
                              .reset_index()))
        ct = pd.crosstab(dec.true_class.map({0: "Low", 1: "Medium", 2: "High"}),
                         dec.action, normalize="index").round(3)
        parts.append("\n**Adaptive action mix by true burden class**\n")
        parts.append(ct.reindex(["Low", "Medium", "High"]).to_markdown())
        held = dec[(dec.U >= 0.66) & (dec.action == "silent")]
        esc = dec[(dec.U >= 0.66) & (dec.action == "guidance")]
        if len(held) and len(esc):
            parts.append(
                f"\n**The framework case.** Of {(dec.U >= 0.66).sum()} high-utility "
                f"events, **{len(held)}** were held back. They differ from the "
                f"{len(esc)} escalated ones almost entirely in worker skill "
                f"(mean s_h {held.s_h.mean():.3f} vs {esc.s_h.mean():.3f}), not in "
                f"interruption cost (mean C {held.C.mean():.3f} vs "
                f"{esc.C.mean():.3f}) — the policy holds back on *skilled* workers "
                f"facing a predicted-hard recovery, which is exactly the behaviour "
                f"the s_h term is there to produce.\n")
        parts.append(f"\n<sub>source: `{dec_path.relative_to(ROOT)}`, "
                     f"`results/tables/policy_simulation.csv`</sub>\n")

    parts.append(section(
        "8b. Policy sensitivity", TABLES / "policy_sensitivity.csv",
        lambda df: md_table(df, ["sweep", "setting", "intervention_rate",
                                 "missed_high_rate", "correct_escalation_rate",
                                 "false_alarm_rate", "weighted_cost"]),
        "Cost-weight and system-skill sweeps. Figure: "
        "`results/figures/policy_sensitivity.png`."))

    # -------------------------------------------------------- human study
    parts.append("\n## 9. Human study\n")
    resp = ROOT / "data" / "human_study" / "responses.csv"
    if resp.is_file():
        parts.append(section("9a. Descriptives", TABLES / "study_descriptives.csv",
                             lambda df: md_table(df)))
        parts.append(section("9b. Omnibus", TABLES / "study_omnibus.csv",
                             lambda df: md_table(df, nd=4)))
        parts.append(section("9c. Post-hoc", TABLES / "study_posthoc.csv",
                             lambda df: md_table(df, nd=4)))
        parts.append(section("9d. Preference", TABLES / "study_preferences.csv",
                             lambda df: md_table(df)))
    else:
        parts.append(
            "**Not yet run.** The instrument (`prototype/study.html`) and the "
            "analysis (`src/09_evaluation.py`) are built and the analysis has been "
            "validated end-to-end on synthetic responses, but no participants have "
            "been collected. See `docs/STUDY_PROTOCOL.md` for the pre-specified "
            "design and analysis plan.\n\n"
            "Once `data/human_study/responses.csv` exists, run "
            "`python src/09_evaluation.py` and re-run this script.\n")

    # ------------------------------------------------------------ figures
    figs = sorted(FIGURES.glob("*.png")) + sorted(SHAP_DIR.glob("*.png"))
    if figs:
        parts.append("\n## 10. Figure index\n")
        for f in figs:
            parts.append(f"- `{f.relative_to(ROOT)}`")
        parts.append("")

    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
