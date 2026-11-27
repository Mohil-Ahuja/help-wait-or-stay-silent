# Results

*Generated 2026-09-02 by `src/make_report.py` from the tables in `results/`. Do not edit by hand — re-run the script.*


## 1. Corpus and target

- **933 anomaly episodes** over 95 of 112 executions, 13 participants.
- LOSO fold sizes span 4–226 events.
- An annotated `recovery` run is present for 100 episodes (10.7%); for the rest the burden interval is the anomaly interval itself, so the target is best read as *time from onset to the end of annotated abnormality*.
- `recovery_duration`: mean 5.47s, median 2.61s, sd 10.08s, max 194.93s — strongly right-skewed, so models are fitted on `log1p(y)` and reported in seconds.
- Tertile cut-points (Low/Medium/High): 1.44s and 4.29s.


## 2. Eye-tracking alignment

The gaze-to-video mapping is undocumented in IMPACT v1.1 and was reconstructed by cross-correlating ego-video optical flow against the glasses gyroscope (`docs/EYE_TRACKING_ALIGNMENT.md`).

- Aligned **112/112** trials; median peak correlation **0.775**, 108 at r >= 0.5.
- Per-trial offsets range -0.7s to +55.8s — no single global rule fits.
- Median gaze coverage of a trial: **87.6%**.

- Events with a usable 10s pre-onset window: **728/933** (78.0%). The ablation therefore reports each feature group twice: on all events, and on the gaze-usable subset, so A/B/C are compared on identical rows.


## 3. Model comparison (LOSO-CV, target in seconds)

`*_mean ± *_sd` are across the 13 leave-one-subject-out folds; `pooled_*` are computed once over all out-of-fold predictions. Fold sizes differ by two orders of magnitude, so the pooled columns are the headline numbers and per-fold R² is unstable by construction.

| model              |   mae_mean |   mae_sd |   rmse_mean |   r2_mean |   spearman_mean |   pooled_mae |   pooled_rmse |   pooled_r2 |   pooled_spearman |
|:-------------------|-----------:|---------:|------------:|----------:|----------------:|-------------:|--------------:|------------:|------------------:|
| random_forest      |      3.518 |    1.761 |       6.987 |    -0.691 |           0.376 |        4.037 |         9.889 |       0.037 |             0.383 |
| xgboost            |      3.61  |    1.691 |       7.066 |    -0.951 |           0.303 |        4.137 |         9.742 |       0.065 |             0.345 |
| global_median      |      3.762 |    1.603 |       7.473 |    -0.375 |         nan     |        4.211 |        10.495 |      -0.085 |            -0.161 |
| anomaly_type_mean  |      3.82  |    1.551 |       7.208 |    -0.779 |           0.366 |        4.228 |        10.166 |      -0.018 |             0.237 |
| ridge              |      3.624 |    1.829 |       6.963 |    -0.248 |           0.397 |        4.316 |         9.693 |       0.074 |             0.382 |
| global_mean        |      4.81  |    1.051 |       7.625 |    -2.969 |         nan     |        4.971 |        10.106 |      -0.006 |            -0.163 |
| prior_history_mean |      4.902 |    2.34  |       7.681 |    -0.911 |          -0.183 |        5.443 |        10.386 |      -0.063 |             0.113 |

<sub>source: `results\tables\model_comparison.csv`</sub>


## 3b. Per-fold MAE (seconds)

| fold     |   anomaly_type_mean |   global_mean |   global_median |   prior_history_mean |   random_forest |   ridge |   xgboost |   n_events |
|:---------|--------------------:|--------------:|----------------:|---------------------:|----------------:|--------:|----------:|-----------:|
| AL07EJ17 |                4.8  |          5.53 |            4.15 |                 4.51 |            4.52 |    4.24 |      4.31 |         14 |
| ER07AD15 |                1.63 |          3.66 |            2.23 |                 3.77 |            0.32 |    0.95 |      0.74 |          4 |
| ER10WE06 |                4.33 |          4.89 |            4.44 |                 6.23 |            4.22 |    4.41 |      4.35 |         49 |
| KE03ER16 |                2.29 |          4.22 |            1.39 |                 1.36 |            2.07 |    1.36 |      2.29 |          6 |
| KI03AR28 |                2.32 |          4.06 |            2.26 |                 2.75 |            1.99 |    1.74 |      2.23 |         61 |
| KI05KO01 |                5.14 |          5.63 |            5.07 |                 7.22 |            4.8  |    4.86 |      4.89 |         37 |
| KJ03JM25 |                3.3  |          4.37 |            3.53 |                 4.17 |            3.13 |    3.21 |      3.18 |         48 |
| LE06AS03 |                4.86 |          5.26 |            5    |                 6.58 |            4.73 |    5.11 |      5.06 |        226 |
| LE07UF17 |                7.04 |          7.31 |            7.34 |                10.39 |            7.02 |    6.88 |      7.03 |         66 |
| MA07LF04 |                5.24 |          5.71 |            4.92 |                 5.8  |            5.16 |    6.13 |      5.15 |        158 |
| NA07GE21 |                3.32 |          4.3  |            3.08 |                 4.44 |            2.95 |    2.97 |      2.81 |         93 |
| SS07EL13 |                2.56 |          3.66 |            2.59 |                 3.06 |            2.38 |    2.52 |      2.41 |        106 |
| TO08CO25 |                2.83 |          3.93 |            2.92 |                 3.45 |            2.43 |    2.73 |      2.47 |         65 |

<sub>source: `results\tables\model_folds.csv`</sub>


## 4. Feature-group ablation (XGBoost)

H1 asks whether A beats the naive baselines, H2 whether gaze adds to A, H3 whether prior workload adds to B. Compare rows **within** a bracket (`[all events]` vs `[gaze-usable subset]`), never across.

| group                                  |   n_events |   n_features |   pooled_mae |   pooled_rmse |   pooled_r2 |   pooled_spearman |   mae_mean |   mae_sd |
|:---------------------------------------|-----------:|-------------:|-------------:|--------------:|------------:|------------------:|-----------:|---------:|
| A_procedural [all events]              |        933 |           29 |        4.122 |         9.789 |       0.056 |             0.367 |      3.488 |    1.857 |
| B_procedural_gaze [all events]         |        933 |           49 |        4.071 |         9.586 |       0.095 |             0.364 |      3.547 |    1.747 |
| C_full [all events]                    |        933 |           57 |        4.137 |         9.742 |       0.065 |             0.345 |      3.61  |    1.691 |
| gaze_only [all events]                 |        933 |           20 |        4.336 |        10.218 |      -0.028 |             0.078 |      3.991 |    1.516 |
| workload_only [all events]             |        933 |            8 |        4.276 |        10.298 |      -0.045 |             0.077 |      3.759 |    1.654 |
| A_procedural [gaze-usable subset]      |        728 |           29 |        3.601 |         7.363 |      -0.028 |             0.353 |      3.381 |    1.785 |
| B_procedural_gaze [gaze-usable subset] |        728 |           49 |        3.56  |         7.315 |      -0.014 |             0.349 |      3.425 |    1.658 |
| C_full [gaze-usable subset]            |        728 |           57 |        3.69  |         7.362 |      -0.028 |             0.33  |      3.473 |    1.652 |
| gaze_only [gaze-usable subset]         |        728 |           20 |        3.817 |         7.573 |      -0.087 |            -0.024 |      3.875 |    1.471 |

<sub>source: `results\tables\ablation.csv`</sub>


## 4b. Pre-onset gaze window sweep

| group                 |   n_events |   pooled_mae |   pooled_r2 |   pooled_spearman |   delta_mae_vs_A |   delta_r2_vs_A |
|:----------------------|-----------:|-------------:|------------:|------------------:|-----------------:|----------------:|
| A only (w=5s subset)  |        729 |        3.647 |      -0.022 |             0.338 |          nan     |         nan     |
| A + gaze w=5s         |        729 |        3.582 |      -0.011 |             0.341 |           -0.065 |           0.011 |
| A only (w=10s subset) |        728 |        3.601 |      -0.028 |             0.353 |          nan     |         nan     |
| A + gaze w=10s        |        728 |        3.56  |      -0.014 |             0.349 |           -0.041 |           0.013 |
| A only (w=20s subset) |        722 |        3.583 |      -0.028 |             0.344 |          nan     |         nan     |
| A + gaze w=20s        |        722 |        3.599 |      -0.022 |             0.312 |            0.016 |           0.006 |

<sub>source: `results\tables\ablation_windows.csv`</sub>


## 5. Feature importance — mean |SHAP|, out-of-fold

Each event is explained by the fold model that did not see its participant. Plots: `results/shap/shap_summary.png`, `shap_bar.png`, `shap_dependence_*.png`.

| feature                     |   mean_abs_shap |
|:----------------------------|----------------:|
| p_type_error_spatial        |          0.1287 |
| p_n_anomaly_types           |          0.1263 |
| p_trial_elapsed_time        |          0.0619 |
| p_time_since_prior_anomaly  |          0.0598 |
| p_actions_before_onset      |          0.0466 |
| w_prior_tlx_mean            |          0.0375 |
| p_prior_anomaly_rate        |          0.0351 |
| p_type_error_temporal       |          0.0331 |
| p_action_rate_so_far        |          0.031  |
| p_actions_in_current_step   |          0.0276 |
| p_trial_elapsed_frac        |          0.0253 |
| g_w10_pupil_mean            |          0.0251 |
| w_prior_trial_tlx_mental    |          0.0245 |
| p_type_error_handling       |          0.0237 |
| w_prior_trial_tlx_composite |          0.0228 |
| g_w10_valid_frac            |          0.0218 |
| p_prior_recovery_last       |          0.0213 |
| g_w10_gaze_velocity_mean    |          0.0204 |
| p_current_action_elapsed    |          0.0203 |
| g_w10_fixation_dispersion_y |          0.0199 |

<sub>source: `results\shap\shap_mean_abs.csv`</sub>


## 5b. Permutation importance (cross-check)

| feature                     |   mean |    std |   count |
|:----------------------------|-------:|-------:|--------:|
| p_n_anomaly_types           | 0.1244 | 0.0626 |      10 |
| p_type_error_spatial        | 0.1102 | 0.1003 |      10 |
| p_trial_elapsed_time        | 0.0258 | 0.0413 |      10 |
| p_time_since_prior_anomaly  | 0.0141 | 0.0473 |      10 |
| p_type_error_handling       | 0.0118 | 0.0147 |      10 |
| p_actions_before_onset      | 0.0096 | 0.0229 |      10 |
| p_type_error_temporal       | 0.0094 | 0.0142 |      10 |
| p_trial_elapsed_frac        | 0.0075 | 0.0131 |      10 |
| g_w10_fixation_dispersion   | 0.0049 | 0.0142 |      10 |
| g_w10_coverage              | 0.0047 | 0.0081 |      10 |
| p_type_error_procedural     | 0.0041 | 0.0142 |      10 |
| g_w10_fixation_dispersion_x | 0.0036 | 0.0175 |      10 |

<sub>source: `results\tables\permutation_importance.csv`</sub>


## 6. Error analysis

`bias` is mean(predicted − true): a negative bias means the model under-predicts burden for that stratum.

| stratum                |   n |   mae |   bias |   mean_true |
|:-----------------------|----:|------:|-------:|------------:|
| participant:LE07UF17   |  66 | 7.035 | -5.297 |       8.902 |
| type:error_procedural  | 139 | 6.91  | -4.304 |       9.184 |
| type:error_wrong_part  |  25 | 6.633 | -3.729 |       8.407 |
| type:error_handling    | 150 | 6.313 | -3.534 |       8.188 |
| participant:MA07LF04   | 158 | 5.154 | -1.911 |       6.265 |
| type:error_temporal    | 459 | 5.09  | -2.391 |       6.751 |
| participant:LE06AS03   | 226 | 5.06  | -1.942 |       6.511 |
| participant:KI05KO01   |  37 | 4.89  | -2.752 |       6.26  |
| trial_half:late        | 414 | 4.832 | -2.293 |       6.154 |
| task:Reassembly        | 496 | 4.792 | -2.341 |       6.25  |
| participant:ER10WE06   |  49 | 4.355 | -3.657 |       6.167 |
| participant:AL07EJ17   |  14 | 4.307 | -1.874 |       5.057 |
| later_anomaly_in_trial | 838 | 4.233 | -1.83  |       5.583 |
| trial_half:early       | 519 | 3.583 | -1.392 |       4.919 |
| type:error_spatial     | 343 | 3.521 | -1.659 |       4.682 |
| type:error_wrong_tool  |  34 | 3.445 | -1.334 |       5.386 |

<sub>source: `results\tables\error_analysis_by_type.csv`</sub>


## 6b. Worst-predicted events

| event_id                     | participant_id   | task        |   y_true |   y_pred |   abs_error |   onset_s |   p_trial_elapsed_frac |
|:-----------------------------|:-----------------|:------------|---------:|---------:|------------:|----------:|-----------------------:|
| MA07LF04_Reassembly_B_005#34 | MA07LF04         | Reassembly  |   194.93 |    19.16 |      175.77 |    566.36 |                   0.69 |
| LE07UF17_Reassembly_B_005#8  | LE07UF17         | Reassembly  |    72    |     4.62 |       67.38 |    241.68 |                   0.77 |
| LE07UF17_Disassembly_A_001#0 | LE07UF17         | Disassembly |    66.66 |     4.72 |       61.94 |     52.61 |                   0.16 |
| LE06AS03_Reassembly_A_003#4  | LE06AS03         | Reassembly  |    56.91 |     2.9  |       54.01 |     79.58 |                   0.23 |
| LE06AS03_Reassembly_A_001#5  | LE06AS03         | Reassembly  |    56.39 |     4.51 |       51.88 |     69.59 |                   0.07 |
| ER10WE06_Disassembly_A_001#5 | ER10WE06         | Disassembly |    50.25 |     3.46 |       46.79 |    139.7  |                   0.33 |
| KI05KO01_Reassembly_A_001#2  | KI05KO01         | Reassembly  |    48.4  |     3.95 |       44.45 |    379.42 |                   0.8  |
| LE06AS03_Reassembly_A_001#35 | LE06AS03         | Reassembly  |    44.63 |     3.48 |       41.15 |    575.03 |                   0.56 |
| LE06AS03_Reassembly_A_001#47 | LE06AS03         | Reassembly  |    45.31 |     5.02 |       40.29 |    789.9  |                   0.77 |
| MA07LF04_Reassembly_B_005#36 | MA07LF04         | Reassembly  |    46.19 |     6.73 |       39.47 |    779.43 |                   0.94 |

<sub>source: `results\tables\error_analysis_worst_events.csv`</sub>


## 7. Burden classification and calibration

Low/Medium/High tertiles are cut on the **training** fold each time. Chance balanced accuracy is 0.333. Curves: `results/figures/calibration_curve.png`.

| method       |   n |   balanced_accuracy |   auroc_ovr |   auprc_macro |   ece_macro |   brier_macro |
|:-------------|----:|--------------------:|------------:|--------------:|------------:|--------------:|
| uncalibrated | 933 |              0.4468 |      0.6209 |        0.4461 |      0.0981 |        0.2228 |
| isotonic     | 933 |              0.4493 |      0.6247 |        0.4447 |      0.0319 |        0.2105 |
| sigmoid      | 933 |              0.4531 |      0.6245 |        0.4407 |      0.032  |        0.2111 |

<sub>source: `results\tables\calibration_metrics.csv`</sub>


## 8. Policy simulation on IMPACT (s_r = 0.6)

| policy                |   n |   intervention_rate |   guidance_rate |   unnecessary_avoided |   missed_high |   correct_escalation |   false_alarm_on_low |   weighted_cost |
|:----------------------|----:|--------------------:|----------------:|----------------------:|--------------:|---------------------:|---------------------:|----------------:|
| adaptive              | 933 |               0.385 |           0.082 |                   173 |            96 |                  102 |                   40 |           1     |
| burden_threshold_only | 933 |               0.716 |           0.269 |                   121 |            20 |                  152 |                   64 |           0.325 |
| fixed_cue             | 933 |               1     |           0     |                     0 |             0 |                    0 |                    0 |           0     |
| fixed_guidance        | 933 |               1     |           1     |                     0 |             0 |                  322 |                  302 |           1     |

**Adaptive action mix by true burden class**

| true_class   |   cue |   guidance |   silent |
|:-------------|------:|-----------:|---------:|
| Low          | 0.295 |      0.132 |    0.573 |
| Medium       | 0.382 |      0.23  |    0.388 |
| High         | 0.385 |      0.317 |    0.298 |

**The framework case.** Of 333 high-utility events, **18** were held back. They differ from the 147 escalated ones almost entirely in worker skill (mean s_h 0.696 vs 0.232), not in interruption cost (mean C 0.770 vs 0.695) — the policy holds back on *skilled* workers facing a predicted-hard recovery, which is exactly the behaviour the s_h term is there to produce.


<sub>source: `results\tables\policy_decisions.csv`, `results/tables/policy_simulation.csv`</sub>


## 8b. Policy sensitivity

Cost-weight and system-skill sweeps. Figure: `results/figures/policy_sensitivity.png`.

| sweep        | setting                   |   intervention_rate |   missed_high_rate |   correct_escalation_rate |   false_alarm_rate |   weighted_cost |
|:-------------|:--------------------------|--------------------:|-------------------:|--------------------------:|-------------------:|----------------:|
| cost_weights | equal (1/3,1/3,1/3)       |               0.583 |              0.298 |                     0.317 |              0.132 |           0.729 |
| cost_weights | focus-heavy (0.6,0.2,0.2) |               0.638 |              0.242 |                     0.332 |              0.149 |           0.633 |
| cost_weights | phase-heavy (0.2,0.6,0.2) |               0.465 |              0.416 |                     0.27  |              0.109 |           0.942 |
| cost_weights | load-heavy (0.2,0.2,0.6)  |               0.645 |              0.233 |                     0.329 |              0.136 |           0.602 |
| cost_weights | no-gaze (0,0.5,0.5)       |               0.508 |              0.388 |                     0.28  |              0.116 |           0.892 |
| system_skill | s_r=0.3                   |               0.227 |              0.689 |                     0.255 |              0.113 |           1.491 |
| system_skill | s_r=0.4                   |               0.318 |              0.599 |                     0.292 |              0.136 |           1.335 |
| system_skill | s_r=0.5                   |               0.468 |              0.432 |                     0.307 |              0.136 |           0.999 |
| system_skill | s_r=0.6                   |               0.583 |              0.298 |                     0.317 |              0.132 |           0.729 |
| system_skill | s_r=0.7                   |               0.672 |              0.205 |                     0.326 |              0.139 |           0.549 |
| system_skill | s_r=0.8                   |               0.73  |              0.158 |                     0.36  |              0.152 |           0.469 |
| system_skill | s_r=0.9                   |               0.755 |              0.134 |                     0.391 |              0.166 |           0.433 |

<sub>source: `results\tables\policy_sensitivity.csv`</sub>


## 9. Human study

**Not yet run.** The instrument (`prototype/study.html`) and the analysis (`src/09_evaluation.py`) are built and the analysis has been validated end-to-end on synthetic responses, but no participants have been collected. See `docs/STUDY_PROTOCOL.md` for the pre-specified design and analysis plan.

Once `data/human_study/responses.csv` exists, run `python src/09_evaluation.py` and re-run this script.


## 10. Figure index

- `results\figures\burden_score_distribution.png`
- `results\figures\calibration_curve.png`
- `results\figures\eda_burden_by_group.png`
- `results\figures\eda_event_counts.png`
- `results\figures\eda_feature_correlation.png`
- `results\figures\eda_gaze_alignment.png`
- `results\figures\eda_gaze_features.png`
- `results\figures\eda_target_distribution.png`
- `results\figures\eda_tlx.png`
- `results\figures\policy_actions.png`
- `results\figures\policy_sensitivity.png`
- `results\shap\shap_bar.png`
- `results\shap\shap_dependence_p_n_anomaly_types.png`
- `results\shap\shap_dependence_p_trial_elapsed_time.png`
- `results\shap\shap_dependence_p_type_error_spatial.png`
- `results\shap\shap_summary.png`
