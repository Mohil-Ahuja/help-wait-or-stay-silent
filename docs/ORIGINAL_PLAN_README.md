# Forecasting Recovery Burden from Pre-Onset Worker State

DS4101 HTI project. At the moment an anomaly is detected in an industrial
assembly task, predict **how costly the recovery will be** — using only signals
available *before* the recovery starts — then use that forecast to decide whether
to stay silent, drop a subtle cue, or give active guidance.

Dataset: **IMPACT v1.1** (Wen et al., 2026) — 112 trials, 13 participants,
five-view RGB-D, egocentric eye tracking, procedural/anomaly annotations,
NASA-TLX. CC BY-NC-SA 4.0, academic and non-commercial use only.

The gap this fills: existing IMPACT benchmarks do **diagnosis** (classify the
anomaly type, recognise the phase once it is happening). None do **prognosis** —
forecasting recovery cost from early evidence — or use that forecast to time an
intervention.

---

## Layout

```
project/
├── data/
│   ├── raw/          downloaded IMPACT bundles (not in version control)
│   ├── processed/    parsed tables, aligned gaze arrays, out-of-fold predictions
│   ├── features/     the event-level feature matrix and its group definitions
│   └── human_study/  collected study responses
├── src/              the numbered pipeline, in run order
├── prototype/        browser replay interface + the study instrument
├── notebooks/        EDA
├── results/          metrics, tables, figures, SHAP output
├── report/           final report
└── docs/             data audit and the eye-tracking alignment write-up
```

## Setup

```bash
python -m pip install pandas numpy scipy scikit-learn xgboost shap \
                      matplotlib seaborn jupyter openpyxl
```
`ffmpeg` must be on the PATH (eye-tracking alignment and prototype clips).

### Getting the data

Everything is on Hugging Face, which avoids the Google Drive browser flow:

```bash
BASE=https://huggingface.co/datasets/KratosWen/IMPACT/resolve/main/v1.1
cd data/raw
curl -sSL -O $BASE/annotations/IMPACT-v1.1-annotations.zip
curl -sSL -O $BASE/eye_tracking/IMPACT-v1.1-eye-tracking-ego.zip
curl -sSL -O $BASE/videos/IMPACT-v1.1-videos-ego.zip     # 13.5 GiB
unzip -q IMPACT-v1.1-annotations.zip        -d impact_annotations
unzip -q IMPACT-v1.1-eye-tracking-ego.zip   -d impact_eye
unzip -q IMPACT-v1.1-videos-ego.zip         -d impact_videos
```

The ego **video** bundle is not optional here, though the plan treated it as such:
the eye-tracking traces carry no documented mapping to video frames, and the only
reliable way to recover it is optical flow against the glasses gyroscope. See
`docs/EYE_TRACKING_ALIGNMENT.md`. Do **not** fetch the other four views (132 GB);
nothing in this project uses them.

## Running the pipeline

```bash
python src/00_explore.py                       # audit every asset, fail loudly
python src/01_parse_annotations.py             # trials.csv, segments.csv
python src/psr_steps.py                        # procedure-step keyframes
python src/tlx.py                              # NASA-TLX, orientation check
python src/trial_order.py                      # true session order
python src/02_parse_eyetracking.py --align     # per-trial gaze/video offset (slow)
python src/02_parse_eyetracking.py             # gaze arrays on the video clock
python src/03_build_target.py                  # anomaly episodes + target
python src/04_feature_engineering.py           # the feature matrix
python src/05_model_train.py                   # baselines + Ridge/RF/XGBoost
python src/06_ablation.py                      # A/B/C ablation + SHAP
python src/07_calibration.py                   # burden score + calibration
python src/08_policy.py                        # Ramnauth policy + sensitivity
python src/build_prototype.py                  # scenarios + video clips
```

`--align` decodes all 112 ego videos and takes roughly an hour; results are
cached in `data/processed/et_alignment.csv`, so re-runs only fill gaps.

## The prototype and the study

```bash
cd prototype && python serve.py 8000
```

`serve.py` is a threaded static server with byte-range support. `python -m http.server` is single-threaded and ignores `Range`, which stalls video playback.
* `http://localhost:8000/` — the replay interface (pick a scenario and a
  condition, watch the assistant decide).
* `http://localhost:8000/study.html` — the study session: consent, practice,
  three counterbalanced condition blocks, per-block NASA-TLX, preference ranking,
  CSV export.

Browsers block `fetch` on `file://`, so it must be served over http.

Collected sessions are appended to `data/human_study/responses.csv`, then:

```bash
python src/09_evaluation.py                    # analyse collected responses
python src/09_evaluation.py --simulate         # validate the pipeline first
```

## Method in one page

**Target.** An anomaly episode is a maximal run of frames where either hand is
annotated `anomaly` (small gaps merged). Its recovery is the next annotated
`recovery` run. `recovery_duration = recovery_end − onset`. 933 episodes over
95 executions. Only 10.7 % carry an annotated recovery run, so the target is best
described as *time from onset to the end of annotated abnormality*.

**Features**, one row per episode, all strictly pre-onset:
* **A — procedural context**: step at onset, elapsed time in it, actions so far,
  position in the trial, prior anomalies and their burdens, the anomaly types
  visible *at the onset frame*.
* **B — pre-onset gaze**: fixation count/duration/dispersion, saccade rate and
  amplitude, gaze entropy and velocity, pupil level and slope, over 5 s / 10 s /
  20 s windows ending at onset.
* **C — prior workload**: NASA-TLX from previously completed trials only.

**Validation.** Leave-one-subject-out over the 13 participants, always. Never a
random event-level split. Fold sizes span 4 to 226 events, so per-fold numbers are
reported with fold size and the pooled out-of-fold metrics are the headline.

**Policy.** The Ramnauth *To Help or Not to Help?* framework, operationalised on
IMPACT signals: utility `U` is the calibrated burden score, cost `C` combines gaze
focus, mid-action interruption and prior workload, `s_h` is participant skill from
their own earlier trials, `s_r` is fixed system skill. `NB = U·s_r − C·s_h` maps to
silent / cue / guidance, with the guidance threshold `T` tuned on the training
fold only.

## Things this project deliberately does not do

* No video model is trained; only annotations, gaze and released metadata.
* No random splits, ever — LOSO by participant.
* No feature sees the anomaly interval or the recovery. Episode-level anomaly
  fields exist but are descriptive only; the models get onset-frame fields.
* No claim of real-time or robotic deployment — this is a replay simulation.
* The target is not invented: it comes from released timestamps.

## Read next

* `docs/DATA_AUDIT.md` — what each file contains, and every decision taken where
  the release is under-specified.
* `docs/EYE_TRACKING_ALIGNMENT.md` — how the gaze traces were aligned to video,
  and why the obvious approaches fail.
* `report/REPORT.md` — results and discussion.
