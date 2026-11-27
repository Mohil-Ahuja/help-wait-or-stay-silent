# IMPACT v1.1 — data audit and documented schema

Phase 0 deliverable: what was downloaded, what each file type contains, and the
decisions taken where the release left something under-specified.

## What was actually downloaded

The plan budgeted `annotations` + `eye_tracking` + `sample`. Two corrections came
out of the audit:

* **The benchmark repo already carries protocol assets.** `git clone` of
  `Kratos-Wen/IMPACT` brings 453 MB of frame labels, mappings, masks and splits
  under `dataset/`. Useful for cross-checking, but the canonical per-trial JSON
  lives in the `annotations` bundle.
* **The ego video bundle turned out to be required, not optional.** Recovering the
  eye-tracking-to-video alignment needs optical flow from the ego video (see
  `EYE_TRACKING_ALIGNMENT.md`), and Phase 5 needs clips. This is the 13.5 GiB
  `videos-ego` bundle, not the 132 GB all-view set the plan warns against.

| bundle | size | why |
| --- | ---: | --- |
| `annotations/IMPACT-v1.1-annotations.zip` | 8.1 MiB | all annotations + NASA-TLX |
| `eye_tracking/IMPACT-v1.1-eye-tracking-ego.zip` | 252 MiB | gaze traces |
| `sample/IMPACT-v1.1-sample.zip` | 2.8 GiB | quick-start, 3 executions with media |
| `videos/IMPACT-v1.1-videos-ego.zip` | 13.5 GiB | alignment + prototype clips |

All four are mirrored on Hugging Face (`KratosWen/IMPACT`) and downloadable with
plain `curl`, which avoids Google Drive's browser flow.

## Corpus shape (verified, `src/01_parse_annotations.py`)

* 112 executions, 13 participants, 7.70 hours in the ego view
  (39.5 h across all five views).
* 5–10 trials per participant; 57 Disassembly, 55 Reassembly.
* 13,148 annotated segments: 11,529 `normal`, 1,420 `anomaly`, 199 `recovery`.
* Segments are per-hand: 7,569 `right`, 5,579 `left`.
* Ego fps is 24.917 for every trial; exocentric views are 30 fps.

## Annotation schema — `AF-S/annotations/{view}/<execution>_<view>.json`

These are the canonical bimanual annotations; PPR and ATR assets are generated
from them, so working from AF-S directly avoids a lossy round-trip.

```
video_id, view, view_start, view_end
meta_data     : fps, resolution{width,height}, num_frames, view_start, view_end
anomaly_types : 6 entries  (error_temporal, error_spatial, error_handling,
                            error_wrong_part, error_wrong_tool, error_procedural)
verbs         : 22 entries        nouns: 19 entries
action_labels : 138 entries       (the v1.1 TAS-B vocabulary)
segments[]    : action_label, verb, noun, start_frame, end_frame,
                phase ∈ {normal, anomaly, recovery},
                anomaly_type (6-element multi-hot),
                entity ∈ {left, right}
```

Frames are inclusive on both ends; `time = frame / fps`.

**The views share one time base — with two exceptions.** Every view has
`view_start = 0`. The four exocentric views agree on duration to the microsecond
across all 112 executions, and ego agrees with them to within ~3 s (frame-count
rounding at 24.917 vs 30 fps). That is what makes the front-view PSR labels usable
on the ego timeline.

Two executions break this and would silently misplace every step if used:

| execution | ego | front |
| --- | ---: | ---: |
| `LE06AS03_Disassembly_A_001` | 141.5 s | 907.1 s |
| `LE07UF17_Reassembly_A_001` | 778.8 s | 943.7 s |

The released ego clip covers a different window from the exocentric views for
these two, so `src/psr_steps.py` excludes them from the step table (they fall back
to `NaN` step features, like the executions PSR never covered) and
`src/00_explore.py` re-checks the condition on every run. `LE06AS03` is the
largest LOSO fold, so leaving this unguarded would have corrupted the biggest
single block of events.

## Anomaly episodes and the target — `src/03_build_target.py`

The release marks phases per hand and per segment; it does not ship "events".
Episodes are built as follows:

1. Take the union over both hands of frames labelled `anomaly`.
2. Merge runs separated by ≤ 12 frames (~0.5 s), mirroring the contiguous-run
   merge visible in the released ATR segment manifests.
3. Attach the first `recovery` run that starts at or after the episode ends,
   within 60 s, and before the next episode's onset.

This yields **933 anomaly episodes** over 95 of the 112 executions — the effective
N the plan hoped for, well above the 112 trials.

```
recovery_duration       = recovery_end − anomaly_onset      (seconds)
recovery_actions_count  = non-null action segments overlapping that interval
recovery_steps_involved = PSR keyframes falling inside it
```

**Caveat that must reach the report.** Only 100 of 933 episodes (10.7 %) have an
annotated `recovery` run. For the other 89 % the burden interval is the anomaly
interval itself, so `recovery_duration` is in practice dominated by *anomaly
duration*. The target is faithful to the plan and invented nothing, but it should
be described as "time from onset to the end of annotated abnormality", not as
"time spent recovering".

Distribution: mean 5.47 s, median 2.61 s, sd 10.08 s, max 194.9 s — strongly
right-skewed, which is why every regressor is fitted on `log1p(y)`.

Episode counts are very uneven across participants (4 for `ER07AD15`, 226 for
`LE06AS03`), so LOSO folds differ in size by two orders of magnitude and per-fold
metrics must be read with fold size alongside.

### Onset-time knowledge versus episode-level knowledge

An early model made `n_anomaly_types` its single strongest feature. That field
pools anomaly types across the *whole* episode, which extends past the onset — a
detector standing at the onset frame cannot know it. The event table therefore
carries both:

* `anomaly_types`, `n_anomaly_types`, `bimanual` — episode level, descriptive only.
* `onset_anomaly_types`, `onset_n_anomaly_types`, `onset_bimanual` — what the
  segments covering the onset frame actually say. **Only these become features.**

Fixing this dropped pooled out-of-fold R² from 0.15 to 0.03–0.08. The lower number
is the honest one.

## Procedure steps — `PSR/labels/{train,val,test}/<execution>_front/`

`PSR_labels.csv` is sparse and keyframe-based: `<front_frame>.jpg, step_id,
description`, with several component states sharing one keyframe. 1,579 rows over **90 of the 112 executions** (median 7 distinct keyframes per
trial): PSR itself covers 92, and the two ego/front mismatches above are dropped.
`src/psr_steps.py` maps front frames onto ego frames by the fps ratio and collapses
co-occurring states into one `step_ordinal`. The 22 executions without usable PSR steps yield
`NaN` step features, which the tree models handle natively.

## Eye tracking — `eye_tracking/ego/<execution>_ego_eye_tracking.tsv`

Tobii Glasses export, 74 columns, tab-separated, rows interleaved by `Sensor`
(`Eye Tracker` at 100 Hz, `Gyroscope` / `Accelerometer` at ~120 Hz, `Magnetometer`).
Columns used: `Recording timestamp`, `Gaze point X/Y`, `Pupil diameter left/right`,
`Validity left/right`, `Eye movement type` (Fixation / Saccade / EyesNotFound /
Unclassified), `Gaze event duration`, `Eye movement type index`, `Gyro X/Y/Z`.

The alignment to video frames is undocumented in the release and had to be
reconstructed. See **`EYE_TRACKING_ALIGNMENT.md`** — this is the single largest
piece of data work in the project.

## NASA-TLX — `metadata/NASA_TLX_anonymized.xlsx`

One row per execution, **112/112 matched** to annotation ids with no strays.
Columns: `Release_Video_Name`, `trained` (novice 78 / expert 34), and the six
subscales on the raw 21-point (0–20) scale.

No pairwise weights ship with the release, so the composite is the unweighted
**RTLX**, rescaled to 0–100 (mean 22.4, sd 16.1).

`Performance` is stored **higher = better**, unlike the demand subscales. Verified
empirically: correlations with the mean of the five demand subscales are
mental .87, physical .85, temporal .76, effort .90, frustration .78, and
**performance −.38** — the only negative one. It is therefore reverse-scored
before averaging (`src/tlx.py::validate_performance_orientation` re-runs this check).

Because TLX is collected *after* a trial, the current trial's score can never be a
feature. Only prior-trial scores are used.

## Session order — `src/trial_order.py`

Trial ids are not session order: participants interleaved Disassembly and
Reassembly runs. The Tobii header carries `Recording date` / `Recording start
time`, parsed for **112/112** trials, and the recovered order differs from the id
order for **all 13** participants. This matters for `prior_trial_tlx_*` and for the
participant-skill term `s_h`, both of which are defined over previously completed
trials.

## Licence

Dataset assets are CC BY-NC-SA 4.0 — academic, non-commercial use, share-alike.
This applies to the derived feature matrices and to the video clips embedded in
the prototype.
