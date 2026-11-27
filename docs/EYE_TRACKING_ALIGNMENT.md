# Aligning IMPACT eye tracking to the released videos

## The problem

IMPACT v1.1 ships one Tobii Glasses TSV per trial under `eye_tracking/ego/`, but
the release documents **no mapping** from the TSV's `Recording timestamp` column
to frame indices in the released ego video. Every downstream gaze feature depends
on that mapping, so it had to be recovered before Phase 2 could run.

What the raw files tell us, measured across all 112 trials:

| quantity | value |
| --- | --- |
| eye-tracker sampling rate | 100 Hz, contiguous (max inter-sample gap 11 ms, no internal dropouts) |
| TSV window length / video duration | median 0.88 (range 0.70 – 0.99) |
| `Recording duration` header / video duration | consistently > 1 |
| first TSV timestamp | 0.1 – 97.2 s into the glasses recording |

So each TSV is a clean contiguous trim of a **longer** glasses recording, and its
window is shorter than the video. The video is itself a trim of the same
recording. Neither end of the TSV coincides with either end of the video, which
rules out the two obvious guesses (align at the head, align at the tail).

## What did not work

**Sync pulses.** The `Event` column carries `SyncPortOutHigh` / `SyncPortOutLow`
pairs. These turned out to be a free-running 10.031 s clock present throughout the
recording, not a marker of camera start or stop: the first pulse in each file is
simply the first multiple of the period after the trim point. They give clock
drift but no absolute anchor.

**Gyro against the action annotations.** Cross-correlating head-motion magnitude
with a binary "an action is annotated here" signal gave weak, scattered peaks
(r = 0.05 – 0.41, argmax offsets ranging from −3.6 s to +100 s, with the largest
correlations at offsets that retained only a third of the video). Annotated action
presence is simply not a sharp enough proxy for head movement.

## What worked

The ego camera is **head-mounted**, so two independent sensors measure the same
physical quantity: global optical flow in the released video, and the glasses
gyroscope. Cross-correlating them recovers the offset directly.

```
et_time = video_time + offset
```

Implementation (`src/02_parse_eyetracking.py`):

1. Decode the ego video to 64×36 grayscale at 10 Hz via ffmpeg and take the mean
   absolute inter-frame difference — a cheap global-motion proxy.
2. Resample gyroscope magnitude `sqrt(gx² + gy² + gz²)` onto the same 10 Hz grid.
3. Scan offsets from −20 s to +120 s in 0.1 s steps, keeping only candidates that
   retain at least 45 % of the video (otherwise short overlaps win spuriously),
   then refine around the peak in 0.01 s steps.

The peak is unambiguous — roughly r ≈ 0.85 with a half-width under 0.2 s, an order
of magnitude sharper than the annotation-based attempt:

| execution | offset | r | gaze coverage of the video |
| --- | ---: | ---: | ---: |
| `AL07EJ17_Disassembly_A_001` | +26.29 s | 0.860 | 70 % |
| `AL07EJ17_Reassembly_A_002` | +12.98 s | 0.827 | 88 % |
| `ER07AD15_Disassembly_A_001` | +22.57 s | 0.854 | 76 % |

Per-trial offsets vary widely, which is why no single global rule fits.

## Consequences for the project

* **Gaze does not cover every trial.** After alignment the tracker window covers
  a median of about 80 % of each video, and the uncovered part is usually the head
  of the trial. Anomalies whose 10 s pre-onset window falls outside the covered
  span get no gaze features. `MIN_GAZE_COVERAGE` in `src/config.py` (default 0.30)
  sets how much of the window must be covered before features are emitted; below
  it, the gaze columns are `NaN` and the tree models route around them.
* **The ablation must compare like with like.** Because group B is defined on
  fewer events than group A, `src/06_ablation.py` reports every group twice: once
  on all events and once on the common subset where gaze is available, so the
  A → B → C comparison is not confounded with a change of sample.
* **The estimate is empirical, not documented.** It should be reported as a
  reconstruction, and the per-trial correlation in
  `data/processed/et_alignment.csv` is the evidence for it. Trials whose peak
  correlation is low deserve exclusion from gaze-dependent analyses.
* **This is worth raising with the dataset authors.** If an official
  timestamp-to-frame mapping exists, it should replace this reconstruction.

## Reproducing

```bash
python src/02_parse_eyetracking.py --align     # writes data/processed/et_alignment.csv
python src/02_parse_eyetracking.py             # writes data/processed/gaze/*.npz
```

The alignment stage needs the ego videos (`videos/IMPACT-v1.1-videos-ego.zip`,
13.5 GiB) and ffmpeg on the PATH. Results are cached, so re-running only
processes trials that are not yet aligned.
