# Forecasting Recovery Burden from Pre-Onset Worker State: Toward Timely Assistance in Industrial Assembly

DS4101 — Human-Technology Interaction

All numbers cited here are produced by the pipeline and tabulated in
[`RESULTS.md`](RESULTS.md), which is regenerated from `results/` by
`src/make_report.py`. Nothing in this report is hand-entered.

---

## 1. Introduction and motivation

An assistant that watches someone assemble a machine faces a timing problem
before it faces a content problem. Knowing *that* something has gone wrong is not
enough to know whether to say anything: a worker who will fix a slipped grip in
one second does not need to be told, and interrupting them costs more than it
returns. The useful question at the moment of detection is **how expensive this
recovery is about to be**, and that question is a forecast, not a classification.

This project builds that forecast on IMPACT v1.1 and then uses it to drive an
intervention policy grounded in an explicit theory of when helping is
appropriate.

## 2. Related work and the gap

IMPACT ships seven benchmark tasks. Every one of them is **diagnostic**: temporal
action segmentation, short-term action anticipation, anomaly *type* recognition
(ATR), procedural *phase* recognition (PPR — labelling frames `NORMAL` /
`ANOMALY` / `RECOVERY`), procedure step recognition, assembly state recognition.
They answer "what is happening" or "what just went wrong".

None is **prognostic**. Nothing in the released benchmarks forecasts the *cost* of
what happens next from evidence available before it happens, and nothing connects
such a forecast to a decision about whether to intervene. That is the gap this
project occupies.

For the decision layer we adopt the framework of Ramnauth, Brščić and
Scassellati (2026), *To Help or Not to Help?*, which makes the appropriateness of
help a function of four quantities: human skill `s_h`, system skill `s_r`, the
utility of helping `U`, and its cost `C`. To our knowledge this is its first
empirical operationalisation on real industrial-assembly sensor data.

## 3. Dataset

IMPACT v1.1 (Wen et al., 2026): 112 executions by 13 participants disassembling
and reassembling an angle grinder, five synchronised RGB-D views, egocentric
audio and eye tracking, dense bimanual annotations, and per-trial NASA-TLX.
CC BY-NC-SA 4.0, academic and non-commercial use.

We use the ego view only: the canonical AF-S bimanual annotations (all 112
trials), the front-view PSR procedure-step keyframes, the egocentric Tobii traces,
the NASA-TLX workbook, and the ego videos. `docs/DATA_AUDIT.md` documents every
file's schema and every decision taken where the release is under-specified.

Three data findings shaped the whole project and are worth stating up front.

**The eye tracking has no documented alignment to the videos.** Each Tobii TSV is
a clean contiguous 100 Hz trim of a longer glasses recording whose window neither
starts nor ends with the released video. The obvious anchors fail: the
`SyncPortOut` events are a free-running 10.031 s clock with no absolute
reference, and cross-correlating head motion against the action annotations gives
weak, scattered peaks (r = 0.05–0.41). What works is physics — the ego camera is
head-mounted, so video optical flow and the glasses gyroscope measure the same
angular velocity. Cross-correlating them recovers a per-trial offset with a sharp
peak (median r = 0.775 over 112 trials, half-width under 0.2 s). Offsets range
from −0.7 s to +55.8 s, so no global rule would have worked. The four trials whose
peak falls below r = 0.5 are excluded from gaze features rather than trusted.
Full write-up: `docs/EYE_TRACKING_ALIGNMENT.md`.

**Recovery is rarely annotated.** Of 933 anomaly episodes, only 100 (10.7 %) have
an annotated `recovery` run. For the rest the burden interval is the anomaly
interval itself. The target is therefore honestly described as *time from onset to
the end of annotated abnormality*, not *time spent recovering*. This is a real
limitation of the label, not of the method.

**Two executions have a broken ego/exocentric correspondence.** The four
exocentric views agree on duration to the microsecond throughout, but
`LE06AS03_Disassembly_A_001` (ego 141.5 s vs front 907.1 s) and
`LE07UF17_Reassembly_A_001` (778.8 s vs 943.7 s) do not. Mapping front-view PSR
frames onto ego time would silently misplace every step in them, so they are
excluded from the step table. `LE06AS03` is the largest LOSO fold, so this was
worth catching.

## 4. Method

### 4.1 Target: recovery burden

An **anomaly episode** is a maximal run of frames in which either hand is
annotated `anomaly`, merging runs separated by ≤ 12 frames (~0.5 s) — the same
contiguous-run merge visible in the released ATR segment manifests. Its recovery
is the first `recovery` run beginning at or after the episode ends, within 60 s,
and before the next episode's onset.

```
recovery_duration       = recovery_end − anomaly_onset          (seconds)
recovery_actions_count  = non-null action segments overlapping the interval
recovery_steps_involved = PSR procedure-step keyframes inside it
```

This yields **933 episodes** over 95 of 112 executions — far above the 112 trials,
as hoped. The distribution is strongly right-skewed (mean 5.47 s, median 2.61 s,
max 194.9 s), so every regressor is fitted on `log1p(y)` and reported in seconds.
The three burden measures agree with each other, which is a useful check that the
target is not an artefact of one annotation stream.

### 4.2 Features, and the no-leak rule

One row per episode; every feature computed strictly before the onset frame.

* **Group A — procedural context** (29 features): PSR step active at onset and
  time elapsed in it, actions completed so far and the rate, whether the onset
  falls mid-action, position in the trial, prior anomalies in the trial and their
  burdens, time since the previous one, and the anomaly types visible at the
  onset frame.
* **Group B — pre-onset gaze** (20 features per window): fixation count, rate and
  mean duration, fixation dispersion, saccade count, rate and amplitude, gaze
  entropy over an 8×8 grid, gaze velocity, pupil mean and slope, plus coverage
  and validity diagnostics. Windows of 5 s, 10 s and 20 s ending **at** the onset.
* **Group C — prior workload** (8 features): NASA-TLX composite, mental,
  frustration and effort from the participant's most recently *completed* trial,
  their running mean and trend, and the novice/expert flag.

Two leakage controls matter.

*TLX is collected after a trial*, so the current trial's score can never be a
feature; only prior trials enter. Recovering the true session order from the Tobii
recording timestamps was necessary for this — trial ids are not chronological, and
the recovered order differs from the id order for **all 13** participants.

*Episode-level anomaly fields leak the future.* An early model made
`n_anomaly_types` its single strongest feature by mean |SHAP|. That field pools
types across the whole episode, which extends past the onset — a detector standing
at the onset frame cannot know it. Replacing it (and `bimanual`, and the type
indicators) with onset-frame-only equivalents dropped pooled out-of-fold R² from
0.15 to 0.03–0.08. **The lower number is the honest one**, and it is the one
reported everywhere below.

### 4.3 Validation

Leave-one-subject-out over the 13 participants, always; never a random
event-level split. A Kruskal-Wallis test across participants confirms a strong
participant effect, which is exactly why. Fold sizes span 4 to 226 events, so
per-fold R² is unstable by construction and the **pooled** out-of-fold metrics are
the headline; per-fold numbers are always reported with fold size.

### 4.4 Calibration and the policy

Predicted durations become a burden score `U ∈ [0,1]` by percentile rank within
the *training* fold's predicted distribution — monotone, so it preserves the
model's ordering, while giving the threshold a stable scale. A Low/Medium/High
head is fitted alongside, with tertile cut-points taken from the training fold and
probabilities calibrated by isotonic and Platt scaling.

The Ramnauth quantities are operationalised entirely from features already built:

| term | operationalisation |
| --- | --- |
| `U` | calibrated burden score |
| `C` | equal-weighted mean of: `1 −` normalised pre-onset fixation dispersion (tight gaze = deep focus = costlier to break); 1 if the onset is mid-action; normalised prior-trial TLX |
| `s_h` | participant's own prior trials: fast prior recoveries and a low prior anomaly rate both raise skill |
| `s_r` | fixed at 0.6 — the system offers text cues, not physical help |

`NB = U·s_r − C·s_h`, mapping to **silent** (`NB < 0`), **subtle cue**
(`0 ≤ NB < T`) and **active guidance** (`NB ≥ T`). Every normaliser, cut-point and
the threshold `T` is fitted on the training fold only. `T` is grid-searched to
minimise `2·P(silent | truly High) + 1·P(guidance | truly Low)`.

## 5. Results

### 5.1 H1 — procedural context beats the naive baselines: **supported, modestly**

All three models beat every naive baseline on pooled MAE and on rank correlation
(full table: RESULTS §3).

| | pooled MAE (s) | pooled R² | pooled Spearman |
| --- | ---: | ---: | ---: |
| global mean | 4.97 | −0.006 | −0.16 |
| global median | 4.21 | −0.085 | −0.16 |
| per-anomaly-type mean | 4.23 | −0.018 | 0.24 |
| participant prior history | 5.44 | −0.063 | 0.11 |
| **Random Forest** | **4.04** | 0.037 | **0.383** |
| XGBoost | 4.14 | 0.065 | 0.345 |
| Ridge | 4.32 | **0.074** | 0.382 |

The signal is real but small: roughly 0.9 s of MAE over the global mean and a
rank correlation near 0.38 where the baselines sit at zero. Pooled R² of 0.04–0.07
means the model explains only a few percent of variance in a very heavy-tailed
target. **The ordering is usable; the magnitude is not.** That distinction matters
downstream, because the policy only needs the ordering.

A note on the plan's third baseline. Under strict LOSO a per-participant mean over
the *held-out* participant's own events is not computable from the training fold.
We substituted the deployable analogue — the participant's mean burden over their
own previously completed trials — which is available to a real system at decision
time. It performs worst of all baselines, which is itself informative: a worker's
past average is a poor guide to their next recovery.

### 5.2 H2 — pre-onset gaze adds value: **weakly supported at best**

Comparing groups on identical rows (the 728 events with a usable 10 s window):

| group | pooled MAE (s) | pooled R² | pooled Spearman |
| --- | ---: | ---: | ---: |
| A — procedural | 3.601 | −0.028 | 0.353 |
| B — A + gaze | **3.560** | −0.014 | 0.349 |
| C — B + workload | 3.690 | −0.028 | 0.330 |
| gaze only | 3.817 | −0.087 | −0.024 |

Gaze buys about 0.04 s of MAE and a hair of R², and *costs* a little rank
correlation. On its own it carries essentially nothing (Spearman −0.02). The
window sweep (5 s / 10 s / 20 s) shows the same picture at every length. We
therefore report H2 as **not meaningfully supported for the forecast**. Gaze does
turn out to matter — but for the cost term, not the utility term (§5.5).

### 5.3 H3 — prior-trial workload is predictive: **not supported**

Workload alone reaches pooled R² of −0.045 and Spearman 0.077, and adding it to B
makes things worse on every metric. This is the plan's own predicted weakness
("NASA-TLX is trial-level, not continuous — a weaker signal than gaze"), confirmed.

The reason is worth stating precisely, because TLX is *not* uninformative. At the
trial level it tracks burden strongly: a trial's RTLX composite correlates with
its total recovery burden at ρ = 0.48 (p = 1 × 10⁻⁶) and with mean burden at
ρ = 0.44. But that score is collected *after* the trial it describes, so it can
never be a feature for that trial — using it would be pure leakage. What the model
is allowed to see is the *previous* trial's score, and workload evidently does not
carry across trials the way it holds within one. TLX measures the trial it
followed, not the one it precedes.

### 5.4 What the model actually uses

Out-of-fold SHAP and permutation importance agree on the ranking. The two largest
contributors are what the detector sees *at* the onset frame — whether the anomaly
is spatial (`p_type_error_spatial`, mean |SHAP| 0.129) and how many distinct
anomaly types are active at once (0.126) — followed by procedural and historical
terms: how far into the trial the onset falls, time since the previous anomaly,
how many actions preceded it, and the prior-anomaly rate. Gaze appears only
outside the top ten, led by pre-onset pupil diameter (0.025), consistent with the
weak H2 result. Note that `p_n_anomaly_types` here is the *onset-frame* count; its
episode-level twin was the leak removed in §4.2, and stripping the future out of it
cut its importance roughly in half.

Error analysis is blunt about where this fails. Residuals are dominated by a small
number of very long recoveries, and the model **systematically under-predicts**
them — bias is negative in every anomaly-type stratum, and most negative exactly
where recoveries are longest (`error_procedural`, mean true 9.2 s, bias −4.3 s;
`error_wrong_part`, −3.7 s; `error_handling`, −3.5 s). The worst single case is a
194.9 s recovery predicted at 19.2 s. Long recoveries are exactly the events an
assistant would most want to catch, and this model catches their *ordering* better
than their *magnitude*.

### 5.5 Calibration and policy

The Low/Medium/High head reaches balanced accuracy 0.45 (chance 0.33) and macro
AUROC 0.62. Isotonic calibration cuts macro ECE from 0.098 to 0.032, so the
probabilities the policy thresholds are meaningfully scaled even though the
underlying discrimination is modest.

The policy simulation (RESULTS §8) is where the interesting result sits:

| policy | interventions | unnecessary avoided | missed high | correct escalations | weighted cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed (guidance every anomaly) | 100 % | 0 | 0 | 322 | 1.00 |
| burden threshold only | 80 % | 121 | 20 | 152 | **0.34** |
| **Ramnauth adaptive** | 58 % | **173** | 96 | 102 | 0.73 |

**H6 is not supported as specified.** On the pre-registered weighted cost, a plain
threshold on predicted burden beats the full Ramnauth policy (0.34 vs 0.73). The
adaptive policy is markedly more conservative: it intervenes in 58 % of events
instead of 80 %, avoids the most unnecessary interruptions of the three, and pays
for it by missing 30 % of high-burden events.

Whether that trade is good depends entirely on the relative price of an
interruption and a missed opportunity — which is a design decision, not an
empirical one. Our chosen 2:1 weighting says it is a bad trade. A workplace where
interruptions are genuinely expensive would weight it differently. The honest
statement is that the framework buys *fewer interruptions*, not *better decisions
under our cost function*.

The framework's own mechanism does work as intended. Of 333 high-utility events,
18 were held back, and they differ from the escalated ones overwhelmingly in
**worker skill** (mean `s_h` 0.696 vs 0.232) rather than interruption cost (0.770
vs 0.695). The policy holds back on skilled workers facing a predicted-hard
recovery — precisely the behaviour the `s_h` term exists to produce, and precisely
what a raw burden threshold cannot express.

Gaze earns its place here. Dropping the gaze-focus component from the cost term
degrades the policy substantially (weighted cost 0.729 → 0.892, missed-high rate
0.298 → 0.388). So the pre-onset gaze signal is informative about *whether this is
a good moment to interrupt* even though it is nearly useless for *how long the
recovery will take*. That split — gaze as a cost signal, not a utility signal — is
the most interesting empirical finding in the project, and it is not something the
original plan anticipated.

Sensitivity analysis (RESULTS §8b) shows the policy is smoothly and predictably
sensitive to `s_r` across 0.3–0.9 and is most damaged by over-weighting the
task-phase component of cost. No setting produces a discontinuity.

### 5.6 H4 — generalisation across anomaly types

MAE varies about two-fold across the six types, from 3.4 s (`error_wrong_tool`)
and 3.5 s (`error_spatial`) to 6.3–6.9 s (`error_handling`, `error_wrong_part`,
`error_procedural`). That ordering tracks how long recoveries of each type
actually are (mean true burden 5.4 s and 4.7 s versus 8.2–9.2 s), so the spread
reflects target difficulty rather than a type the model cannot handle: there is no
category on which it collapses. H4 therefore holds in the weak sense that
performance is not concentrated in one type. Given the overall effect size, this
should not be over-read.

### 5.7 H5 — the human study

**Not run.** The instrument and the analysis are complete and the analysis has
been validated end-to-end on synthetic responses, but no participants have been
collected. See §7.

## 6. Discussion

The headline is a split verdict. The forecasting model works in the weak sense
that matters for a policy — it *ranks* recovery burden well above chance from
purely pre-onset evidence — and does not work in the sense that would justify
showing a worker a predicted number of seconds. Anyone building on this should use
the ordering and discard the magnitude.

The second finding is about where each signal belongs. The project set out
expecting gaze to improve the *forecast*. It does not. It improves the *cost*
estimate — whether now is a good moment to speak — which is a different job in a
different half of the decision. A framework that separates utility from cost made
that visible; a single-threshold design would have concluded "gaze doesn't help"
and thrown it away.

The third is methodological. Two of this project's largest effects came from
things that are not modelling at all: catching an episode-level feature that
leaked the future (which halved the apparent R²), and reconstructing an
undocumented sensor alignment from first principles (without which group B does
not exist). On a dataset this small, data-integrity work dominates model choice.

## 7. Limitations

* **13 participants.** Subject-level generalisation is weak, and fold sizes span
  4 to 226 events, so per-fold statistics are noisy. Pooled metrics are reported
  for this reason.
* **The target is a proxy twice over.** Only 10.7 % of episodes have an annotated
  recovery, so the label is mostly anomaly duration; and even a genuine costly
  recovery does not establish that intervening would have shortened it. Nothing
  here demonstrates that assistance helps — only that costly recoveries are
  partly foreseeable.
* **The eye-tracking alignment is reconstructed, not documented.** It is
  well-evidenced (median r = 0.775, sharp peaks) and low-confidence trials are
  excluded, but it should be replaced if the dataset authors publish an official
  mapping. This is worth raising with them.
* **Gaze covers 78 % of events, and not at random.** The uncovered part is usually
  the head of a trial, and covered events have significantly *shorter* burdens
  than uncovered ones (median 2.29 s vs 3.33 s, Mann-Whitney p = 5 × 10⁻⁵). So the
  gaze subsample is biased toward the easy end of the target. The ablation
  controls for this by comparing A, B and C on identical rows, but it means the
  gaze results describe a systematically easier slice of the data and should not
  be extrapolated to the long recoveries that matter most.
* **NASA-TLX is trial-level**, collected after the fact, and contributes nothing
  to the forecast.
* **Effect sizes are small.** Pooled R² of 0.04–0.07 is a weak model by any
  standard. The rank correlation is the defensible claim.
* **The policy comparison depends on a chosen cost weighting.** Under 2:1 the
  Ramnauth policy loses to a plain threshold. This is reported rather than tuned
  away.
* **The prototype is a replay.** It does not run in real time, does not control a
  robot, and the planned study has participants watching clips rather than
  assembling anything — ecological validity is limited by design.
* **Licence.** IMPACT is CC BY-NC-SA 4.0: academic, non-commercial, share-alike.
  This covers the derived feature matrices and the clips embedded in the
  prototype.

## 8. What remains

The human study is built and unrun. `prototype/study.html` implements consent,
practice, three counterbalanced condition blocks, per-block NASA-TLX and a
preference ranking, exporting a CSV that `src/09_evaluation.py` consumes;
`docs/STUDY_PROTOCOL.md` pre-specifies the design and the analysis. Two things
should happen before anyone is recruited: confirm with the instructor whether
institutional review is required, and read §5.1–5.3 honestly. The plan's own
guidance was not to run the study before the offline model works. The model
*ranks* usefully, which is enough for the adaptive and fixed conditions to differ
visibly — the scenario set contains genuine silent, cue and guidance decisions and
a real forecast error — but the effect being tested rests on a weak forecaster,
and that belongs in the write-up whatever the study finds.

## 9. Conclusion

Recovery burden in industrial assembly is partly foreseeable from evidence
available at the moment an anomaly is detected — well enough to rank events, not
well enough to quantify them. Procedural context carries almost all of that
signal; trial-level workload carries none; and pre-onset gaze, which the project
expected to sharpen the forecast, instead sharpens the judgement of when
interrupting is cheap. Embedding the forecast in the Ramnauth utility-versus-cost
framework produces visibly different and defensible behaviour — holding back on
skilled workers who are likely to self-correct — at the price, under our cost
weighting, of missing more high-burden events than a plain threshold would.

## References

- Wen et al. (2026). *IMPACT: a synchronized five-view RGB-D dataset and benchmark
  for multi-granularity human procedural action understanding in industrial
  assembly*, v1.1. CC BY-NC-SA 4.0.
- Ramnauth, Brščić & Scassellati (2026). *To Help or Not to Help?*
