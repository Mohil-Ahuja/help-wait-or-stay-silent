# Help, Wait, or Stay Silent?

**When should an AI assistant speak up during an assembly mistake?**
Course project for DS4101 Human-Technology Interaction, Plaksha University.
Team: Jatin Sharma, Mohil Ahuja, Vaibhav Dabas.

This is an offline study on public egocentric assembly data. No participants were recruited.

## Findings

| Finding | Number | Script |
| --- | --- | --- |
| Most task time a *perfect* assistant could save (IMPACT) | 18.4% (CI 11–25%); experts 4.2% | `17_headroom.py` |
| Same ceiling on Assembly101 | 9.7% (CI 7.9–11.5%) | `21_assembly101.py` |
| Error cost validated against clean runs of the same step | true cost ≈ 0.8–1.05× the estimate | `22_counterfactual_cost.py` |
| Share of a mistake's remaining time removed by a real instructor (HoloAssist) | 28% (CI 23–33%) | `27_holoassist_efficacy.py` |
| Break-even: speaking on every error pays only if one interruption costs less than efficacy × mean saving | experts 0.6 s, novices on a new variant 1.7 s; measured interruptions cost 0.46–5.6 s | `24_breakeven_rule.py` |
| Real instructors correct mistakes the instructor had to fix vs mistakes the person fixed alone | 78% vs 3% | `30_proassist_audit.py` |
| ProAssist's synthetic training dialogues, same comparison | 33% vs 34% (gap −0.01, CI −0.03 to 0.01) | `30`, `31`, `32` |
| Synthetic corrections on self-fixed mistakes within 0.5 s of onset | 53% (real instructors 9–12%) | `36_critique_tests.py` |
| Who will fix a mistake, predicted from the action alone | AUROC 0.72 unseen sessions, 0.64 unseen tasks | `35_selffix_learnability.py` |
| ProAssist benchmark F1: released model / muted on self-fixed mistakes / muted at random | 0.566 / 0.544 / 0.546 | `37_silence_gate.py`, `38_benchmark_shares.py` |
| Self-fix-aware score, P(speak \| instructor-fixed) − P(speak \| self-fixed), mean of 38 runs: released / random silencing / our gate (onset-only, `CAUSAL=1`) | 0.01 / 0.01 / 0.28, gate beats random in 38/38 runs; real instructors 0.67. Without 'drop' the gate scores 0.16 (31/38); on unseen tasks 0.19; on unseen tasks without drop 0.01 | `40_selfaware_metric.py` |
| Who will fix a mistake on an unseen task type, without 'drop': action labels / + the person's history in the session; same on sessions where the instructor both helped and let mistakes go | AUROC 0.64 / 0.79; 0.64 / 0.71 (gain +0.07, CI 0.05–0.10). Pooled leave-task-out AUROC is conservative: a no-skill model scores 0.39 | `43_history_test.py` |
| Video instead of human action labels (frozen CLIP + MViT, 2 s before the mistake), unseen tasks, no drop | self-fix AUROC 0.626 vs labels 0.633 (P1 pass); video + labels +0.018 (CI −0.003–0.040, P2 fail); first second adds nothing (P3 fail) | `44` |
| End to end from video: detection / recognition / gate | mistake vs correct AUROC 0.58 (13 false alarms per real mistake); verb 27% (majority 14%), object 44% (11%); gate on recognised labels SAS 0.195 (human labels 0.283), beats random 38/38, main +0.13 (CI 0.05–0.20) | `45`, `40` with `PEXT` |
| Fix the training data: remove synthetic corrections on self-fixed mistakes (true labels / onset gate) | 1.5% of turns (25% of corrections) removed; data selectivity −0.01 → 0.32 (gate 0.17); corrections on self-fixed 34% → 1.2%; instructor-fixed stays 33% (real 78%); 31% of removed turns have a user reply within 5 s | `46` |
| Fix the test reference: does the benchmark then reward selectivity? | corrections-only fix: gate beats random 4/38 (B1 FAIL, ~10 reference turns change per run); all reference speech in self-fixed windows removed: gate beats random 38/38 (+0.013 F1), oracle gate becomes best (0.508 vs released 0.500) | `46` |
| Why can't anyone detect mistakes? mistake vs matched correct action, unseen sessions | frozen video 0.58; temporal video model 0.60 (+0.02, CI 0.01–0.03); procedural context with perfect action labels, no video 0.77 (+0.19 over video); context with video-recognised actions 0.66, + temporal video 0.67; best deployable still ≈ 9.5 false alarms per real mistake | `47` (HPC) |
| Replication on IMPACT (no one helped; 13 people, leave-one-person-out): erroneous vs matched correct action segments | video (MViT, first 1 s) 0.535; procedural context with annotated actions 0.693 (+0.16, CI 0.13–0.20); both 0.690. Context beats video for every error type (spatial 0.89 vs 0.55, handling 0.82 vs 0.56). HoloAssist leak check: dropping relative position 0.766 → 0.760 | `48` |
| Score with the window ending 1 s / 3 s / 5 s after a mistake; gate threshold 0.3 / 0.5 / 0.7 | gate 0.26 / 0.28 / 0.29; 0.23 / 0.28 / 0.23; released ≈ 0 throughout; gate beats random in 38/38 runs in every setting | `40` with `POST`, `TAU` |
| Gate with 20% / 40% of action labels scrambled | 0.18 / 0.17 (beats random in 38/38, 37/38 runs) | `40` with `NOISE=0.2/0.4` |
| Unneeded interruptions per hour (model speaks on a self-fixed mistake): released / random silencing of as many mistakes / our gate | 14.0 / 9.2 / 5.7 (fewer than random in 38/38 runs); in net seconds the gate is no better than random silencing, and every version loses time once an interruption costs ≥ 1 s (saving per spoken mistake 0.44 s) | `41_gate_impact.py` |

Gate numbers use the onset-only predictor (`CAUSAL=1` in `37_silence_gate.py`): the first version also used the mistake's duration, which is only known once it ends. Removing it changed the score from 0.278 to 0.283.

**Negative results, reported as such.**
- Person history, gaze, pupil and a direct "worth an interruption" detector did not improve on a procedural forecast (`18`, `25`).
- "Wait 2 s, then speak" won in simulation but failed a real-data test on 659 HoloAssist sessions (`23`, `26`, `28`).
- Generic video features of an error's first second reached rank correlation 0.13, below a 0.15 bar set before running (`29`).
- The released ProAssist models barely detect mistakes (AUROC 0.60), so we make no claim about what they learned from their data (`36`).
- With a duration-matched placebo, there is no evidence that instructors noticed the mistakes they left alone (`39`).

## Data (not included)

Download each dataset from its source and place it under `data/` as set in `src/config.py`. Some files in `results/tables/` list derived values per error or per mistake; those derived from IMPACT are shared under CC BY-NC-SA 4.0 and those from HoloAssist under CDLA-Permissive 2.0, with credit to the dataset authors above.

| Dataset | Use here | Licence |
| --- | --- | --- |
| [IMPACT v1.1](https://huggingface.co/datasets/KratosWen/IMPACT) (Wen et al. 2026) | Natural cost of unassisted errors, gaze, video features | CC BY-NC-SA 4.0 |
| [Assembly101](https://assembly-101.github.io/) (Sener et al. 2022) | Replication | CC BY-NC 4.0 |
| [HoloAssist](https://holoassist.github.io/) (Wang et al. 2023) | Real instructor help, who-fixed-it labels | CDLA-Permissive 2.0 |
| [ProAssist](https://huggingface.co/datasets/594zyc/ProAssist-Dataset) (Zhang et al., EMNLP 2025) | Synthetic training dialogues; released model outputs from `594zyc/ProAssist-Model-L4096-I{1,5,10}` | as released |

## Layout

```
src/         numbered pipeline (run in order from this folder); config.py holds paths
  00–09      original plan: recovery-burden forecast (September)
  10–16      escalation forecast, gaze, policy, deferral
  17–28      ceiling, cost validation, measured efficacy, break-even, policy tests
  29         video perception test
  30–44      ProAssist audit, released models, learnability, critique tests, silence gate, matched placebo, self-fix-aware score, impact in seconds, demo export, history test, video self-fix test (44, needs hpc/holo_feats.py)
tools/       reusable: sas_score.py (score any assistant), selffix_gate.py (the gate), tests — see tools/README.md
presentation/  final endterm deck (presentation/final: build.py builds index.html from results/tables; verify.py checks every number on it), older endterm source, session-replay demo
hpc/         Slurm jobs: IMPACT video fine-tune; HoloAssist frozen video features (holo_feats.py)
results/     tables (csv) and figures behind every number
prototype/   browser replay interface and the study instrument (the study was never run)
docs/        data audit, eye-tracking alignment, study protocol, the original plan's README
report/      the September report for the original plan
notebooks/   early EDA
```

## Running

Python 3.12 with `pandas`, `numpy`, `scikit-learn`, `xgboost`, `scipy`, `statsmodels`, `matplotlib`, `pyarrow`.

```
python src/holoassist_parse.py
python src/30_proassist_audit.py
python src/37_silence_gate.py 20     # parallel; set NPROC
```

Validation is always on held-out people (IMPACT), sessions or tasks (HoloAssist). Confidence intervals resample people or videos, never single errors.
