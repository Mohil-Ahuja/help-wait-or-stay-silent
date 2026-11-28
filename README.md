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
presentation/  endterm deck source (build.py) and the session-replay demo page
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
