<div align="center">

# Help, Wait, or Stay Silent?

**When a person makes a mistake mid-task, should an AI assistant say something?**

*DS4101 Human-Technology Interaction · Plaksha University · Jatin Sharma, Mohil Ahuja, Vaibhav Dabas*

`5 public datasets` · `63 analysis scripts` · `38 released-model runs` · `19 pre-registered tests (13 pass, 6 fail)` · `no participants recruited`

</div>

---

## The answer in three lines

> **1. Help rarely pays.** A perfect assistant could save at most **18%** of task time (**4%** for experts), and real help removes only **28%** of a mistake still under way.
>
> **2. Today's assistants are taught the opposite.** ProAssist's training data corrects mistakes people fix on their own (**34%**) as often as the ones that needed an instructor (**33%**). Real instructors: **3% vs 78%**. Its benchmark (F1) can't tell good silence from random silence.
>
> **3. We built the fix, and found what still blocks it.** A score that rewards good silence, plus a cheap gate that mutes the assistant when the person will likely fix the mistake themselves. Unneeded interruptions fall from **14.0 → 5.7 per hour**. What's left is *noticing* mistakes at all: on three datasets that turns out to need knowledge of the procedure, not better vision.

---

## How we got here

The plan changed twice. Each time, a result forced the change.

```mermaid
flowchart LR
    A["<b>Phase 1 · Sep–Nov</b><br/>Can we predict who<br/>will struggle?"] -->|"'struggle' label meant<br/>the worker fixed it alone"| B
    B["<b>Phase 2 · Nov 19–26</b><br/>Is help even<br/>worth it?"] -->|"best policy failed<br/>on real-help data"| C
    C["<b>Phase 3 · Nov 27–30</b><br/>What are assistants<br/>taught to do?"] --> D["Score + gate<br/>Detection = procedure"]
    style A fill:#f4f4f4,stroke:#999
    style B fill:#f4f4f4,stroke:#999
    style C fill:#fff6d6,stroke:#c9a400
    style D fill:#e5f4e4,stroke:#2e8b57
```

| Phase | What we found | Why we moved on |
| --- | --- | --- |
| **1 · Forecast** (IMPACT) | We could rank errors at 2.1× chance (AUPRC 0.229 vs 0.107). Waiting for a natural pause delivers 61–65% of help at a pause. | Gaze didn't reveal skill. The "escalated" label turned out to mean the worker **caught and fixed the error themselves**. |
| **2 · Is help worth it?** | Ceiling of 18% of task time; real help removes 28%; a break-even rule for when to speak. | "Wait 2 s, then speak" won every simulation, but sessions where instructors waited ran **8% longer** in real data (p = 0.007). |
| **3 · What are assistants taught?** | Synthetic training data has no selectivity; the benchmark can't see it; our score and gate can, also from video. | Final story. |

---

## The system we propose, and where it breaks

```mermaid
flowchart LR
    V["🎥 Egocentric<br/>video"] --> R["Recognise the action<br/><i>verb 27% · object 44%</i>"]
    R --> D["Is this a mistake?<br/><i>needs the procedure</i>"]
    D -->|flagged| G{"Gate: will the person<br/>fix it alone?<br/><i>AUROC 0.75</i>"}
    G -->|yes| S["🤫 stay silent"]
    G -->|no| T["💬 speak"]
    style D fill:#fbebeb,stroke:#c0392b
    style G fill:#e5f4e4,stroke:#2e8b57
```

**The gate works.** It's a logistic model that sees only what's known when a mistake starts: the action, the object, time in the session, and the number of earlier mistakes. It needs no GPU and wraps any assistant.

**The detector is the bottleneck** (red box). Per hour of HoloAssist work (31.4 mistakes that need help, 24.0 that people fix alone, ~1,100 correct actions):

| Chain (detector at half recall) | Needed help / h | Unneeded / h | Useful share |
| --- | ---: | ---: | ---: |
| Deployable detector | 17.4 | 358 | 5% |
| Deployable detector **+ gate** | 14.4 | 246 | 6% |
| Perfect detector | 31.4 | 24.0 | 57% |
| Perfect detector **+ gate** | 25.3 | 10.8 | **70%** |

The gate cuts unneeded interruptions by 31% while losing 18% of needed help. But about 240 false alarms an hour remain, so this isn't deployable today (`51_end_to_end.py`).

---

## Key results

### When does help pay? (IMPACT, Assembly101, HoloAssist)

| Question | Result | Script |
| --- | --- | --- |
| Most task time a perfect assistant could save | **18.4%** (CI 11–25%); novices 22.3%, experts 4.2%; Assembly101 9.7% | `17`, `21` |
| Is that ceiling the real cost? | An error step takes 1.36–1.43× as long as the same step done cleanly → true cost ≈ 0.8–1.05× the ceiling | `22` |
| How much does a real instructor remove? | **28%** of the remaining mistake (CI 23–33%, n = 2,148) | `27` |
| Break-even interruption cost (help pays only below it) | experts 0.6 s · novices, practised task 1.0 s · novices, new variant 1.7 s. Measured interruption costs are 0.46–5.6 s | `24` |

### What is ProAssist taught? (HoloAssist who-fixed-it labels)

| | Mistake needed the instructor | Person fixed it alone |
| --- | ---: | ---: |
| Real instructors correct | **78%** | **3%** |
| ProAssist training data corrects | 33% | 34% |
| Released ProAssist model speaks | 54% | 52% |

- Synthetic corrections on self-fixed mistakes are **clairvoyant**: 53% arrive within 0.5 s of the mistake starting (median 0.34 s), which is impossible live. For real instructors it's 9–12%. (`36`)
- The benchmark is blind to this. Muting the model exactly on self-fixed mistakes costs as much F1 as muting the same number at random: 0.544 vs 0.546. (`37`, `38`)

### A score that sees good silence, and a gate

```
SAS = P(speak | instructor-fixed) − P(speak | self-fixed)      window = mistake start → end + 3 s
```

Always talking and never talking both score 0; a perfectly selective assistant scores 1. Results are the mean of 38 released runs (`40`, onset-only gate `CAUSAL=1`):

| Behaviour | Benchmark F1 | SAS |
| --- | ---: | ---: |
| Released models | 0.514 | 0.01 |
| Random muting, same count | 0.503 | 0.01 |
| **Our gate** | 0.502 | **0.28** |
| Our gate, actions recognised from video | — | 0.20 |
| Gate with true labels | 0.497 | 0.59 |
| Real instructors (any speech) | — | 0.67 |

The gate beats random muting in **38/38** runs (main run +0.19, CI 0.12–0.27). It holds with 20% / 40% of labels scrambled (0.18 / 0.17), across windows (0.26–0.29) and thresholds, and on unseen tasks once the person's history is added. One threshold sets the trade-off: at 0.5 it keeps 88% of help and cuts intrusion from 59% to 24%. Random muting stays on the diagonal at every threshold (`50`, figure `results/figures/tradeoff_curve.png`).

### Why can't assistants notice mistakes? Procedure beats vision on 3 datasets

Task: tell a mistake from a matched correct action, on unseen sessions, people or videos.

| Dataset | Video only | Procedure (task, step, previous step, …), no video | Gap | Script |
| --- | ---: | ---: | ---: | --- |
| HoloAssist (daily tasks) | 0.60 | **0.77** | +0.19 | `47` (HPC) |
| IMPACT (industrial assembly) | 0.54 | **0.69** | +0.16 | `48` |
| EgoPER (cooking) | 0.63 | **0.84** | +0.22 | `49` |

Video helps mostly by recognising *which* action is happening, not by seeing that it's wrong.

### Fixing the training data and the benchmark (`46`)

- Deleting synthetic corrections in windows where the person fixed the mistake alone removes **1.5%** of 294,125 turns. That raises data selectivity from −0.01 to 0.32 (real instructors 0.75). The turn mask is in `results/tables/data_fix_turn_mask.csv.gz`.
- If the benchmark's reference also stays silent there (~4% of its speech), good silence finally ranks first. F1: gate with true labels 0.508 > released 0.500 > random 0.490.

---

## Scorecard: 19 tests, pass bars written before running

| ✅ Passed (13) | ❌ Failed (6) |
| --- | --- |
| Gate beats random muting, 38/38 runs | "Wait 2 s" holds on real help: sessions ran 8% *longer* |
| Person history isn't just instructor style (+0.07 AUROC) | Video of an error ranks its cost (0.13 < 0.15 bar) |
| Video can replace human action labels (0.613 vs 0.615) | Video adds to the labels (+0.018, CI includes 0) |
| Video recognises the action (verb 27% vs 14% majority) | The first second of the mistake helps (−0.004) |
| Gate on video-recognised actions, 38/38 | Benchmark fix that removes corrections only (4/38) |
| Mistake detection above chance (0.58) | Deployable detection, ≤ 3 false alarms per mistake (≈ 5) |
| Motion over time helps detection (+0.02) | |
| Procedure beats video, HoloAssist (+0.19) | |
| … replicates on IMPACT (+0.16) | |
| … replicates on EgoPER (+0.22) | |
| Gate beats random at every threshold 0.1–0.9 | |
| Main run CI > 0 at thresholds 0.3 / 0.5 / 0.7 | |
| Gate works inside the full chain (−31% unneeded, −18% needed) | |

### What we withdrew after stricter tests

- **"Wait 2 s before helping."** Won in simulation, lost on 659 real sessions (`28`).
- **"The models inherited the habit from the data."** The models barely detect mistakes (AUROC 0.60), so inheritance can't be shown (`36`).
- **"Instructors noticed self-fixed mistakes and chose silence."** Reversed by a duration-matched placebo (`39`).
- **Three leaks or overstatements, fixed:**
  - The gate used mistake duration, which is only known at the end (0.278 → 0.283).
  - Detection used session length (0.766 → 0.760).
  - We called pooled unseen-task AUROCs "conservative". They aren't: per-fold means are 0.01–0.03 lower, and those are the numbers quoted now (`52`).

### Limits

- No user study, so trust and annoyance are unmeasured.
- Help efficacy comes from observational data.
- "Instructor-fixed" is defined by the instructor speaking, so it is partly circular.
- HoloAssist is the only public dataset recording who fixed each mistake. EgoPER tests detection, but it has no helper.
- In seconds, the gate is no better than random muting. Its value is *who* gets interrupted, not time saved (`41`).

---

## Repository

```
src/            numbered pipeline, run in order from this folder (paths in config.py)
  00–16         Phase 1: recovery forecast, gaze, policy, deferral (IMPACT)
  17–28         Phase 2: ceiling, cost validation, efficacy, break-even, policy tests
  29            video perception test (failed its bar)
  30–43         Phase 3: ProAssist audit, critique tests, silence gate, matched placebo,
                self-fix-aware score, impact, history test
  44–48         video self-fix test, end-to-end video pipeline, data + benchmark fix,
                mistake detection (HoloAssist, IMPACT)
  49–52         EgoPER replication, threshold trade-off, full chain, per-fold AUROC fix
tools/          sas_score.py (score any assistant) · selffix_gate.py (the gate) · tests
hpc/            Slurm jobs: frozen CLIP + MViT features for 14,174 HoloAssist clips, temporal detector
presentation/   final/ = endterm deck (build.py builds index.html from results/tables; verify.py checks ~80 numbers)
results/        tables/ (csv) and figures/ behind every number
prototype/      browser replay interface and an unused study instrument (the study was never run)
docs/ report/ notebooks/   data audit, study protocol, September report, early EDA
```

### Running

Python 3.12 with `pandas numpy scikit-learn xgboost scipy statsmodels matplotlib pyarrow`. Run from this folder:

```bash
python src/holoassist_parse.py
python src/30_proassist_audit.py
CAUSAL=1 python src/37_silence_gate.py 20        # gate over all 38 runs (set NPROC)
CAUSAL=1 python src/40_selfaware_metric.py       # SAS table
python src/50_tradeoff.py                        # threshold curve
python tools/sas_score.py --help                 # score your own assistant
```

Validation always holds out whole people (IMPACT), sessions, tasks or videos. Confidence intervals resample people or videos, never single errors.

### Data (not included)

Download each dataset from its source into `data/` as set in `src/config.py`. Derived per-item tables in `results/tables/` keep the source licence and credit the dataset authors.

| Dataset | Used for | Licence |
| --- | --- | --- |
| [IMPACT v1.1](https://huggingface.co/datasets/KratosWen/IMPACT) (Wen et al. 2026) | Unassisted error cost, gaze, detection replication | CC BY-NC-SA 4.0 |
| [HoloAssist](https://holoassist.github.io/) (Wang et al., ICCV 2023) | Real instructor help, who-fixed-it labels, video | CDLA-Permissive 2.0 |
| [ProAssist](https://huggingface.co/datasets/594zyc/ProAssist-Dataset) (Zhang et al., EMNLP 2025) | Synthetic dialogues; released model outputs `594zyc/ProAssist-Model-L4096-I{1,5,10}` | as released |
| [Assembly101](https://assembly-101.github.io/) (Sener et al., CVPR 2022) | Ceiling replication | CC BY-NC 4.0 |
| EgoPER (Lee et al., CVPR 2024) | Detection replication (by request) | research use, by request |

Closest prior work: FLUID (Zhao et al., arXiv 2611.26491) reports that only 5% of ProAssist's interventions match a needed one, vs 83% for humans. It does not study training data, self-fixed mistakes or outcomes.
