# Tools: score and fix when a proactive assistant speaks

Two small, reusable pieces that come out of the audit. Both need the parsed HoloAssist annotations
(`data/processed/holo_actions.parquet`, built by `src/holoassist_parse.py`).

## `sas_score.py`: the self-fix-aware score

This scores any streaming assistant on whether it talks to the right people. Give it a CSV with one row per
assistant utterance (`video,t`, where t is seconds into a HoloAssist session):

```
python -I tools/sas_score.py my_model_utterances.csv
```

| Measure | Meaning |
|---|---|
| help | share of mistakes **the instructor had to correct** where the assistant spoke (from the start of the mistake to 3 s after it ends) |
| intrude | share of mistakes **the person fixed alone** where the assistant spoke |
| SAS | help − intrude. Talking always and never talking both score 0. The 95% CI comes from resampling sessions. |

Reference points, all from `test_sas_score.py` or the analysis scripts:

| Speaker | SAS |
|---|---|
| Real HoloAssist instructors, any speech, all 1,393 sessions | **0.67** (0.64–0.69) |
| Real instructors, explicit corrections only | 0.75 |
| Released ProAssist models, 38 runs | ≈ 0.01 (no run's CI excludes 0) |
| ProAssist I5 test run + `selffix_gate.py` (gate trained without those sessions) | 0.35 (0.22–0.46) |

`python -I tools/test_sas_score.py` checks five cases:
- talking always scores 0;
- never talking scores 0;
- an oracle scores about 1;
- random talk scores about 0;
- real instructors land between 0.6 and 0.9.

## `selffix_gate.py`: the gate

When a mistake starts, the gate predicts whether the person will fix it alone. It uses only what is known
at that moment: the action, the object, time into the session and the number of earlier mistakes. If
P(fixes alone) > 0.5, it mutes the assistant until 3 s after the mistake ends.

```python
from selffix_gate import SelfFixGate
g = SelfFixGate.fit()
g.decide("drop", "screw", t_in=120, k_prev=3)   # 'mute'  (P = 0.97)
g.decide("attach", "leg", t_in=300, k_prev=5)   # 'speak' (P = 0.21)
kept = g.filter(utterances_df, detected_mistakes_df)
```

Held-out AUROC is 0.85 on unseen sessions and 0.78 on unseen task types. Without "drop" mistakes it is 0.77.

**Limits:**
- The gate does not detect mistakes; it needs a detector or recogniser upstream. It still beats random
  muting when 20–40% of the action labels are wrong (`src/40_selfaware_metric.py` with `NOISE=0.2/0.4`).
- About half its gain comes from "drop", which people nearly always fix alone.
- It decides *who* to interrupt. It does not save time; see `src/41_gate_impact.py`.
