"""Phase 1.2 - build anomaly episodes and the recovery-burden target.

An *anomaly episode* is a maximal run of frames in which either hand is
annotated `anomaly` (runs separated by <= EPISODE_MERGE_GAP_FRAMES are merged,
mirroring the contiguous-run merge used by the released ATR manifests).

The episode's recovery is the first `recovery` run that begins at or after the
episode ends, within RECOVERY_ATTACH_MAX_GAP_S, and before the next episode's
onset. Episodes with no such run are treated as self-corrected: the burden is
the anomaly interval itself.

    recovery_duration      = recovery_end - anomaly_onset          [seconds]
    recovery_actions_count = distinct non-null action segments overlapping it
    recovery_steps_involved= distinct PSR procedure steps touched

Output: data/processed/anomaly_events.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import (PROCESSED, EPISODE_MERGE_GAP_FRAMES,
                    RECOVERY_ATTACH_MAX_GAP_S, ANOMALY_TYPES)
from psr_steps import load_step_table


def _runs(mask: np.ndarray, merge_gap: int = 0) -> list[tuple[int, int]]:
    """Maximal True runs of `mask` as inclusive [start, end] frame pairs."""
    if not mask.any():
        return []
    idx = np.flatnonzero(mask)
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    if merge_gap > 0:                       # merge runs separated by a small gap
        ms, me = [starts[0]], [ends[0]]
        for s, e in zip(starts[1:], ends[1:]):
            if s - me[-1] - 1 <= merge_gap:
                me[-1] = e
            else:
                ms.append(s); me.append(e)
        starts, ends = np.array(ms), np.array(me)
    return list(zip(starts.tolist(), ends.tolist()))


def build_events(segments: pd.DataFrame, trials: pd.DataFrame,
                 steps: pd.DataFrame) -> pd.DataFrame:
    events = []
    for ex, trial in trials.set_index("execution_id").iterrows():
        fps, n = trial.fps, int(trial.num_frames)
        seg = segments[segments.execution_id == ex]

        anom = np.zeros(n, bool)
        recov = np.zeros(n, bool)
        for _, s in seg.iterrows():
            sl = slice(int(s.start_frame), int(s.end_frame) + 1)
            if s.phase == "anomaly":
                anom[sl] = True
            elif s.phase == "recovery":
                recov[sl] = True

        episodes = _runs(anom, EPISODE_MERGE_GAP_FRAMES)
        rec_runs = _runs(recov)
        acts = seg[~seg.is_null]
        ex_steps = steps[steps.execution_id == ex].sort_values("frame_ego")

        for i, (a0, a1) in enumerate(episodes):
            nxt = episodes[i + 1][0] if i + 1 < len(episodes) else n
            attached = None
            for r0, r1 in rec_runs:
                if r0 >= a1 and r0 < nxt and (r0 - a1) / fps <= RECOVERY_ATTACH_MAX_GAP_S:
                    attached = (r0, r1)
                    break
            rec_end = attached[1] if attached else a1
            has_rec = attached is not None

            # segments overlapping the burden interval [onset, recovery_end]
            ov = acts[(acts.start_frame <= rec_end) & (acts.end_frame >= a0)]
            in_ep = seg[(seg.start_frame <= a1) & (seg.end_frame >= a0)]
            types = sorted({t for row in in_ep[in_ep.phase == "anomaly"].anomaly_types
                            for t in str(row).split("|") if t})
            n_steps = int(((ex_steps.frame_ego >= a0) &
                           (ex_steps.frame_ego <= rec_end)).sum())

            hands = sorted(in_ep[in_ep.phase == "anomaly"].entity.unique().tolist())

            # What a detector actually knows AT the onset frame: only the anomaly
            # segments covering that frame. The episode-level fields above pool
            # types and hands across the whole episode, which extends past onset,
            # so they are descriptive only and must never be used as features.
            at_onset = seg[(seg.phase == "anomaly") & (seg.start_frame <= a0) &
                           (seg.end_frame >= a0)]
            onset_types = sorted({t for row in at_onset.anomaly_types
                                  for t in str(row).split("|") if t})
            onset_hands = sorted(at_onset.entity.unique().tolist())

            events.append(dict(
                execution_id=ex, participant_id=trial.participant_id,
                task=trial.task, variant=trial.variant,
                trial_index=int(trial.trial_index), fps=fps,
                event_index_in_trial=i,
                onset_frame=a0, anomaly_end_frame=a1, recovery_end_frame=rec_end,
                onset_s=a0 / fps, anomaly_end_s=(a1 + 1) / fps,
                recovery_end_s=(rec_end + 1) / fps,
                anomaly_duration=(a1 + 1 - a0) / fps,
                recovery_duration=(rec_end + 1 - a0) / fps,
                has_annotated_recovery=has_rec,
                recovery_actions_count=int(ov.shape[0]),
                recovery_steps_involved=n_steps,
                anomaly_types="|".join(types), n_anomaly_types=len(types),
                bimanual=len(hands) > 1, hands="|".join(hands),
                onset_anomaly_types="|".join(onset_types),
                onset_n_anomaly_types=len(onset_types),
                onset_bimanual=len(onset_hands) > 1,
                trial_duration_s=trial.duration_s,
                trial_elapsed_frac=(a0 / fps) / trial.duration_s,
            ))
    return pd.DataFrame(events)


def main() -> None:
    segments = pd.read_csv(PROCESSED / "segments.csv")
    trials = pd.read_csv(PROCESSED / "trials.csv")
    steps = load_step_table()

    ev = build_events(segments, trials, steps)
    for t in ANOMALY_TYPES:                       # multi-hot type indicators
        ev[f"type_{t}"] = ev.anomaly_types.str.split("|").apply(lambda x: int(t in x))
        ev[f"onset_type_{t}"] = (ev.onset_anomaly_types.fillna("").str.split("|")
                                 .apply(lambda x: int(t in x)))
    ev = ev.sort_values(["execution_id", "onset_frame"]).reset_index(drop=True)
    ev.to_csv(PROCESSED / "anomaly_events.csv", index=False)

    d = ev.recovery_duration
    print(f"anomaly episodes            : {len(ev)}")
    print(f"executions with >=1 episode : {ev.execution_id.nunique()} / {len(trials)}")
    print(f"participants                : {ev.participant_id.nunique()}")
    print(f"with an annotated recovery  : {ev.has_annotated_recovery.sum()} "
          f"({ev.has_annotated_recovery.mean():.1%})")
    print(f"bimanual episodes           : {ev.bimanual.sum()} ({ev.bimanual.mean():.1%})")
    print(f"\nrecovery_duration (s): mean {d.mean():.2f}  sd {d.std():.2f}  "
          f"min {d.min():.2f}  med {d.median():.2f}  max {d.max():.2f}")
    print(f"tertile cut-points   : {d.quantile([1/3, 2/3]).round(2).tolist()}")
    print("\nepisodes per participant:")
    print(ev.participant_id.value_counts().sort_index().to_string())
    print("\nmedian recovery_duration by anomaly type:")
    for t in ANOMALY_TYPES:
        m = ev[ev[f"type_{t}"] == 1].recovery_duration
        if len(m):
            print(f"  {t:18s} n={len(m):4d}  median {m.median():6.2f}s  mean {m.mean():6.2f}s")
    print(f"\nwrote {PROCESSED/'anomaly_events.csv'}")


if __name__ == "__main__":
    main()
