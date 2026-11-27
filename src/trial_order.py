"""Recover the true chronological order of each participant's trials.

Trial ids encode task, variant and an index (e.g. `_Disassembly_A_002`), but a
participant's Disassembly and Reassembly runs were interleaved, so the id order
is not the session order. The Tobii TSV header carries `Recording date` and
`Recording start time` for each trial, which gives the real running order.

This matters for two plan requirements that are explicitly backward-looking:
`prior_trial_tlx_*` (the most recently completed trial) and the participant-skill
term s_h (history over prior trials only).

Output: data/processed/trial_order.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import EYE_EGO, PROCESSED

HEADER_COLS = ["Recording name", "Recording date", "Recording start time",
               "Recording duration"]


def read_recording_header(execution_id: str) -> dict:
    f = EYE_EGO / f"{execution_id}_ego_eye_tracking.tsv"
    row = pd.read_csv(f, sep="\t", usecols=HEADER_COLS, nrows=1).iloc[0]
    return {
        "recording_name": row["Recording name"],
        "recording_date": str(row["Recording date"]).strip(),
        "recording_start": str(row["Recording start time"]).strip(),
        "recording_duration_s": float(row["Recording duration"]) / 1000.0,
    }


def build() -> pd.DataFrame:
    trials = pd.read_csv(PROCESSED / "trials.csv")
    recs = []
    for ex in trials.execution_id:
        try:
            recs.append({"execution_id": ex, **read_recording_header(ex)})
        except Exception as exc:                       # noqa: BLE001
            print(f"{ex}: header unreadable ({exc})")
            recs.append({"execution_id": ex, "recording_name": None,
                         "recording_date": None, "recording_start": None,
                         "recording_duration_s": float("nan")})
    df = trials.merge(pd.DataFrame(recs), on="execution_id", how="left")
    df["session_ts"] = pd.to_datetime(
        df.recording_date.fillna("") + " " + df.recording_start.fillna(""),
        format="%m/%d/%Y %H:%M:%S.%f", errors="coerce")
    # Fall back to the id ordering wherever a header could not be parsed
    fallback = df.trial_index.astype(float) + df.task.eq("Reassembly").astype(float) * 0.5
    df["session_rank"] = (df.groupby("participant_id")["session_ts"]
                          .rank(method="first"))
    df["session_rank"] = df["session_rank"].fillna(
        fallback.groupby(df.participant_id).rank(method="first"))
    df["session_rank"] = df.groupby("participant_id")["session_rank"].rank(method="first").astype(int)
    return df.sort_values(["participant_id", "session_rank"]).reset_index(drop=True)


if __name__ == "__main__":
    df = build()
    df.to_csv(PROCESSED / "trial_order.csv", index=False)
    n_ts = df.session_ts.notna().sum()
    print(f"trials with a parsed session timestamp: {n_ts} / {len(df)}")
    agree = (df.groupby("participant_id")
             .apply(lambda g: (g.session_rank.values ==
                               g.sort_values(["task", "trial_index"]).session_rank.values).all(),
                    include_groups=False))
    print(f"participants whose session order equals the id order: {agree.sum()} / {len(agree)}")
    print("\nexample participant ordering:")
    ex = df[df.participant_id == df.participant_id.iloc[0]]
    print(ex[["session_rank", "execution_id", "recording_start",
              "duration_s"]].to_string(index=False))
    print(f"\nwrote {PROCESSED/'trial_order.csv'}")
