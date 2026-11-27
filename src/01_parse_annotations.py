"""Phase 1.1 - parse every AF-S ego annotation into tidy segment/trial tables.

Outputs
    data/processed/trials.csv      one row per execution (112)
    data/processed/segments.csv    one row per annotated segment (both hands)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import AFS_EGO, PROCESSED, ANOMALY_TYPES


def parse_execution(path: Path) -> tuple[dict, list[dict]]:
    d = json.loads(path.read_text())
    vid = d["video_id"]
    execution_id = vid.rsplit("_ego", 1)[0]
    participant_id, task, variant, idx = execution_id.split("_")
    meta = d["meta_data"]
    fps = float(meta["fps"])

    action_names = {a["id"]: a["name"] for a in d["action_labels"]}
    verb_names = {v["id"]: v["name"] for v in d["verbs"]}
    noun_names = {n["id"]: n["name"] for n in d["nouns"]}

    trial = dict(
        execution_id=execution_id, video_id=vid, participant_id=participant_id,
        task=task, variant=variant, trial_index=int(idx), fps=fps,
        num_frames=int(meta["num_frames"]),
        duration_s=int(meta["num_frames"]) / fps,
        width=meta["resolution"]["width"], height=meta["resolution"]["height"],
    )

    segs = []
    for s in d["segments"]:
        at = [ANOMALY_TYPES[i] for i, v in enumerate(s["anomaly_type"]) if v]
        segs.append(dict(
            execution_id=execution_id, participant_id=participant_id,
            task=task, entity=s["entity"], phase=s["phase"],
            start_frame=int(s["start_frame"]), end_frame=int(s["end_frame"]),
            start_s=int(s["start_frame"]) / fps,
            end_s=(int(s["end_frame"]) + 1) / fps,
            action_id=int(s["action_label"]),
            action_name=action_names.get(int(s["action_label"]), "null"),
            verb=verb_names.get(int(s["verb"])), noun=noun_names.get(int(s["noun"])),
            is_null=int(s["action_label"]) == 0,
            anomaly_types="|".join(at), n_anomaly_types=len(at),
        ))
    return trial, segs


def main() -> None:
    files = sorted(AFS_EGO.glob("*.json"))
    if not files:
        raise SystemExit(f"no annotations under {AFS_EGO}")
    trials, segments = [], []
    for f in files:
        t, s = parse_execution(f)
        trials.append(t)
        segments.extend(s)

    trials_df = pd.DataFrame(trials).sort_values(["participant_id", "execution_id"])
    seg_df = (pd.DataFrame(segments)
              .sort_values(["execution_id", "entity", "start_frame"])
              .reset_index(drop=True))

    trials_df.to_csv(PROCESSED / "trials.csv", index=False)
    seg_df.to_csv(PROCESSED / "segments.csv", index=False)

    print(f"executions          : {len(trials_df)}")
    print(f"participants        : {trials_df.participant_id.nunique()}")
    print(f"total video hours   : {trials_df.duration_s.sum()/3600:.2f}")
    print(f"segments            : {len(seg_df)}")
    print("\nsegments by phase:")
    print(seg_df.phase.value_counts().to_string())
    print("\nsegments by entity:")
    print(seg_df.entity.value_counts().to_string())
    print("\ntrials per participant:")
    print(trials_df.participant_id.value_counts().sort_index().to_string())
    print("\nanomaly-type frequency (segment level, multi-label):")
    counts = (seg_df.loc[seg_df.phase == "anomaly", "anomaly_types"]
              .str.split("|").explode().value_counts())
    print(counts.to_string())
    print(f"\nwrote {PROCESSED/'trials.csv'} and {PROCESSED/'segments.csv'}")


if __name__ == "__main__":
    main()
