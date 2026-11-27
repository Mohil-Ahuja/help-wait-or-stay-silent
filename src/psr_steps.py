"""Load PSR procedure-step keyframes and map them onto the ego time base.

PSR labels are annotated on the *front* view at 30 fps. All five IMPACT views
cover the same trial window starting at view_start = 0 (verified in
docs/DATA_AUDIT.md), so a front frame index maps to ego frames by the fps ratio.

PSR covers 92 of the 112 executions; the remaining 20 yield NaN step features,
which the tree models handle natively.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import IMPACT_ANN, PROCESSED

PSR_ROOT = IMPACT_ANN / "annotations" / "PSR" / "labels"
AFS_ROOT = IMPACT_ANN / "annotations" / "AF-S" / "annotations"
FRONT_FPS = 30.0

# The four exocentric views agree on duration to the millisecond, and ego agrees
# with them to within ~3 s (frame-count rounding at 24.917 vs 30 fps) for 110 of
# the 112 executions. Two do not: `LE06AS03_Disassembly_A_001` (ego 141.5 s vs
# front 907.1 s) and `LE07UF17_Reassembly_A_001` (778.8 s vs 943.7 s). For those
# the released ego clip covers a different window from the front view, so mapping
# front frames onto ego time by the fps ratio would place steps at the wrong
# moment. They are excluded from the step table and fall back to NaN step
# features, exactly like the 20 executions PSR never covered.
EGO_FRONT_TOLERANCE_S = 5.0


def load_procedure_info() -> pd.DataFrame:
    info = json.loads((PSR_ROOT / "procedure_info_IMPACT.json").read_text())
    return pd.DataFrame(info).set_index("id")


def ego_front_mismatches(tolerance_s: float = EGO_FRONT_TOLERANCE_S) -> set[str]:
    """Executions whose ego clip does not cover the same window as the front view."""
    bad = set()
    for f in sorted((AFS_ROOT / "ego").glob("*.json")):
        execution_id = f.stem.replace("_ego", "")
        front = AFS_ROOT / "front" / f"{execution_id}_front.json"
        if not front.is_file():
            continue
        e = json.loads(f.read_text())["meta_data"]
        fr = json.loads(front.read_text())["meta_data"]
        if abs(e["num_frames"] / e["fps"] - fr["num_frames"] / fr["fps"]) > tolerance_s:
            bad.add(execution_id)
    return bad


def load_step_table() -> pd.DataFrame:
    """One row per (execution, PSR keyframe, step) with ego-frame timing."""
    trials = pd.read_csv(PROCESSED / "trials.csv").set_index("execution_id")
    excluded = ego_front_mismatches()
    rows = []
    for split in ("train", "val", "test"):
        d = PSR_ROOT / split
        if not d.is_dir():
            continue
        for trial_dir in sorted(d.iterdir()):
            csv = trial_dir / "PSR_labels.csv"
            if not csv.is_file():
                continue
            execution_id = trial_dir.name.replace("_front", "")
            if execution_id not in trials.index or execution_id in excluded:
                continue
            ego_fps = float(trials.loc[execution_id, "fps"])
            df = pd.read_csv(csv, header=None,
                             names=["image", "step_id", "step_description"])
            for _, r in df.iterrows():
                front_frame = int(str(r.image).split(".")[0])
                t = front_frame / FRONT_FPS
                rows.append(dict(
                    execution_id=execution_id, psr_split=split,
                    front_frame=front_frame, time_s=t,
                    frame_ego=int(round(t * ego_fps)),
                    step_id=int(r.step_id),
                    step_description=str(r.step_description).strip(),
                ))
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["execution_id", "frame_ego", "time_s",
                                     "step_id", "step_description"])
    # Keyframes shared by several component states collapse to one procedure step
    out = out.sort_values(["execution_id", "frame_ego", "step_id"])
    out["step_ordinal"] = out.groupby("execution_id")["frame_ego"].rank(method="dense").astype(int)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    bad = ego_front_mismatches()
    print(f"ego/front window mismatches: {sorted(bad) if bad else 'none'} "
          f"(excluded from the step table)")
    t = load_step_table()
    t.to_csv(PROCESSED / "psr_steps.csv", index=False)
    print(f"PSR keyframe rows          : {len(t)}")
    print(f"executions with PSR steps  : {t.execution_id.nunique()} / 112")
    print(f"distinct step ordinals/trial: median "
          f"{t.groupby('execution_id').step_ordinal.max().median():.0f}")
    print(t.head(8).to_string(index=False))
