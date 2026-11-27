"""Phase 5.2-5.3 - generate the replay scenarios and cut their video clips.

Selects 6-10 anomaly events from the LOSO out-of-fold decisions in
`results/tables/policy_decisions.csv`, covering low, medium and high predicted
burden plus at least one error case where the forecast was wrong, cuts a clip
around each event from the IMPACT ego video, and writes one scenario JSON per
clip. Every number shown by the prototype (U, C, s_h, NB, T, action) is copied
from the real decision row - nothing is invented for the demo.

Cue wording is chosen from the anomaly types annotated at onset, so the guidance
text matches what actually went wrong.

Outputs
    prototype/scenarios/scenario_*.json, index.json
    prototype/videos/*.mp4
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import (TABLES, PROTOTYPE, PROCESSED, RAW, SAMPLE_ROOT,
                    SYSTEM_SKILL_DEFAULT)
from psr_steps import load_step_table

SCEN_DIR = PROTOTYPE / "scenarios"
VID_DIR = PROTOTYPE / "videos"
LEAD_S, TAIL_S = 12.0, 10.0        # clip window around the anomaly onset
CLASS_NAMES = {0: "Low", 1: "Medium", 2: "High"}

VIDEO_DIRS = [
    RAW / "impact_videos" / "IMPACT-v1.1" / "videos" / "ego",
    SAMPLE_ROOT / "sample" / "videos" / "ego",
]

CUE_BY_TYPE = {
    "error_wrong_tool": "Check the tool — the step calls for a different driver.",
    "error_wrong_part": "Check the component — this may be the wrong part.",
    "error_spatial": "Check component orientation and seating.",
    "error_temporal": "Verify the order — this step may be out of sequence.",
    "error_handling": "Re-seat your grip before continuing.",
    "error_procedural": "Verify the next step against the procedure.",
}
GENERIC_CUE = "Check the current step."
FIXED_CUE = "Anomaly detected — check the current step."


def find_video(execution_id: str) -> Path | None:
    for d in VIDEO_DIRS:
        p = d / f"{execution_id}_ego.mp4"
        if p.is_file():
            return p
    return None


def cue_for(types: str, action: str) -> str:
    ts = [t for t in str(types).split("|") if t]
    if not ts:
        return GENERIC_CUE
    text = CUE_BY_TYPE.get(ts[0], GENERIC_CUE)
    if action == "cue":                    # subtle hint: shorter, less directive
        return text.split(" — ")[0].rstrip(".") + "."
    return text


def reason_for(r: pd.Series) -> str:
    u = "high" if r.U >= 0.66 else ("moderate" if r.U >= 0.33 else "low")
    c = "high" if r.C >= 0.6 else ("moderate" if r.C >= 0.4 else "low")
    s = "experienced" if r.s_h >= 0.6 else ("developing" if r.s_h >= 0.35 else "struggling")
    if r.action == "silent":
        return (f"{u.capitalize()} predicted burden, but interruption cost is {c} "
                f"and the worker is {s} — net benefit is negative, so holding back.")
    if r.action == "cue":
        return (f"{u.capitalize()} predicted burden against {c} interruption cost "
                f"for a {s} worker — marginal net benefit, so a brief hint only.")
    return (f"{u.capitalize()} predicted burden against {c} interruption cost for a "
            f"{s} worker — net benefit clears the threshold, so explicit guidance.")


def pick_events(dec: pd.DataFrame, per_action: int = 3) -> pd.DataFrame:
    """Step 5.3: cover all three policy actions, plus a forecast error case.

    Stratifying by the action the policy took (rather than by predicted-burden
    band alone) guarantees the study sees silent, cue and guidance. Within each
    action we take exemplars around the *median* forecast error, so the demo and
    the study stimuli show the model at its typical accuracy, not its best.
    """
    dec = dec[dec.execution_id.map(lambda e: find_video(e) is not None)].copy()
    if dec.empty:
        return dec
    dec["band"] = np.where(dec.U >= 0.66, "high",
                           np.where(dec.U >= 0.33, "medium", "low"))
    dec["abs_error"] = (dec.y_true - dec.y_pred).abs()
    dec = dec[dec.onset_s >= LEAD_S]          # room for the clip lead-in

    picked = []
    for action in ("silent", "cue", "guidance"):
        sub = dec[dec.action == action].copy()
        if sub.empty:
            print(f"  note: no events with action={action}")
            continue
        sub = (sub.sort_values("abs_error").drop_duplicates("execution_id")
               .sort_values("abs_error").reset_index(drop=True))
        qs = np.linspace(0.35, 0.65, per_action)
        idx = sorted({int(round(q * (len(sub) - 1))) for q in qs})
        picked.append(sub.iloc[idx])
    out = pd.concat(picked) if picked else dec.head(0)

    # at least one error case: predicted Low but actually High, or the reverse
    err = dec[((dec.U < 0.33) & (dec.true_class == 2)) |
              ((dec.U >= 0.66) & (dec.true_class == 0))]
    if len(err):
        err = err.nlargest(1, "abs_error")
        out = pd.concat([out, err])
    out = out.drop_duplicates("event_id").copy()
    out["is_error_case"] = out.event_id.isin(err.event_id if len(err) else [])
    return out.sort_values(["action", "U"])


def cut_clip(src: Path, dst: Path, start: float, dur: float) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src),
           "-t", f"{dur:.3f}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "26", "-vf", "scale=960:-2", "-an", "-movflags", "+faststart",
           str(dst)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        print(f"  ffmpeg failed: {r.stderr.decode()[:200]}")
        return False
    return dst.is_file()


def main() -> None:
    dec_path = TABLES / "policy_decisions.csv"
    if not dec_path.is_file():
        raise SystemExit("run src/08_policy.py first")
    dec = pd.read_csv(dec_path)
    events = pd.read_csv(PROCESSED / "anomaly_events.csv")
    dec = dec.merge(events[["execution_id", "onset_s", "onset_anomaly_types",
                            "recovery_end_s", "has_annotated_recovery"]],
                    on=["execution_id", "onset_s"], how="left")
    steps = load_step_table()

    chosen = pick_events(dec)
    if chosen.empty:
        raise SystemExit(
            "no scenario candidates have an ego video available.\n"
            "Extract the ego video bundle into data/raw/impact_videos/ "
            "(or keep the sample bundle) and re-run.")

    SCEN_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(SCEN_DIR.glob("*.json")) + list(VID_DIR.glob("*.mp4")):
        old.unlink()

    written = []
    for i, (_, r) in enumerate(chosen.iterrows(), 1):
        src = find_video(r.execution_id)
        start = max(0.0, r.onset_s - LEAD_S)
        end_ref = r.recovery_end_s if np.isfinite(r.get("recovery_end_s", np.nan)) else r.onset_s
        dur = max(LEAD_S + 6.0, (end_ref - start) + TAIL_S)
        name = f"scenario_{i:02d}"
        clip = VID_DIR / f"{name}.mp4"
        print(f"[{i}/{len(chosen)}] {r.event_id}  U={r.U:.2f} action={r.action} "
              f"-> {clip.name}")
        if not cut_clip(src, clip, start, dur):
            continue

        st = steps[(steps.execution_id == r.execution_id) &
                   (steps.time_s <= r.onset_s)]
        step_desc = st.sort_values("time_s").iloc[-1].step_description if len(st) else "—"

        scenario = {
            "scenario_id": name,
            "title": (f"{name.replace('_', ' ').title()} — "
                      f"{CLASS_NAMES[int(r.true_class)]} burden, {r.action}"),
            "video_path": f"videos/{clip.name}",
            "clip_start_in_trial_s": round(start, 3),
            "clip_duration_s": round(dur, 3),
            "execution_id": r.execution_id,
            "participant_id": r.participant_id,
            "first_step": step_desc,
            "fixed_cue_text": FIXED_CUE,
            "caption": (f"{r.execution_id} · participant {r.participant_id} · "
                        f"anomaly at {r.onset_s:.1f}s into the trial · "
                        f"held-out fold (the model never saw this participant)"),
            "anomaly_events": [{
                "clip_time_s": round(r.onset_s - start, 3),
                "trial_time_s": round(float(r.onset_s), 3),
                "anomaly_types": r.get("onset_anomaly_types") or "",
                "step": step_desc,
                "y_true": round(float(r.y_true), 3),
                "y_pred": round(float(r.y_pred), 3),
                "true_class": CLASS_NAMES[int(r.true_class)],
                "U": round(float(r.U), 4),
                "C": round(float(r.C), 4),
                "s_h": round(float(r.s_h), 4),
                "s_r": round(float(r.s_r), 4),
                "NB": round(float(r.NB), 4),
                "threshold_T": round(float(r.threshold_T), 4),
                "action": r.action,
                "action_fixed": r.action_fixed,
                "cue_text": cue_for(r.get("onset_anomaly_types") or "", r.action),
                "reason": reason_for(r),
                "is_error_case": bool(r.is_error_case),
            }],
        }
        (SCEN_DIR / f"{name}.json").write_text(json.dumps(scenario, indent=2))
        written.append(f"{name}.json")

    (SCEN_DIR / "index.json").write_text(json.dumps(
        {"generated_from": "results/tables/policy_decisions.csv",
         "s_r": SYSTEM_SKILL_DEFAULT, "scenarios": written}, indent=2))

    print(f"\nwrote {len(written)} scenarios to {SCEN_DIR}")
    print(f"clips in {VID_DIR} "
          f"({sum(p.stat().st_size for p in VID_DIR.glob('*.mp4'))/1e6:.1f} MB)")
    print("\nserve the prototype with:")
    print("  cd prototype && python serve.py 8000")


if __name__ == "__main__":
    main()
