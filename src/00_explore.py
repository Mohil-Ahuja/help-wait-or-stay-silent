"""Phase 0/1 - one-shot audit of every raw IMPACT asset the project depends on.

Verifies that each bundle is present and well formed, prints the schema facts
recorded in docs/DATA_AUDIT.md, and flags anything that has drifted (missing
trials, unmatched TLX rows, view time bases that disagree, gaze files that failed
to align). Run this first, and again after any re-download.

    python src/00_explore.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import (AFS_EGO, IMPACT_ANN, EYE_EGO, TLX_XLSX, PROCESSED,
                    SAMPLE_ROOT, RAW, ANOMALY_TYPES)

VIDEO_EGO = RAW / "impact_videos" / "IMPACT-v1.1" / "videos" / "ego"
OK, BAD, WARN = "  ok ", " FAIL", " warn"


def check(label: str, ok: bool, detail: str = "", warn_only: bool = False) -> bool:
    tag = OK if ok else (WARN if warn_only else BAD)
    print(f"[{tag}] {label}" + (f"  — {detail}" if detail else ""))
    return ok


def audit_annotations() -> list[Path]:
    print("\n=== annotations ===")
    files = sorted(AFS_EGO.glob("*.json"))
    check("AF-S ego annotations present", len(files) == 112, f"{len(files)} files")
    if not files:
        return files

    fps, phases, ents, parts, nseg = set(), Counter(), Counter(), Counter(), 0
    verbs = nouns = actions = types = 0
    for f in files:
        d = json.loads(f.read_text())
        fps.add(round(d["meta_data"]["fps"], 3))
        parts[d["video_id"].split("_")[0]] += 1
        verbs, nouns = len(d["verbs"]), len(d["nouns"])
        actions, types = len(d["action_labels"]), len(d["anomaly_types"])
        for s in d["segments"]:
            phases[s["phase"]] += 1
            ents[s["entity"]] += 1
            nseg += 1
    check("single ego frame rate", len(fps) == 1, f"fps {sorted(fps)}")
    check("13 participants", len(parts) == 13, f"{len(parts)}")
    check("vocabularies", verbs == 22 and nouns == 19 and actions == 138 and types == 6,
          f"{verbs} verbs, {nouns} nouns, {actions} actions, {types} anomaly types")
    check("phase labels complete", set(phases) <= {"normal", "anomaly", "recovery"},
          ", ".join(f"{k}={v}" for k, v in phases.items()))
    print(f"       {nseg} segments  ({dict(ents)})")

    # Views must share one time base for the front-view PSR labels to be usable
    # on the ego timeline. The four exocentric views agree exactly; ego differs
    # by a fraction of a second from frame-count rounding (24.917 vs 30 fps).
    exo_spread, ego_gap = [], []
    for f in files:
        ex = f.stem.replace("_ego", "")
        durs = {}
        for v in ("ego", "front", "left", "right", "top"):
            p = IMPACT_ANN / "annotations" / "AF-S" / "annotations" / v / f"{ex}_{v}.json"
            if p.is_file():
                m = json.loads(p.read_text())["meta_data"]
                durs[v] = m["num_frames"] / m["fps"]
        exo = [durs[v] for v in ("front", "left", "right", "top") if v in durs]
        if exo:
            exo_spread.append(max(exo) - min(exo))
            if "ego" in durs:
                ego_gap.append((abs(durs["ego"] - durs["front"]), ex))
    check("exocentric views share a time base", max(exo_spread) < 1e-6,
          f"max spread {max(exo_spread):.6f} s")
    from psr_steps import EGO_FRONT_TOLERANCE_S
    bad = [e for g, e in ego_gap if g > EGO_FRONT_TOLERANCE_S]
    check("ego window matches the front view", not bad,
          f"{len(bad)} mismatched ({', '.join(bad)}) — excluded from PSR step "
          f"mapping" if bad else
          f"max gap {max(g for g, _ in ego_gap):.2f} s (frame-count rounding)",
          warn_only=True)
    return files


def audit_psr() -> None:
    print("\n=== PSR procedure steps ===")
    root = IMPACT_ANN / "annotations" / "PSR" / "labels"
    check("PSR labels present", root.is_dir(), str(root))
    if not root.is_dir():
        return
    n = sum(1 for split in ("train", "val", "test")
            for d in (root / split).iterdir() if (d / "PSR_labels.csv").is_file())
    check("PSR covers a subset of executions", n > 0,
          f"{n}/112 executions — the remaining {112-n} yield NaN step features",
          warn_only=n < 112)
    info = json.loads((root / "procedure_info_IMPACT.json").read_text())
    check("procedure graph present", len(info) > 0, f"{len(info)} procedure states")


def audit_tlx() -> None:
    print("\n=== NASA-TLX ===")
    if not check("TLX workbook present", TLX_XLSX.is_file(), str(TLX_XLSX)):
        return
    from tlx import load_tlx, validate_performance_orientation
    t = load_tlx()
    check("one row per execution", len(t) == 112, f"{len(t)} rows")
    trials = PROCESSED / "trials.csv"
    if trials.is_file():
        ids = set(pd.read_csv(trials).execution_id)
        check("every TLX row matches an execution", set(t.execution_id) == ids,
              f"{len(set(t.execution_id) & ids)}/112 matched")
    corr = validate_performance_orientation(t)
    neg = [k for k, v in corr.items() if v < 0]
    check("Performance is the only reverse-oriented subscale", neg == ["performance"],
          ", ".join(f"{k}={v:.2f}" for k, v in corr.items()))


def audit_eye() -> None:
    print("\n=== eye tracking ===")
    tsv = sorted(EYE_EGO.glob("*.tsv"))
    check("112 ego eye-tracking traces", len(tsv) == 112, f"{len(tsv)} files")
    align = PROCESSED / "et_alignment.csv"
    if not check("alignment computed", align.is_file(),
                 "run: python src/02_parse_eyetracking.py --align", warn_only=True):
        return
    a = pd.read_csv(align)
    good = (a["corr"] >= 0.5).sum()
    check("alignment covers all trials", len(a) == 112, f"{len(a)}/112",
          warn_only=True)
    check("alignment correlations are strong", good >= 0.9 * len(a),
          f"median r={a['corr'].median():.3f}, {good}/{len(a)} at r>=0.5",
          warn_only=True)
    print(f"       median gaze coverage of the video: {a.coverage.median():.1%}")
    print(f"       offset range: {a.offset_s.min():+.1f}s to {a.offset_s.max():+.1f}s")
    npz = list((PROCESSED / "gaze").glob("*.npz"))
    check("gaze arrays written", len(npz) > 0,
          f"{len(npz)} files — run: python src/02_parse_eyetracking.py",
          warn_only=True)


def audit_media() -> None:
    print("\n=== media ===")
    check("ego videos extracted", VIDEO_EGO.is_dir() and
          len(list(VIDEO_EGO.glob('*.mp4'))) == 112,
          f"{len(list(VIDEO_EGO.glob('*.mp4'))) if VIDEO_EGO.is_dir() else 0}/112",
          warn_only=True)
    check("quick-start sample present", (SAMPLE_ROOT / "sample").is_dir(),
          str(SAMPLE_ROOT / "sample"), warn_only=True)


def audit_derived() -> None:
    print("\n=== derived tables ===")
    for name, path in (("trials", PROCESSED / "trials.csv"),
                       ("segments", PROCESSED / "segments.csv"),
                       ("anomaly_events", PROCESSED / "anomaly_events.csv"),
                       ("trial_order", PROCESSED / "trial_order.csv")):
        if path.is_file():
            df = pd.read_csv(path)
            print(f"[{OK}] {name:15s} {len(df):6d} rows")
        else:
            print(f"[{WARN}] {name:15s} missing — run the pipeline in order")

    ev = PROCESSED / "anomaly_events.csv"
    if ev.is_file():
        e = pd.read_csv(ev)
        print(f"\n       {len(e)} anomaly episodes over "
              f"{e.execution_id.nunique()} executions, "
              f"{e.participant_id.nunique()} participants")
        print(f"       recovery annotated for {e.has_annotated_recovery.sum()} "
              f"({e.has_annotated_recovery.mean():.1%}) — for the rest the burden "
              f"interval is the anomaly interval")
        print(f"       recovery_duration: mean {e.recovery_duration.mean():.2f}s "
              f"median {e.recovery_duration.median():.2f}s "
              f"max {e.recovery_duration.max():.2f}s")
        print("\n       episodes per participant (LOSO fold sizes):")
        vc = e.participant_id.value_counts().sort_values()
        print("       " + ", ".join(f"{k}={v}" for k, v in vc.items()))
        print(f"       -> fold sizes span {vc.min()} to {vc.max()}; "
              f"read per-fold metrics with fold size alongside")
        print("\n       onset-time anomaly types (features use these, not "
              "episode-level pooling):")
        c = (e.onset_anomaly_types.fillna("").str.split("|").explode()
             .replace("", pd.NA).dropna().value_counts())
        for k, v in c.items():
            print(f"         {k:20s} {v}")


def main() -> None:
    print("IMPACT v1.1 asset audit")
    print("=" * 60)
    audit_annotations()
    audit_psr()
    audit_tlx()
    audit_eye()
    audit_media()
    audit_derived()
    print("\nSee docs/DATA_AUDIT.md for the documented schema and the decisions "
          "taken where the release is under-specified.")


if __name__ == "__main__":
    main()
