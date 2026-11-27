"""Phase 1.3 - align and parse the egocentric Tobii eye-tracking traces.

The v1.1 release documents no mapping from the Tobii "Recording timestamp" to
released-video frame indices: each TSV is a contiguous 100 Hz trim of a longer
glasses recording, and its window neither starts nor ends with the video.

We recover the per-trial offset from physics. The ego camera is head-mounted, so
global optical flow in the released video and the glasses gyroscope both measure
head angular velocity. Cross-correlating them at 10 Hz gives a sharp peak
(r about 0.85, half-width under 0.2 s):

    et_time = video_time + offset

Stage 1 (--align) estimates and caches the offset per trial.
Stage 2 (default) writes a compact per-trial gaze array on the video time base.

Outputs
    data/processed/et_alignment.csv    per-trial offset, correlation, coverage
    data/processed/gaze/<exec>.npz     t_video, gaze_x, gaze_y, pupil, movement
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import EYE_EGO, PROCESSED, RAW, SAMPLE_ROOT, ALIGNMENT_MIN_CORR

GAZE_DIR = PROCESSED / "gaze"
FS = 10.0                  # Hz for the alignment cross-correlation
FLOW_W, FLOW_H = 64, 36    # downscaled frame size for the flow proxy
SEARCH_LO, SEARCH_HI = -20.0, 120.0
COARSE, FINE = 0.10, 0.01
MIN_COVER_FRAC = 0.45      # candidate offsets must retain this much of the video

VIDEO_DIRS = [
    RAW / "impact_videos" / "IMPACT-v1.1" / "videos" / "ego",
    SAMPLE_ROOT / "sample" / "videos" / "ego",
]

ET_COLS = ["Recording timestamp", "Sensor", "Gaze point X", "Gaze point Y",
           "Pupil diameter left", "Pupil diameter right", "Validity left",
           "Validity right", "Eye movement type", "Gaze event duration",
           "Eye movement type index", "Gyro X", "Gyro Y", "Gyro Z"]


def find_video(execution_id: str) -> Path | None:
    for d in VIDEO_DIRS:
        p = d / f"{execution_id}_ego.mp4"
        if p.is_file():
            return p
    return None


def read_et(execution_id: str) -> pd.DataFrame:
    f = EYE_EGO / f"{execution_id}_ego_eye_tracking.tsv"
    return pd.read_csv(f, sep="\t", usecols=ET_COLS, low_memory=False)


def video_motion(mp4: Path) -> tuple[np.ndarray, np.ndarray]:
    """Mean absolute inter-frame difference of a downscaled grayscale stream."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(mp4),
           "-vf", f"scale={FLOW_W}:{FLOW_H},fps={FS}",
           "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    px = FLOW_W * FLOW_H
    n = len(raw) // px
    if n < 2:
        raise RuntimeError(f"no frames decoded from {mp4}")
    a = np.frombuffer(raw[:n * px], np.uint8).reshape(n, FLOW_H, FLOW_W).astype(np.float32)
    m = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
    return np.arange(len(m)) / FS + 0.5 / FS, m


def gyro_series(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    g = df[df["Sensor"] == "Gyroscope"].dropna(subset=["Gyro X"])
    t = g["Recording timestamp"].to_numpy() / 1000.0
    mag = np.sqrt(g["Gyro X"] ** 2 + g["Gyro Y"] ** 2 + g["Gyro Z"] ** 2).to_numpy()
    grid = np.arange(t[0], t[-1], 1 / FS)
    return grid, np.interp(grid, t, mag)


def _scan(tv, mv, tg, mg, offsets):
    best = (-2.0, float("nan"), 0.0)
    for off in offsets:
        m = (tv + off >= tg[0]) & (tv + off <= tg[-1])
        if m.sum() < MIN_COVER_FRAC * len(tv):
            continue
        g = np.interp(tv[m] + off, tg, mg)
        v = mv[m]
        if g.std() < 1e-9 or v.std() < 1e-9:
            continue
        r = float(np.corrcoef(g, v)[0, 1])
        if r > best[0]:
            best = (r, float(off), m.sum() / len(tv))
    return best


def estimate_offset(execution_id: str, mp4: Path) -> dict:
    tv, mv = video_motion(mp4)
    df = read_et(execution_id)
    tg, mg = gyro_series(df)
    r, off, cov = _scan(tv, mv, tg, mg, np.arange(SEARCH_LO, SEARCH_HI, COARSE))
    base = dict(execution_id=execution_id, video_duration_s=float(tv[-1]),
                et_start_s=float(tg[0]), et_end_s=float(tg[-1]))
    if not np.isfinite(off):
        return dict(base, offset_s=float("nan"), corr=float("nan"), coverage=0.0,
                    gaze_start_video_s=float("nan"), gaze_end_video_s=float("nan"))
    r, off, cov = _scan(tv, mv, tg, mg, np.arange(off - 0.3, off + 0.3, FINE))
    return dict(base, offset_s=off, corr=r, coverage=cov,
                gaze_start_video_s=float(tg[0] - off),
                gaze_end_video_s=float(tg[-1] - off))


def run_align(only: list[str] | None) -> None:
    trials = pd.read_csv(PROCESSED / "trials.csv")
    ids = only or trials.execution_id.tolist()
    out_path = PROCESSED / "et_alignment.csv"
    cached: dict[str, dict] = {}
    if out_path.is_file():
        prev = pd.read_csv(out_path)
        cached = {r.execution_id: r._asdict() for r in prev.itertuples(index=False)}
    rows: list[dict] = []
    for i, ex in enumerate(ids, 1):
        c = cached.get(ex)
        if c is not None and np.isfinite(c.get("offset_s", float("nan"))):
            rows.append(c)
            continue
        mp4 = find_video(ex)
        if mp4 is None:
            print(f"[{i:3d}/{len(ids)}] {ex}: no ego video - skipped", flush=True)
            continue
        try:
            r = estimate_offset(ex, mp4)
        except Exception as exc:                       # noqa: BLE001
            print(f"[{i:3d}/{len(ids)}] {ex}: FAILED {exc}", flush=True)
            continue
        rows.append(r)
        print(f"[{i:3d}/{len(ids)}] {ex}: offset={r['offset_s']:+7.2f}s "
              f"r={r['corr']:+.3f} coverage={r['coverage']:.0%}", flush=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        print(f"\naligned {len(df)} trials | median r {df['corr'].median():.3f} "
              f"| median gaze coverage {df.coverage.median():.1%} "
              f"| trials with r < 0.5: {(df['corr'] < 0.5).sum()}")


def run_parse() -> None:
    GAZE_DIR.mkdir(parents=True, exist_ok=True)
    align = pd.read_csv(PROCESSED / "et_alignment.csv").set_index("execution_id")
    n, skipped = 0, []
    for ex, a in align.iterrows():
        if not np.isfinite(a.offset_s):
            skipped.append((ex, "no offset"))
            continue
        # A weak flow-gyro peak means the offset is not trustworthy. Writing the
        # array anyway would put confidently-wrong gaze features into the model,
        # which is worse than having none, so these trials are left out entirely.
        if not np.isfinite(a["corr"]) or a["corr"] < ALIGNMENT_MIN_CORR:
            skipped.append((ex, f"r={a['corr']:.2f} < {ALIGNMENT_MIN_CORR}"))
            continue
        df = read_et(ex)
        e = df[df["Sensor"] == "Eye Tracker"].copy()
        t_video = e["Recording timestamp"].to_numpy() / 1000.0 - a.offset_s
        pl = e["Pupil diameter left"].to_numpy(float)
        pr = e["Pupil diameter right"].to_numpy(float)
        with np.errstate(invalid="ignore"):
            pupil = np.nanmean(np.vstack([pl, pr]), axis=0)
        valid = ((e["Validity left"] == "Valid") |
                 (e["Validity right"] == "Valid")).to_numpy()
        movement = e["Eye movement type"].fillna("Unclassified").to_numpy(str)
        np.savez_compressed(
            GAZE_DIR / f"{ex}.npz",
            t_video=t_video.astype(np.float32),
            gaze_x=e["Gaze point X"].to_numpy(float).astype(np.float32),
            gaze_y=e["Gaze point Y"].to_numpy(float).astype(np.float32),
            pupil=pupil.astype(np.float32),
            valid=valid,
            movement=movement,
            event_duration=e["Gaze event duration"].to_numpy(float).astype(np.float32),
            event_index=e["Eye movement type index"].to_numpy(float).astype(np.float32),
            offset_s=np.float32(a.offset_s),
        )
        n += 1
    print(f"wrote {n} gaze arrays to {GAZE_DIR}")
    if skipped:
        print(f"skipped {len(skipped)} trials with untrustworthy alignment:")
        for ex, why in skipped:
            print(f"  {ex:40s} {why}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--align", action="store_true", help="estimate per-trial offsets")
    ap.add_argument("--only", nargs="*", help="restrict to these execution ids")
    args = ap.parse_args()
    if args.align:
        run_align(args.only)
    else:
        run_parse()
