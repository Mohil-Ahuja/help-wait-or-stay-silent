"""Shared paths and constants for the recovery-burden forecasting pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
FEATURES = DATA / "features"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
SHAP_DIR = RESULTS / "shap"
PROTOTYPE = ROOT / "prototype"

# IMPACT v1.1 release roots (extracted from the HuggingFace/Drive bundles)
IMPACT_ANN = RAW / "impact_annotations" / "IMPACT-v1.1"
AFS_EGO = IMPACT_ANN / "annotations" / "AF-S" / "annotations" / "ego"
TLX_XLSX = IMPACT_ANN / "metadata" / "NASA_TLX_anonymized.xlsx"
EYE_EGO = RAW / "impact_eye" / "IMPACT-v1.1" / "eye_tracking" / "ego"
SAMPLE_ROOT = RAW / "impact_sample" / "IMPACT-v1.1"

for _d in (PROCESSED, FEATURES, RESULTS, FIGURES, TABLES, SHAP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- annotations
ANOMALY_TYPES = [
    "error_temporal", "error_spatial", "error_handling",
    "error_wrong_part", "error_wrong_tool", "error_procedural",
]
PHASES = ("normal", "anomaly", "recovery")

# Anomaly segments separated by <= this many frames are merged into one episode.
# Mirrors the contiguous-run merge used by the released ATR segment manifests.
EPISODE_MERGE_GAP_FRAMES = 12          # ~0.5 s at 24.917 fps

# A recovery run is attributed to an anomaly episode only if it begins within
# this many seconds of the episode's end (and before the next episode's onset).
RECOVERY_ATTACH_MAX_GAP_S = 60.0

# ---------------------------------------------------------------- eye tracking
# The v1.1 release does NOT document how `Recording timestamp` in the Tobii TSV
# maps onto released-video frame indices. It is recovered per trial by
# cross-correlating ego-video optical flow against the glasses gyroscope, both of
# which measure head motion (see docs/EYE_TRACKING_ALIGNMENT.md).
#
# Across the 112 trials the peak correlation has median 0.775 and the offset has
# no global form (-0.7 s to +55.8 s). Trials whose peak is weak are not trusted:
# their gaze arrays are not written, so every gaze feature for those events is
# NaN rather than silently misaligned.
ALIGNMENT_MIN_CORR = 0.50

PRE_ONSET_WINDOWS_S = (5.0, 10.0, 20.0)   # pre-onset gaze windows to extract
PRIMARY_WINDOW_S = 10.0
MIN_GAZE_COVERAGE = 0.30    # fraction of a window that must carry valid gaze

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 17
TARGET = "recovery_duration"
BURDEN_BINS = 3             # Low / Medium / High tertiles
SYSTEM_SKILL_DEFAULT = 0.6  # s_r in the Ramnauth framework
