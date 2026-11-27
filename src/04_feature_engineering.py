"""Phase 2 - build the one-row-per-anomaly-event feature matrix.

Every feature is computed from evidence available strictly *before* the anomaly
onset frame. Gaze windows end at the onset frame; procedural counters look only
backwards; workload comes from previously completed trials. Nothing derived from
the anomaly interval or the recovery is used as an input.

Feature groups (Step 2.4):
    A  procedural context      prefix `p_`
    B  A + pre-onset gaze      prefix `g_`
    C  B + prior workload      prefix `w_`
Participant-history terms used by the Phase 4 policy carry the prefix `h_`.

Outputs
    data/features/feature_matrix.csv
    data/features/feature_groups.json
    results/tables/feature_quality.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import (PROCESSED, FEATURES, TABLES, ANOMALY_TYPES,
                    PRE_ONSET_WINDOWS_S, PRIMARY_WINDOW_S, MIN_GAZE_COVERAGE)
from psr_steps import load_step_table

GAZE_DIR = PROCESSED / "gaze"
ENTROPY_BINS = 8


# --------------------------------------------------------------------- gaze
def _load_gaze(execution_id: str) -> dict | None:
    f = GAZE_DIR / f"{execution_id}.npz"
    if not f.is_file():
        return None
    z = np.load(f, allow_pickle=False)
    return {k: z[k] for k in z.files}


def gaze_window_features(g: dict, t_end: float, window: float,
                         width: int, height: int) -> dict:
    """Features over [t_end - window, t_end) of the video time base."""
    pre = f"g_w{int(window)}_"
    t0 = t_end - window
    t = g["t_video"]
    sel = (t >= t0) & (t < t_end)
    out: dict[str, float] = {}

    if not sel.any():
        out[pre + "coverage"] = 0.0
        return out

    ts = t[sel]
    # fraction of the window for which the tracker was actually recording
    span = float(min(t[-1], t_end) - max(t[0], t0))
    coverage = max(span, 0.0) / window
    valid = g["valid"][sel]
    x, y = g["gaze_x"][sel], g["gaze_y"][sel]
    pupil = g["pupil"][sel]
    move = g["movement"][sel]
    dur = g["event_duration"][sel]
    idx = g["event_index"][sel]

    finite = np.isfinite(x) & np.isfinite(y) & valid
    out[pre + "coverage"] = coverage
    out[pre + "valid_frac"] = float(finite.mean())
    out[pre + "eyes_not_found_frac"] = float((move == "EyesNotFound").mean())

    if coverage < MIN_GAZE_COVERAGE or finite.sum() < 5:
        return out

    # -- fixations: one event per distinct `Eye movement type index`
    fix = move == "Fixation"
    if fix.any():
        fidx = idx[fix]
        uniq, first = np.unique(fidx, return_index=True)
        out[pre + "fixation_count"] = float(len(uniq))
        out[pre + "fixation_rate"] = float(len(uniq)) / window
        out[pre + "mean_fixation_duration"] = float(np.nanmean(dur[fix][first]))
        fx, fy = x[fix], y[fix]
        ok = np.isfinite(fx) & np.isfinite(fy)
        if ok.sum() >= 3:
            out[pre + "fixation_dispersion_x"] = float(np.std(fx[ok]))
            out[pre + "fixation_dispersion_y"] = float(np.std(fy[ok]))
            out[pre + "fixation_dispersion"] = float(
                np.sqrt(np.var(fx[ok]) + np.var(fy[ok])))
    else:
        out[pre + "fixation_count"] = 0.0
        out[pre + "fixation_rate"] = 0.0

    # -- saccades: amplitude is the start-to-end displacement of each event
    sac = move == "Saccade"
    if sac.any():
        sidx = idx[sac]
        uniq = np.unique(sidx)
        amps = []
        for u in uniq:
            m = sidx == u
            sx, sy = x[sac][m], y[sac][m]
            ok = np.isfinite(sx) & np.isfinite(sy)
            if ok.sum() >= 2:
                amps.append(float(np.hypot(sx[ok][-1] - sx[ok][0],
                                           sy[ok][-1] - sy[ok][0])))
        out[pre + "saccade_count"] = float(len(uniq))
        out[pre + "saccade_rate"] = float(len(uniq)) / window
        if amps:
            out[pre + "saccade_amplitude_mean"] = float(np.mean(amps))
            out[pre + "saccade_amplitude_max"] = float(np.max(amps))
    else:
        out[pre + "saccade_count"] = 0.0
        out[pre + "saccade_rate"] = 0.0

    # -- stationary gaze entropy over an 8x8 grid on the scene frame
    gx, gy = x[finite], y[finite]
    if len(gx) >= 10:
        h, _, _ = np.histogram2d(
            np.clip(gx, 0, width - 1), np.clip(gy, 0, height - 1),
            bins=ENTROPY_BINS, range=[[0, width], [0, height]])
        p = h.ravel()
        p = p[p > 0] / p.sum()
        out[pre + "gaze_entropy"] = float(-(p * np.log2(p)).sum())
        out[pre + "gaze_spread"] = float(np.sqrt(np.var(gx) + np.var(gy)))

    # -- gaze velocity (px/s) between consecutive valid samples
    tv, xv, yv = ts[finite], gx, gy
    if len(tv) >= 3:
        dt = np.diff(tv)
        ok = dt > 0
        if ok.any():
            v = np.hypot(np.diff(xv), np.diff(yv))[ok] / dt[ok]
            out[pre + "gaze_velocity_mean"] = float(np.mean(v))
            out[pre + "gaze_velocity_p95"] = float(np.percentile(v, 95))

    # -- pupil: level and trend (a rising pupil indexes rising effort)
    pv = pupil[np.isfinite(pupil)]
    pt = ts[np.isfinite(pupil)]
    if len(pv) >= 10:
        out[pre + "pupil_mean"] = float(np.mean(pv))
        out[pre + "pupil_std"] = float(np.std(pv))
        if np.ptp(pt) > 0.5:
            out[pre + "pupil_slope"] = float(np.polyfit(pt - pt[0], pv, 1)[0])
    return out


# --------------------------------------------------------- procedural context
def procedural_features(ev: pd.Series, seg: pd.DataFrame, steps: pd.DataFrame,
                        prior: pd.DataFrame) -> dict:
    onset_f, onset_t, fps = ev.onset_frame, ev.onset_s, ev.fps
    out = {
        "p_trial_elapsed_time": float(onset_t),
        "p_trial_elapsed_frac": float(ev.trial_elapsed_frac),
        "p_task_is_reassembly": int(ev.task == "Reassembly"),
        "p_variant_is_b": int(ev.variant == "B"),
        # Onset-time knowledge only: the episode-level `n_anomaly_types`,
        # `bimanual` and `type_*` fields pool evidence across the whole episode,
        # which runs past the onset frame, so they would leak the future.
        "p_n_anomaly_types": int(ev.onset_n_anomaly_types),
        "p_bimanual": int(bool(ev.onset_bimanual)),
    }
    for t in ANOMALY_TYPES:
        out[f"p_type_{t}"] = int(ev[f"onset_type_{t}"])

    # actions strictly before onset
    acts = seg[(~seg.is_null) & (seg.start_frame < onset_f)]
    out["p_actions_before_onset"] = int(len(acts))
    out["p_action_rate_so_far"] = float(len(acts) / onset_t) if onset_t > 0 else np.nan

    # is the onset inside an annotated atomic action (either hand)?
    spanning = seg[(~seg.is_null) & (seg.start_frame <= onset_f) &
                   (seg.end_frame >= onset_f)]
    out["p_mid_action"] = int(len(spanning) > 0)
    out["p_mid_action_hands"] = int(spanning.entity.nunique())
    if len(spanning):
        cur = spanning.sort_values("start_frame").iloc[-1]
        out["p_current_action_elapsed"] = float(onset_t - cur.start_s)
    else:
        out["p_current_action_elapsed"] = 0.0
        last = acts.sort_values("end_frame")
        out["p_time_since_last_action"] = float(onset_t - last.iloc[-1].end_s) \
            if len(last) else float(onset_t)
    out.setdefault("p_time_since_last_action", 0.0)

    # PSR procedure step active at onset
    past = steps[steps.frame_ego <= onset_f]
    if len(steps) == 0:
        out["p_step_ordinal"] = np.nan
        out["p_step_id"] = np.nan
        out["p_step_elapsed_time"] = np.nan
        out["p_actions_in_current_step"] = np.nan
        out["p_step_progress_frac"] = np.nan
    elif len(past) == 0:                       # before the first keyframe
        out["p_step_ordinal"] = 0.0
        out["p_step_id"] = -1.0
        out["p_step_elapsed_time"] = float(onset_t)
        out["p_actions_in_current_step"] = float(len(acts))
        out["p_step_progress_frac"] = 0.0
    else:
        cur = past.sort_values("frame_ego").iloc[-1]
        out["p_step_ordinal"] = float(cur.step_ordinal)
        out["p_step_id"] = float(cur.step_id)
        out["p_step_elapsed_time"] = float(onset_t - cur.time_s)
        out["p_actions_in_current_step"] = float(
            (acts.start_frame >= cur.frame_ego).sum())
        out["p_step_progress_frac"] = float(cur.step_ordinal / steps.step_ordinal.max())

    # prior anomaly episodes in this trial
    out["p_prior_anomalies_in_trial"] = int(len(prior))
    if len(prior):
        out["p_prior_recovery_mean"] = float(prior.recovery_duration.mean())
        out["p_prior_recovery_max"] = float(prior.recovery_duration.max())
        out["p_prior_recovery_last"] = float(prior.recovery_duration.iloc[-1])
        out["p_time_since_prior_anomaly"] = float(onset_t - prior.recovery_end_s.iloc[-1])
        out["p_prior_anomaly_rate"] = float(len(prior) / onset_t) if onset_t > 0 else np.nan
    else:
        out["p_prior_recovery_mean"] = 0.0
        out["p_prior_recovery_max"] = 0.0
        out["p_prior_recovery_last"] = 0.0
        out["p_time_since_prior_anomaly"] = float(onset_t)
        out["p_prior_anomaly_rate"] = 0.0
    return out


# ---------------------------------------------- workload + participant history
def workload_and_history(ev: pd.Series, order: pd.DataFrame, tlx: pd.DataFrame,
                         events: pd.DataFrame) -> dict:
    me = order[order.execution_id == ev.execution_id].iloc[0]
    prior_trials = order[(order.participant_id == ev.participant_id) &
                         (order.session_rank < me.session_rank)]
    out = {"w_n_prior_trials": int(len(prior_trials)),
           "w_is_expert": int(tlx.loc[ev.execution_id, "is_expert"])}

    if len(prior_trials):
        last = prior_trials.sort_values("session_rank").iloc[-1]
        t_last = tlx.loc[last.execution_id]
        out["w_prior_trial_tlx_composite"] = float(t_last.tlx_composite)
        out["w_prior_trial_tlx_mental"] = float(t_last.tlx_mental)
        out["w_prior_trial_tlx_frustration"] = float(t_last.tlx_frustration)
        out["w_prior_trial_tlx_effort"] = float(t_last.tlx_effort)
        hist = tlx.loc[prior_trials.execution_id]
        out["w_prior_tlx_mean"] = float(hist.tlx_composite.mean())
        out["w_prior_tlx_trend"] = float(t_last.tlx_composite - hist.tlx_composite.mean())
    else:
        for k in ("w_prior_trial_tlx_composite", "w_prior_trial_tlx_mental",
                  "w_prior_trial_tlx_frustration", "w_prior_trial_tlx_effort",
                  "w_prior_tlx_mean", "w_prior_tlx_trend"):
            out[k] = np.nan

    # participant skill history (prior trials only) - feeds s_h in Phase 4
    pe = events[events.execution_id.isin(prior_trials.execution_id)]
    out["h_prior_events_seen"] = int(len(pe))
    out["h_prior_mean_recovery"] = float(pe.recovery_duration.mean()) if len(pe) else np.nan
    out["h_prior_median_recovery"] = float(pe.recovery_duration.median()) if len(pe) else np.nan
    if len(prior_trials):
        dur = prior_trials.duration_s.sum()
        out["h_prior_anomaly_rate_per_min"] = float(len(pe) / (dur / 60.0)) if dur > 0 else np.nan
        out["h_prior_trial_duration_mean"] = float(prior_trials.duration_s.mean())
    else:
        out["h_prior_anomaly_rate_per_min"] = np.nan
        out["h_prior_trial_duration_mean"] = np.nan
    return out


# --------------------------------------------------------------------- driver
def main() -> None:
    events = pd.read_csv(PROCESSED / "anomaly_events.csv")
    segments = pd.read_csv(PROCESSED / "segments.csv")
    order = pd.read_csv(PROCESSED / "trial_order.csv")
    tlx = pd.read_csv(PROCESSED / "nasa_tlx.csv").set_index("execution_id")
    steps_all = load_step_table()
    trials = pd.read_csv(PROCESSED / "trials.csv").set_index("execution_id")

    seg_by_ex = dict(tuple(segments.groupby("execution_id")))
    step_by_ex = dict(tuple(steps_all.groupby("execution_id"))) if len(steps_all) else {}
    ev_by_ex = dict(tuple(events.groupby("execution_id")))
    empty_steps = steps_all.iloc[0:0]

    gaze_cache: dict[str, dict | None] = {}
    rows = []
    for ex, evs in ev_by_ex.items():
        seg = seg_by_ex.get(ex, segments.iloc[0:0])
        steps = step_by_ex.get(ex, empty_steps)
        tr = trials.loc[ex]
        if ex not in gaze_cache:
            gaze_cache[ex] = _load_gaze(ex)
        g = gaze_cache[ex]
        for _, ev in evs.sort_values("onset_frame").iterrows():
            prior = evs[evs.onset_frame < ev.onset_frame].sort_values("onset_frame")
            row = {
                "event_id": f"{ex}#{int(ev.event_index_in_trial)}",
                "execution_id": ex, "participant_id": ev.participant_id,
                "task": ev.task, "onset_s": ev.onset_s,
                "recovery_duration": ev.recovery_duration,
                "recovery_actions_count": ev.recovery_actions_count,
                "recovery_steps_involved": ev.recovery_steps_involved,
                "has_annotated_recovery": ev.has_annotated_recovery,
            }
            row.update(procedural_features(ev, seg, steps, prior))
            row.update(workload_and_history(ev, order, tlx, events))
            if g is not None:
                for w in PRE_ONSET_WINDOWS_S:
                    row.update(gaze_window_features(
                        g, ev.onset_s, w, int(tr.width), int(tr.height)))
            rows.append(row)

    fm = pd.DataFrame(rows).sort_values(["participant_id", "execution_id", "onset_s"])
    fm = fm.reset_index(drop=True)

    meta = ["event_id", "execution_id", "participant_id", "task", "onset_s",
            "recovery_duration", "recovery_actions_count",
            "recovery_steps_involved", "has_annotated_recovery"]
    p_cols = [c for c in fm.columns if c.startswith("p_")]
    g_cols = [c for c in fm.columns if c.startswith("g_")]
    w_cols = [c for c in fm.columns if c.startswith("w_")]
    h_cols = [c for c in fm.columns if c.startswith("h_")]
    g_primary = [c for c in g_cols if c.startswith(f"g_w{int(PRIMARY_WINDOW_S)}_")]

    groups = {
        "meta": meta,
        "A_procedural": p_cols,
        "B_procedural_gaze": p_cols + g_primary,
        "C_full": p_cols + g_primary + w_cols,
        "gaze_all_windows": g_cols,
        "gaze_primary_window": g_primary,
        "workload": w_cols,
        "history_for_policy": h_cols,
        "primary_window_s": PRIMARY_WINDOW_S,
    }
    fm.to_csv(FEATURES / "feature_matrix.csv", index=False)
    (FEATURES / "feature_groups.json").write_text(json.dumps(groups, indent=2))

    # ------------------------------------------------------- quality report
    feat_cols = p_cols + g_cols + w_cols + h_cols
    q = pd.DataFrame({
        "feature": feat_cols,
        "group": (["A_procedural"] * len(p_cols) + ["B_gaze"] * len(g_cols) +
                  ["C_workload"] * len(w_cols) + ["policy_history"] * len(h_cols)),
        "n_missing": [fm[c].isna().sum() for c in feat_cols],
        "pct_missing": [fm[c].isna().mean() * 100 for c in feat_cols],
        "n_unique": [fm[c].nunique(dropna=True) for c in feat_cols],
        "std": [pd.to_numeric(fm[c], errors="coerce").std() for c in feat_cols],
    })
    q["zero_variance"] = (q["std"].fillna(0) == 0) | (q.n_unique <= 1)
    q.to_csv(TABLES / "feature_quality.csv", index=False)

    print(f"events                 : {len(fm)}")
    print(f"participants           : {fm.participant_id.nunique()}")
    print(f"features  A/B/C        : {len(p_cols)} / "
          f"{len(groups['B_procedural_gaze'])} / {len(groups['C_full'])}")
    print(f"gaze columns (3 windows): {len(g_cols)}   policy-history: {len(h_cols)}")
    gp = f"g_w{int(PRIMARY_WINDOW_S)}_coverage"
    if gp in fm:
        usable = (fm[gp] >= MIN_GAZE_COVERAGE).sum()
        print(f"\nevents with usable {int(PRIMARY_WINDOW_S)}s pre-onset gaze: "
              f"{usable} / {len(fm)} ({usable/len(fm):.1%})")
    else:
        print("\nno gaze arrays found - run 02_parse_eyetracking.py first")
    print(f"zero-variance features : {q.zero_variance.sum()}")
    print("\nmost-missing features:")
    print(q.sort_values('pct_missing', ascending=False)
          .head(10)[['feature', 'group', 'pct_missing']].to_string(index=False))
    print(f"\nwrote {FEATURES/'feature_matrix.csv'}")


if __name__ == "__main__":
    main()
