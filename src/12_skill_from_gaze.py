"""RQ2 - can egocentric gaze estimate a worker's skill?

Ramnauth's framework needs the worker's skill and assumes it is known. The
eye-tracking literature says expertise is visible in gaze: experts fixate more
briefly, look more at task-relevant regions, and find them faster
(Gegenfurtner, Lehtinen & Saljo 2011, 296 effect sizes).

IMPORTANT DESIGN CONSTRAINT, found before running anything: in IMPACT the
novice/expert label is a property of the PERSON, not the trial. Four participants
are experts (34 trials) and nine are novices (78 trials), and the label never
varies within a participant. So the 112 trials carry only 13 independent labels,
with 4 positives. Treating trials as independent samples would be
pseudo-replication and would report a flattering, meaningless accuracy.

This script therefore does three things, in increasing order of what the data can
actually support:

  1. Participant-level test (N = 13, 4 vs 9). Underpowered by construction, so we
     report effect sizes (rank-biserial) and exact Mann-Whitney p-values, and
     treat it as descriptive.
  2. Direction check against the literature: do the expert-vs-novice differences
     point the way Gegenfurtner et al. predict, regardless of significance?
  3. A within-person alternative: does gaze track a *behavioural* skill proxy -
     the share of a trial's errors that escalate - across that person's own
     trials? This has 112 observations and does not depend on the 13 labels.

Outputs
    data/processed/trial_gaze_features.csv
    results/tables/skill_gaze_participant.csv
    results/tables/skill_gaze_within.csv
    results/figures/skill_gaze.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, TABLES, FIGURES

GAZE_DIR = PROCESSED / "gaze"
ENTROPY_BINS = 8

# Direction each feature should move for an EXPERT, per the expertise literature.
EXPECTED = {
    "mean_fixation_duration": -1,   # experts fixate more briefly
    "fixation_rate": +1,            # more fixations per second
    "fixation_dispersion": -1,      # attention concentrated on relevant regions
    "gaze_entropy": -1,             # less scattered scanning
    "saccade_amplitude_mean": +1,   # longer saccades (parafoveal processing)
    "saccade_rate": +1,
    "gaze_velocity_mean": +1,
}


def trial_gaze_features(path: Path, width: int = 1920, height: int = 1080) -> dict:
    """Gaze summary over a whole trial, not locked to any error."""
    z = np.load(path, allow_pickle=False)
    x, y = z["gaze_x"], z["gaze_y"]
    move, idx, dur = z["movement"], z["event_index"], z["event_duration"]
    pupil, valid, t = z["pupil"], z["valid"], z["t_video"]
    finite = np.isfinite(x) & np.isfinite(y) & valid
    span = float(t[-1] - t[0]) if len(t) > 1 else np.nan
    out = {"gaze_span_s": span, "valid_frac": float(finite.mean())}
    if span <= 0 or finite.sum() < 100:
        return out

    fix = move == "Fixation"
    if fix.any():
        uniq, first = np.unique(idx[fix], return_index=True)
        out["fixation_rate"] = len(uniq) / span
        out["mean_fixation_duration"] = float(np.nanmean(dur[fix][first]))
        fx, fy = x[fix], y[fix]
        ok = np.isfinite(fx) & np.isfinite(fy)
        if ok.sum() >= 10:
            out["fixation_dispersion"] = float(np.sqrt(np.var(fx[ok]) + np.var(fy[ok])))

    sac = move == "Saccade"
    if sac.any():
        sidx = idx[sac]
        amps = []
        for u in np.unique(sidx):
            m = sidx == u
            sx, sy = x[sac][m], y[sac][m]
            ok = np.isfinite(sx) & np.isfinite(sy)
            if ok.sum() >= 2:
                amps.append(float(np.hypot(sx[ok][-1] - sx[ok][0], sy[ok][-1] - sy[ok][0])))
        out["saccade_rate"] = len(np.unique(sidx)) / span
        if amps:
            out["saccade_amplitude_mean"] = float(np.mean(amps))

    gx, gy = x[finite], y[finite]
    h, _, _ = np.histogram2d(np.clip(gx, 0, width - 1), np.clip(gy, 0, height - 1),
                             bins=ENTROPY_BINS, range=[[0, width], [0, height]])
    p = h.ravel()
    p = p[p > 0] / p.sum()
    out["gaze_entropy"] = float(-(p * np.log2(p)).sum())

    tv = t[finite]
    if len(tv) >= 3:
        dt = np.diff(tv)
        ok = dt > 0
        if ok.any():
            out["gaze_velocity_mean"] = float(
                np.mean(np.hypot(np.diff(gx), np.diff(gy))[ok] / dt[ok]))
    pv = pupil[np.isfinite(pupil)]
    if len(pv) >= 50:
        out["pupil_mean"] = float(np.mean(pv))
    return out


def rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Effect size for Mann-Whitney: +1 = a always above b, -1 = always below."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    gt = sum((ai > bi) for ai in a for bi in b)
    lt = sum((ai < bi) for ai in a for bi in b)
    return (gt - lt) / (len(a) * len(b))


def main() -> None:
    tlx = pd.read_csv(PROCESSED / "nasa_tlx.csv")
    order = pd.read_csv(PROCESSED / "trial_order.csv")
    labels = pd.read_csv(PROCESSED / "struggle_labels.csv")

    rows = []
    for f in sorted(GAZE_DIR.glob("*.npz")):
        rows.append({"execution_id": f.stem, **trial_gaze_features(f)})
    g = pd.DataFrame(rows)
    g = g.merge(order[["execution_id", "participant_id"]], on="execution_id")
    g = g.merge(tlx[["execution_id", "is_expert"]], on="execution_id")
    g.to_csv(PROCESSED / "trial_gaze_features.csv", index=False)

    feats = [c for c in EXPECTED if c in g.columns]
    print(f"trials with gaze: {len(g)}  |  participants: {g.participant_id.nunique()}")
    print(f"expert trials {int(g.is_expert.sum())}  novice trials {int((1-g.is_expert).sum())}")

    # ---- 1. participant level: the only non-pseudo-replicated test -------------
    per_p = g.groupby("participant_id").agg(
        {**{f: "mean" for f in feats}, "is_expert": "max"}).reset_index()
    n_exp = int(per_p.is_expert.sum())
    print(f"\n=== participant level (N = {len(per_p)}: {n_exp} expert, "
          f"{len(per_p)-n_exp} novice) ===")
    print("Underpowered by construction. Effect sizes and direction matter; "
          "p-values are shown for completeness.\n")

    res = []
    for f in feats:
        e = per_p.loc[per_p.is_expert == 1, f].dropna().to_numpy()
        n = per_p.loc[per_p.is_expert == 0, f].dropna().to_numpy()
        if len(e) < 2 or len(n) < 2:
            continue
        u = stats.mannwhitneyu(e, n, alternative="two-sided")
        rb = rank_biserial(e, n)
        observed = np.sign(np.median(e) - np.median(n))
        res.append(dict(feature=f, expert_median=np.median(e), novice_median=np.median(n),
                        rank_biserial=rb, p=u.pvalue,
                        expected_dir=EXPECTED[f], observed_dir=int(observed),
                        matches_literature=bool(observed == EXPECTED[f])))
    rdf = pd.DataFrame(res)
    rdf.to_csv(TABLES / "skill_gaze_participant.csv", index=False)
    print(rdf.round(3).to_string(index=False))

    # ---- 2. direction check ---------------------------------------------------
    k, n_tot = int(rdf.matches_literature.sum()), len(rdf)
    sign_p = stats.binomtest(k, n_tot, 0.5).pvalue if n_tot else np.nan
    print(f"\n=== direction check vs the expertise literature ===")
    print(f"{k} of {n_tot} features move the way Gegenfurtner et al. predict "
          f"(sign test p = {sign_p:.3f})")

    # ---- 3. within-person behavioural proxy -----------------------------------
    esc = (labels.groupby("execution_id")
           .agg(escalation_rate=("label_A_escalated", "mean"),
                n_errors=("label_A_escalated", "size")).reset_index())
    w = g.merge(esc, on="execution_id", how="inner")
    print(f"\n=== within-person: gaze vs escalation rate (trials = {len(w)}) ===")
    print("Each feature is centred within participant, so this asks whether a "
          "person's gaze on a given trial tracks how badly that trial went.\n")
    wrows = []
    for f in feats:
        d = w[["participant_id", f, "escalation_rate"]].dropna()
        if len(d) < 30:
            continue
        d = d.copy()
        d["fc"] = d[f] - d.groupby("participant_id")[f].transform("mean")
        d["ec"] = d.escalation_rate - d.groupby("participant_id").escalation_rate.transform("mean")
        r = stats.spearmanr(d.fc, d.ec)
        wrows.append(dict(feature=f, n=len(d), rho_within=r.statistic, p=r.pvalue))
    wdf = pd.DataFrame(wrows).sort_values("p")
    wdf.to_csv(TABLES / "skill_gaze_within.csv", index=False)
    print(wdf.round(3).to_string(index=False))

    # ---- figure ---------------------------------------------------------------
    show = [f for f in ["mean_fixation_duration", "fixation_dispersion",
                        "gaze_entropy", "saccade_amplitude_mean"] if f in per_p.columns]
    fig, ax = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4.2))
    for a, f in zip(np.atleast_1d(ax), show):
        e = per_p.loc[per_p.is_expert == 1, f].dropna()
        n = per_p.loc[per_p.is_expert == 0, f].dropna()
        a.boxplot([n, e], tick_labels=["novice", "expert"], widths=0.6)
        a.scatter(np.ones(len(n)) + np.random.default_rng(0).normal(0, 0.04, len(n)), n,
                  color="#4C72B0", zorder=3, s=36)
        a.scatter(2 + np.random.default_rng(1).normal(0, 0.04, len(e)), e,
                  color="#C44E52", zorder=3, s=36)
        a.set_title(f.replace("_", " "), fontsize=10)
    fig.suptitle(f"Gaze by expertise — participant level (N = {len(per_p)}; "
                 f"{n_exp} experts). Each point is one person.")
    fig.tight_layout()
    fig.savefig(FIGURES / "skill_gaze.png", dpi=150)
    plt.close(fig)

    print(f"\nwrote {TABLES/'skill_gaze_participant.csv'}, "
          f"{TABLES/'skill_gaze_within.csv'}, {FIGURES/'skill_gaze.png'}")


if __name__ == "__main__":
    main()
