"""Check-in 2 EDA - define and compare candidate "unproductive struggle" labels.

The literature review replaced the old target (recovery *duration*) with a
productive/unproductive distinction, because a long recovery can be healthy
effort (HelpNeed's "strategic" step) rather than someone stuck. This script
builds the three candidate labels from IMPACT's own annotations, compares them,
and reports the class balance, coverage and confounds that decide which one the
project should use.

Candidate labels, per anomaly episode:
    A  escalated        an explicit `recovery` phase was annotated after it
    B  unproductive     long AND inefficient (duration x efficiency, after
                        HelpNeed): slow to resolve and showing signs of
                        floundering - repeated anomaly types, repeated actions,
                        or several procedure steps touched
    C  time-to-resolve  the continuous duration, kept for a survival model

Outputs
    data/processed/struggle_labels.csv
    results/tables/label_comparison.csv
    results/tables/label_by_stratum.csv
    results/figures/eda_label_*.png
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
from config import PROCESSED, FEATURES, TABLES, FIGURES, ANOMALY_TYPES, MIN_GAZE_COVERAGE

# Duration cut for label B. Taken as the upper tertile of episode duration so the
# "long" half is defined by this corpus rather than an arbitrary number of seconds.
LONG_QUANTILE = 2 / 3


def episode_efficiency(events: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """Signs of floundering inside each episode, computed from the annotations.

    All three are counted over the episode's own interval, so they describe how
    the error resolved - they are label ingredients, never model features.
    """
    rows = []
    seg_by_ex = dict(tuple(segments.groupby("execution_id")))
    for _, ev in events.iterrows():
        seg = seg_by_ex.get(ev.execution_id)
        if seg is None:
            rows.append(dict(event_id=f"{ev.execution_id}#{int(ev.event_index_in_trial)}",
                             n_actions=0, n_repeated_actions=0, n_anomaly_runs=0))
            continue
        lo, hi = ev.onset_frame, ev.recovery_end_frame
        inside = seg[(seg.start_frame <= hi) & (seg.end_frame >= lo)]
        acts = inside[~inside.is_null]
        counts = acts.action_name.value_counts()
        anom = inside[inside.phase == "anomaly"].sort_values("start_frame")
        # distinct anomaly stretches inside the episode (per hand, then summed)
        runs = 0
        for _, g in anom.groupby("entity"):
            f = g.start_frame.to_numpy()
            e = g.end_frame.to_numpy()
            runs += 1 + int((f[1:] > e[:-1] + 12).sum()) if len(f) else 0
        rows.append(dict(
            event_id=f"{ev.execution_id}#{int(ev.event_index_in_trial)}",
            n_actions=int(len(acts)),
            n_repeated_actions=int((counts - 1).clip(lower=0).sum()),
            n_anomaly_runs=int(runs)))
    return pd.DataFrame(rows)


def build_labels(events: pd.DataFrame, eff: pd.DataFrame) -> pd.DataFrame:
    df = events.copy()
    df["event_id"] = (df.execution_id + "#" +
                      df.event_index_in_trial.astype(int).astype(str))
    df = df.merge(eff, on="event_id", how="left")

    # --- Label A: the annotation said an explicit recovery was needed
    df["label_A_escalated"] = df.has_annotated_recovery.astype(int)

    # --- Label B: long AND inefficient
    long_cut = df.recovery_duration.quantile(LONG_QUANTILE)
    df["is_long"] = (df.recovery_duration >= long_cut).astype(int)
    # Behavioural signs of floundering only. An earlier version also counted
    # "more than one anomaly type", but `onset_n_anomaly_types` is a model
    # FEATURE, so that made the label partly circular (its correlation with the
    # label fell from +0.31 to +0.14 once the criterion was dropped, while the
    # two versions still agree on 94.6% of episodes). The type-based version is
    # kept as `label_B_with_types` for a sensitivity check.
    df["is_inefficient"] = ((df.n_repeated_actions > 0) |
                            (df.n_anomaly_runs > 1) |
                            (df.recovery_steps_involved > 1)).astype(int)
    df["label_B_unproductive"] = (df.is_long & df.is_inefficient).astype(int)
    df["label_B_with_types"] = (df.is_long & (df.is_inefficient |
                                              (df.n_anomaly_types > 1))).astype(int)
    # The HelpNeed contrast: long but clean effort is "strategic", not stuck.
    df["label_B_strategic"] = (df.is_long & (1 - df.is_inefficient)).astype(int)

    # --- Label C: the continuous target for a survival formulation
    df["label_C_time_to_resolve"] = df.recovery_duration
    df.attrs["long_cut"] = float(long_cut)
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    rows = []
    for name, col in (("A escalated (explicit recovery annotated)", "label_A_escalated"),
                      ("B unproductive (long AND inefficient)", "label_B_unproductive"),
                      ("B' strategic (long but efficient)", "label_B_strategic")):
        pos = int(df[col].sum())
        rows.append(dict(label=name, positives=pos, n=n, positive_rate=pos / n,
                         median_dur_pos=df.loc[df[col] == 1, "recovery_duration"].median(),
                         median_dur_neg=df.loc[df[col] == 0, "recovery_duration"].median()))
    return pd.DataFrame(rows)


def by_stratum(df: pd.DataFrame, tlx: pd.DataFrame) -> pd.DataFrame:
    d = df.merge(tlx[["execution_id", "is_expert"]], on="execution_id", how="left")
    rows = []
    for col, label in (("label_A_escalated", "A escalated"),
                       ("label_B_unproductive", "B unproductive")):
        for who, grp in (("novice trials", d[d.is_expert == 0]),
                         ("expert trials", d[d.is_expert == 1])):
            rows.append(dict(label=label, stratum=who, n=len(grp),
                             positive_rate=grp[col].mean()))
        for t in ANOMALY_TYPES:
            sel = d[d[f"onset_type_{t}"] == 1]
            if len(sel) >= 20:
                rows.append(dict(label=label, stratum=f"type: {t}", n=len(sel),
                                 positive_rate=sel[col].mean()))
    return pd.DataFrame(rows)


def main() -> None:
    events = pd.read_csv(PROCESSED / "anomaly_events.csv")
    segments = pd.read_csv(PROCESSED / "segments.csv")
    tlx = pd.read_csv(PROCESSED / "nasa_tlx.csv")
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")

    eff = episode_efficiency(events, segments)
    df = build_labels(events, eff)
    long_cut = df.attrs["long_cut"]
    df.to_csv(PROCESSED / "struggle_labels.csv", index=False)

    print(f"episodes: {len(df)}   participants: {df.participant_id.nunique()}")
    print(f"'long' cut-point (upper tertile of duration): {long_cut:.2f} s\n")

    comp = summarise(df)
    comp.to_csv(TABLES / "label_comparison.csv", index=False)
    print("=== candidate labels ===")
    print(comp.round(3).to_string(index=False))

    # how much do A and B agree?
    ct = pd.crosstab(df.label_A_escalated, df.label_B_unproductive)
    print("\n=== agreement between A (rows) and B (cols) ===")
    print(ct.to_string())
    both = int(((df.label_A_escalated == 1) & (df.label_B_unproductive == 1)).sum())
    print(f"both positive: {both}   "
          f"Cohen-style overlap of positives: "
          f"{both / max(1, int(df.label_A_escalated.sum()) + int(df.label_B_unproductive.sum()) - both):.2f}")

    print(f"\nlong AND inefficient (B)      : {int(df.label_B_unproductive.sum())}")
    print(f"long BUT efficient (strategic): {int(df.label_B_strategic.sum())}"
          f"  <- these would have been false positives under a duration-only target")

    strat = by_stratum(df, tlx)
    strat.to_csv(TABLES / "label_by_stratum.csv", index=False)
    print("\n=== positive rate by stratum ===")
    print(strat.round(3).to_string(index=False))

    # class balance per participant (LOSO fold viability)
    per_p = df.groupby("participant_id").agg(
        episodes=("label_A_escalated", "size"),
        A_pos=("label_A_escalated", "sum"),
        B_pos=("label_B_unproductive", "sum")).reset_index()
    print("\n=== per participant (LOSO folds) ===")
    print(per_p.to_string(index=False))
    print(f"\nparticipants with zero B positives: {(per_p.B_pos == 0).sum()} / {len(per_p)}")
    print(f"participants with zero A positives: {(per_p.A_pos == 0).sum()} / {len(per_p)}")

    # gaze coverage of the positives - does the biased gaze subset lose them?
    gcol = "g_w10_coverage"
    if gcol in fm.columns:
        m = df.merge(fm[["event_id", gcol]], on="event_id", how="left")
        usable = m[gcol].fillna(0) >= MIN_GAZE_COVERAGE
        print(f"\n=== gaze coverage ===")
        print(f"episodes with usable 10 s pre-onset gaze: {usable.sum()} / {len(m)} "
              f"({usable.mean():.1%})")
        for col, name in (("label_A_escalated", "A"), ("label_B_unproductive", "B")):
            pos = m[col] == 1
            print(f"  label {name}: {int((pos & usable).sum())} of {int(pos.sum())} "
                  f"positives keep gaze ({(pos & usable).sum()/max(1,pos.sum()):.1%})")

    # is the target simply "how far into the trial"? a confound worth knowing
    print("\n=== simple correlates (Spearman) ===")
    for col in ("trial_elapsed_frac", "onset_n_anomaly_types"):
        for lab in ("label_A_escalated", "label_B_unproductive"):
            r = stats.spearmanr(df[col], df[lab])
            print(f"  {lab:24s} vs {col:22s} rho={r.statistic:+.3f} p={r.pvalue:.3g}")

    # ------------------------------------------------------------------ figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].hist(df.recovery_duration, bins=60, color="#4C72B0")
    ax[0].axvline(long_cut, color="#C44E52", ls="--",
                  label=f"'long' cut {long_cut:.1f}s")
    ax[0].set_xlabel("time from onset to resolution (s)"); ax[0].set_yscale("log")
    ax[0].set_title("Label C: time to resolve"); ax[0].legend()

    grp = [df.loc[df.label_B_unproductive == 1, "recovery_duration"],
           df.loc[df.label_B_strategic == 1, "recovery_duration"],
           df.loc[(df.is_long == 0), "recovery_duration"]]
    ax[1].boxplot([np.log1p(g) for g in grp],
                  tick_labels=["unproductive", "strategic\n(long, clean)", "short"])
    ax[1].set_ylabel("log(1 + seconds)")
    ax[1].set_title("Long episodes split into two kinds")

    rates = [df.label_A_escalated.mean(), df.label_B_unproductive.mean(),
             df.label_B_strategic.mean()]
    ax[2].bar(["A escalated", "B unproductive", "B' strategic"], rates,
              color=["#C44E52", "#D9A441", "#6BA368"])
    ax[2].set_ylabel("share of episodes"); ax[2].set_title("Class balance")
    for i, v in enumerate(rates):
        ax[2].text(i, v + 0.005, f"{v:.1%}", ha="center")
    fig.tight_layout(); fig.savefig(FIGURES / "eda_label_overview.png", dpi=150)
    plt.close(fig)

    print(f"\nwrote {PROCESSED/'struggle_labels.csv'}, "
          f"{TABLES/'label_comparison.csv'}, {FIGURES/'eda_label_overview.png'}")


if __name__ == "__main__":
    main()
