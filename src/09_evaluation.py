"""Phase 6.5 - analysis of the three-condition within-subjects human study.

Conditions (Step 5.4): `none`, `fixed`, `adaptive`, each seen by every
participant in a counterbalanced order. Measures per scenario: helpfulness (1-7),
intrusiveness (1-7), timing judgement (too_early / about_right / too_late);
per condition block: a short NASA-TLX; post-experiment: a preference ranking.

Statistics (Step 6.5)
    * Friedman test across the three conditions on participant-level means, with
      a repeated-measures ANOVA reported alongside when sphericity is tenable.
    * Post-hoc Wilcoxon signed-rank on the three pairs, Bonferroni-corrected.
    * Effect sizes: Kendall's W for the omnibus test, matched-pairs rank-biserial
      correlation and Cohen's dz for each pair.
    * Timing judgements and preference rankings by chi-square / Friedman.
    * A counterbalancing check: block position as a predictor of the ratings.

The script runs on `data/human_study/responses.csv`. Passing --simulate writes a
synthetic response file with the same schema so the pipeline can be validated
before any participant is run; it is NOT a substitute for collected data and the
output is clearly marked as simulated.

Outputs
    results/tables/study_descriptives.csv
    results/tables/study_omnibus.csv
    results/tables/study_posthoc.csv
    results/tables/study_preferences.csv
    results/figures/study_conditions.png
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from config import ROOT, TABLES, FIGURES, RANDOM_STATE

STUDY_DIR = ROOT / "data" / "human_study"
RESPONSES = STUDY_DIR / "responses.csv"
CONDITIONS = ["none", "fixed", "adaptive"]
MEASURES = ["helpfulness", "intrusiveness", "timing_ok"]
TIMING_LEVELS = ["too_early", "about_right", "too_late"]

SCHEMA = ["participant_id", "block_position", "condition", "scenario_id",
          "helpfulness", "intrusiveness", "timing_judgment",
          "tlx_block_composite", "preference_rank"]


# ------------------------------------------------------------------ simulation
def simulate(n_participants: int = 24, n_scenarios: int = 8) -> pd.DataFrame:
    """Synthetic responses with the real schema, for pipeline validation only."""
    rng = np.random.default_rng(RANDOM_STATE)
    means = {"none": (2.6, 1.6), "fixed": (4.3, 4.6), "adaptive": (5.3, 2.9)}
    orders = list(itertools.permutations(CONDITIONS))
    rows = []
    for i in range(n_participants):
        pid = f"S{i+1:02d}"
        order = orders[i % len(orders)]
        subj = rng.normal(0, 0.6)
        prefs = sorted(CONDITIONS, key=lambda c: -(means[c][0] - 0.5 * means[c][1]
                                                    + rng.normal(0, 0.8)))
        for pos, cond in enumerate(order, 1):
            mh, mi = means[cond]
            tlx = np.clip(rng.normal({"none": 35, "fixed": 48, "adaptive": 38}[cond], 9), 0, 100)
            for s in range(1, n_scenarios + 1):
                rows.append(dict(
                    participant_id=pid, block_position=pos, condition=cond,
                    scenario_id=f"scenario_{s:02d}",
                    helpfulness=int(np.clip(round(rng.normal(mh + subj, 1.1)), 1, 7)),
                    intrusiveness=int(np.clip(round(rng.normal(mi - 0.3 * subj, 1.1)), 1, 7)),
                    timing_judgment=rng.choice(
                        TIMING_LEVELS,
                        p={"none": [.10, .35, .55], "fixed": [.40, .35, .25],
                           "adaptive": [.15, .70, .15]}[cond]),
                    tlx_block_composite=round(float(tlx), 1),
                    preference_rank=prefs.index(cond) + 1))
    return pd.DataFrame(rows, columns=SCHEMA)


# -------------------------------------------------------------------- analysis
def participant_means(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["timing_ok"] = (d.timing_judgment == "about_right").astype(float)
    agg = (d.groupby(["participant_id", "condition"])
           .agg(helpfulness=("helpfulness", "mean"),
                intrusiveness=("intrusiveness", "mean"),
                timing_ok=("timing_ok", "mean"),
                tlx=("tlx_block_composite", "mean"))
           .reset_index())
    return agg


def kendalls_w(mat: np.ndarray) -> float:
    n, k = mat.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, mat)
    s = ((ranks.sum(axis=0) - ranks.sum() / k) ** 2).sum()
    return float(12 * s / (n ** 2 * (k ** 3 - k)))


def rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def omnibus_and_posthoc(pm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    om, ph = [], []
    for measure in MEASURES + ["tlx"]:
        wide = pm.pivot(index="participant_id", columns="condition",
                        values=measure)[CONDITIONS].dropna()
        if len(wide) < 3:
            continue
        mat = wide.to_numpy(float)
        fr = stats.friedmanchisquare(*mat.T)
        # repeated-measures ANOVA (one-way, within subjects)
        n, k = mat.shape
        gm = mat.mean()
        ss_cond = n * ((mat.mean(axis=0) - gm) ** 2).sum()
        ss_subj = k * ((mat.mean(axis=1) - gm) ** 2).sum()
        ss_tot = ((mat - gm) ** 2).sum()
        ss_err = ss_tot - ss_cond - ss_subj
        df1, df2 = k - 1, (k - 1) * (n - 1)
        F = (ss_cond / df1) / (ss_err / df2) if ss_err > 0 else np.nan
        p_anova = float(stats.f.sf(F, df1, df2)) if np.isfinite(F) else np.nan
        om.append(dict(measure=measure, n_participants=n,
                       friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue),
                       kendalls_w=kendalls_w(mat), rm_anova_F=float(F),
                       rm_anova_df1=df1, rm_anova_df2=df2, rm_anova_p=p_anova,
                       partial_eta_sq=float(ss_cond / (ss_cond + ss_err))
                       if ss_cond + ss_err > 0 else np.nan))
        pairs = list(itertools.combinations(CONDITIONS, 2))
        for a, b in pairs:
            x, yv = wide[a].to_numpy(), wide[b].to_numpy()
            try:
                w = stats.wilcoxon(x, yv)
                stat, p = float(w.statistic), float(w.pvalue)
            except ValueError:
                stat, p = np.nan, 1.0
            diff = x - yv
            dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan
            ph.append(dict(measure=measure, pair=f"{a} vs {b}",
                           mean_a=float(x.mean()), mean_b=float(yv.mean()),
                           wilcoxon_W=stat, p_raw=p,
                           p_bonferroni=min(1.0, p * len(pairs)),
                           rank_biserial=rank_biserial(x, yv), cohens_dz=dz))
    return pd.DataFrame(om), pd.DataFrame(ph)


def preferences(df: pd.DataFrame) -> pd.DataFrame:
    pr = (df.groupby(["participant_id", "condition"]).preference_rank.first()
          .reset_index())
    wide = pr.pivot(index="participant_id", columns="condition",
                    values="preference_rank")[CONDITIONS].dropna()
    rows = []
    for c in CONDITIONS:
        rows.append(dict(condition=c, mean_rank=float(wide[c].mean()),
                         n_ranked_first=int((wide[c] == 1).sum()),
                         pct_ranked_first=float((wide[c] == 1).mean() * 100)))
    out = pd.DataFrame(rows)
    if len(wide) >= 3:
        fr = stats.friedmanchisquare(*wide.to_numpy(float).T)
        out.attrs["friedman_chi2"] = float(fr.statistic)
        out.attrs["friedman_p"] = float(fr.pvalue)
    return out


def counterbalancing_check(df: pd.DataFrame) -> pd.DataFrame:
    d = (df.groupby(["participant_id", "block_position"])
         .helpfulness.mean().reset_index())
    wide = d.pivot(index="participant_id", columns="block_position",
                   values="helpfulness").dropna()
    if wide.shape[1] < 2 or len(wide) < 3:
        return pd.DataFrame()
    fr = stats.friedmanchisquare(*wide.to_numpy(float).T)
    return pd.DataFrame([dict(test="helpfulness by block position",
                              n=len(wide), chi2=float(fr.statistic),
                              p=float(fr.pvalue),
                              note="a null result supports the counterbalancing")])


def timing_table(df: pd.DataFrame) -> pd.DataFrame:
    ct = pd.crosstab(df.condition, df.timing_judgment)
    ct = ct.reindex(index=CONDITIONS,
                    columns=[c for c in TIMING_LEVELS if c in ct.columns],
                    fill_value=0)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    out = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1)
    out.attrs["chi2"], out.attrs["p"] = float(chi2), float(p)
    return out


def main(simulated: bool) -> None:
    if simulated:
        STUDY_DIR.mkdir(parents=True, exist_ok=True)
        df = simulate()
        df.to_csv(STUDY_DIR / "responses_SIMULATED.csv", index=False)
        print("!! SIMULATED DATA - pipeline validation only, not a study result !!\n")
    else:
        if not RESPONSES.is_file():
            raise SystemExit(
                f"no responses at {RESPONSES}.\n"
                f"Collect them with prototype/study.html, or run with --simulate "
                f"to validate the analysis pipeline on synthetic data.")
        df = pd.read_csv(RESPONSES)

    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise SystemExit(f"responses are missing required columns: {missing}")

    pm = participant_means(df)
    desc = (pm.groupby("condition")[["helpfulness", "intrusiveness", "timing_ok", "tlx"]]
            .agg(["mean", "std"]).round(3))
    desc.to_csv(TABLES / "study_descriptives.csv")
    print(f"participants: {df.participant_id.nunique()} | "
          f"scenarios: {df.scenario_id.nunique()} | responses: {len(df)}")
    print("\n=== descriptives (participant means +/- SD) ===")
    print(desc.to_string())

    om, ph = omnibus_and_posthoc(pm)
    om.to_csv(TABLES / "study_omnibus.csv", index=False)
    ph.to_csv(TABLES / "study_posthoc.csv", index=False)
    print("\n=== omnibus tests across the three conditions ===")
    print(om.round(4).to_string(index=False))
    print("\n=== post-hoc pairwise (Bonferroni-corrected) ===")
    print(ph.round(4).to_string(index=False))

    tt = timing_table(df)
    print(f"\n=== timing judgements (% within condition), "
          f"chi2={tt.attrs['chi2']:.2f} p={tt.attrs['p']:.4g} ===")
    print(tt.to_string())

    pref = preferences(df)
    pref.to_csv(TABLES / "study_preferences.csv", index=False)
    print("\n=== preference ranking (1 = most preferred) ===")
    print(pref.round(3).to_string(index=False))
    if "friedman_p" in pref.attrs:
        print(f"Friedman on ranks: chi2={pref.attrs['friedman_chi2']:.2f} "
              f"p={pref.attrs['friedman_p']:.4g}")

    cb = counterbalancing_check(df)
    if len(cb):
        print("\n=== counterbalancing check ===")
        print(cb.round(4).to_string(index=False))

    # --------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, measure, label in zip(
            axes, ["helpfulness", "intrusiveness", "timing_ok"],
            ["Perceived helpfulness (1-7)", "Perceived intrusiveness (1-7)",
             "Timing judged 'about right' (share)"]):
        wide = pm.pivot(index="participant_id", columns="condition",
                        values=measure)[CONDITIONS]
        m, sd = wide.mean(), wide.std()
        ax.bar(CONDITIONS, m, yerr=sd, capsize=4,
               color=["#B0B0B0", "#4C72B0", "#C44E52"])
        for i, c in enumerate(CONDITIONS):
            ax.scatter(np.full(len(wide), i) + np.random.default_rng(0)
                       .normal(0, 0.05, len(wide)), wide[c], s=12,
                       color="k", alpha=0.35, zorder=3)
        ax.set_title(label, fontsize=10)
    title = "Human study: three intervention conditions"
    if simulated:
        title += "  [SIMULATED DATA]"
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(FIGURES / "study_conditions.png", dpi=150)
    plt.close(fig)
    print(f"\nwrote study tables to {TABLES} and "
          f"{FIGURES/'study_conditions.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true",
                    help="validate the pipeline on synthetic responses")
    main(ap.parse_args().simulate)
