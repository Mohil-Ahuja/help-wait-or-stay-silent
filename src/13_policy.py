"""RQ3 - the help policy: whether, when and how to intervene.

Implements Ramnauth's framework as published - help when its value exceeds its
cost - with Horvitz's principle 8 deciding how forceful the help is.

    value  V = P(this error escalates)             from the forecast (RQ1)
    cost   C = a*interruption cost + b*social cost
               interruption cost: mid-action is dear, a step boundary is cheap
                                  (Bailey & Iqbal 2008: workload dips at boundaries)
               social cost:       rises with the worker's skill - helping a capable
                                  worker risks self-threat (Harari & Amir 2025) and
                                  costs them the chance to learn (Keith & Frese 2008)
    help if V > lambda * C,  lambda swept to trace the whole trade-off

SKILL COMES FROM BEHAVIOUR, NOT GAZE. RQ2 (12_skill_from_gaze.py) found gaze does
not recover the expert/novice distinction here: only 2 of 7 features moved the way
the expertise literature predicts. A worker's own escalation rate over their prior
trials does: it separates experts from novices at the participant level (medians
0.008 vs 0.132, p = 0.025) and predicts their next trial (rho = +0.27, p = 0.014).
Skill is therefore estimated from prior trials only, which is also what a deployed
system would have.

Uncertainty is measured by bagging: each fold fits several models on bootstrap
resamples, and the spread of their predictions is the model's own doubt. Where
doubt is high, the policy prefers a cue to explicit guidance.

Outputs
    data/processed/policy_decisions_v2.csv
    results/tables/policy_tradeoff.csv
    results/tables/policy_comparison.csv
    results/figures/policy_tradeoff.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, FEATURES, TABLES, FIGURES, RANDOM_STATE

N_BAG = 8                       # models per fold, for the uncertainty estimate
# Probabilities sit near the 10.7% base rate while costs are ~0.2-1.0, so the
# decision only bites for small lambda. A log grid covers that region finely
# instead of wasting the sweep where the policy never helps.
LAMBDAS = np.unique(np.round(np.geomspace(0.002, 1.5, 160), 5))
W_INTERRUPT, W_SOCIAL = 0.5, 0.5

# Interruption cost by where the error falls in the task structure.
COST_MID_ACTION = 1.0           # worst moment: hands committed
COST_BETWEEN_ACTIONS = 0.5
COST_AT_STEP_BOUNDARY = 0.2     # cheapest: a natural pause


def bagged_oof(df: pd.DataFrame, cols: list[str], y: np.ndarray):
    """Out-of-fold mean probability and its spread, holding out each participant."""
    from xgboost import XGBClassifier
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    mean = np.full(len(df), np.nan)
    sd = np.full(len(df), np.nan)
    rng = np.random.default_rng(RANDOM_STATE)
    for tr, te in LeaveOneGroupOut().split(X, y, df.participant_id):
        if len(np.unique(y[tr])) < 2:
            continue
        preds = []
        for k in range(N_BAG):
            boot = rng.choice(tr, size=len(tr), replace=True)
            if len(np.unique(y[boot])) < 2:
                boot = tr
            m = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8,
                              random_state=RANDOM_STATE + k, n_jobs=-1,
                              tree_method="hist", eval_metric="logloss")
            m.fit(X.iloc[boot], y[boot])
            preds.append(m.predict_proba(X.iloc[te])[:, 1])
        P = np.vstack(preds)
        mean[te] = P.mean(axis=0)
        sd[te] = P.std(axis=0)
    return mean, sd


def interruption_cost(df: pd.DataFrame) -> np.ndarray:
    """Where in the task structure the error lands."""
    mid = df.get("p_mid_action", pd.Series(0, index=df.index)).fillna(0).to_numpy()
    step_elapsed = df.get("p_step_elapsed_time", pd.Series(np.nan, index=df.index)).to_numpy()
    near_step = np.isfinite(step_elapsed) & (step_elapsed < 2.0)   # just past a step edge
    cost = np.where(mid == 1, COST_MID_ACTION, COST_BETWEEN_ACTIONS)
    cost = np.where(near_step & (mid == 0), COST_AT_STEP_BOUNDARY, cost)
    return cost


def prior_skill(df: pd.DataFrame, labels: pd.DataFrame, order: pd.DataFrame) -> np.ndarray:
    """Skill in [0,1] from the worker's own earlier trials: fewer escalations = more skill.

    Uses only trials that came before the one an episode belongs to, so nothing
    from the present or future leaks in.
    """
    rank = dict(zip(order.execution_id, order.session_rank))
    part = dict(zip(order.execution_id, order.participant_id))
    lab = labels[["execution_id", "label_A_escalated"]].copy()
    lab["rank"] = lab.execution_id.map(rank)
    lab["participant_id"] = lab.execution_id.map(part)

    out = np.full(len(df), np.nan)
    for i, ex in enumerate(df.execution_id.to_numpy()):
        p, r = part.get(ex), rank.get(ex)
        if p is None or r is None:
            continue
        prior = lab[(lab.participant_id == p) & (lab["rank"] < r)]
        if len(prior) >= 5:                       # need a little history to judge
            out[i] = 1.0 - prior.label_A_escalated.mean()
    # people with no history yet sit at the population average
    out[~np.isfinite(out)] = np.nanmean(out) if np.isfinite(out).any() else 0.5
    return out


def score(action: np.ndarray, y: np.ndarray) -> dict:
    """action: 0 silent, 1 wait, 2 cue, 3 guide. Anything above 0 is help."""
    helped = action > 0
    esc = y == 1
    return dict(
        intervention_rate=float(helped.mean()),
        missed_escalations=int((esc & ~helped).sum()),
        missed_rate=float((~helped[esc]).mean()) if esc.any() else np.nan,
        needless_interruptions=int((~esc & helped).sum()),
        needless_rate=float(helped[~esc].mean()) if (~esc).any() else np.nan,
        caught_escalations=int((esc & helped).sum()),
        caught_rate=float(helped[esc].mean()) if esc.any() else np.nan,
        help_appropriateness=float(((helped & esc) | (~helped & ~esc)).mean()),
        deferred=int((action == 1).sum()), cued=int((action == 2).sum()),
        guided=int((action == 3).sum()),
    )


def main() -> None:
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    labels = pd.read_csv(PROCESSED / "struggle_labels.csv")
    order = pd.read_csv(PROCESSED / "trial_order.csv")
    import json
    groups = json.loads((FEATURES / "feature_groups.json").read_text())

    df = fm.merge(labels[["event_id", "label_A_escalated"]], on="event_id", how="inner")
    y = df.label_A_escalated.to_numpy(int)
    cols = [c for c in groups["A_procedural"] if c in df.columns]
    print(f"episodes {len(df)} | escalations {y.sum()} ({y.mean():.1%}) | features {len(cols)}")

    print(f"\nfitting {N_BAG} bagged models per fold, 13 folds ...")
    p, sd = bagged_oof(df, cols, y)
    ok = np.isfinite(p)
    print(f"out-of-fold predictions for {ok.sum()} episodes; "
          f"mean model spread {np.nanmean(sd):.3f}")

    c_int = interruption_cost(df)
    s_h = prior_skill(df, labels, order)
    C = W_INTERRUPT * c_int + W_SOCIAL * s_h
    doubt_hi = np.nanpercentile(sd[ok], 66)
    urgent = np.nanpercentile(p[ok], 66)

    dec = df[["event_id", "participant_id", "execution_id", "onset_s"]].copy()
    dec["escalated"] = y
    dec["p_escalate"] = p
    dec["model_doubt"] = sd
    dec["interruption_cost"] = c_int
    dec["skill"] = s_h
    dec["cost"] = C

    # ---- sweep lambda: the price we put on interrupting -----------------------
    rows = []
    for lam in LAMBDAS:
        help_ = ok & (p > lam * C)
        action = np.zeros(len(df), int)
        # help warranted -> guide if confident, cue if doubtful;
        # not urgent and a bad moment -> wait for the next boundary
        guide = help_ & (sd <= doubt_hi)
        cue = help_ & (sd > doubt_hi)
        action[cue] = 2
        action[guide] = 3
        wait = help_ & (c_int == COST_MID_ACTION) & (p < urgent)
        action[wait] = 1
        rows.append(dict(policy="adaptive", lam=float(lam), **score(action[ok], y[ok])))
    sweep = pd.DataFrame(rows)

    # ---- baselines ------------------------------------------------------------
    base = []
    always = np.full(ok.sum(), 3)
    base.append(dict(policy="always help", lam=np.nan, **score(always, y[ok])))
    never = np.zeros(ok.sum(), int)
    base.append(dict(policy="never help", lam=np.nan, **score(never, y[ok])))
    for q in (0.5, 0.66, 0.8):
        thr = np.nanquantile(p[ok], q)
        a = np.where(p[ok] > thr, 3, 0)
        base.append(dict(policy=f"forecast threshold (top {int((1-q)*100)}%)",
                         lam=np.nan, **score(a, y[ok])))
    basedf = pd.DataFrame(base)

    sweep.to_csv(TABLES / "policy_tradeoff.csv", index=False)
    basedf.to_csv(TABLES / "policy_comparison.csv", index=False)
    dec.to_csv(PROCESSED / "policy_decisions_v2.csv", index=False)

    print("\n=== baselines ===")
    print(basedf[["policy", "intervention_rate", "missed_escalations",
                  "needless_interruptions", "caught_escalations"]].round(3).to_string(index=False))

    print("\n=== adaptive policy at selected prices of interruption ===")
    pick = sweep[sweep.lam.isin([0.2, 0.5, 1.0, 1.5, 2.0])]
    print(pick[["lam", "intervention_rate", "caught_escalations", "missed_escalations",
                "needless_interruptions",
                "deferred", "cued", "guided"]].round(3).to_string(index=False))

    # ---- the real test: at the SAME intervention budget, who catches more? ----
    # A policy is only better if it buys more caught escalations for the same
    # number of interruptions. We compare the two operating curves directly.
    print("\n=== matched budgets: escalations caught at equal intervention rate ===")
    cmp_rows = []
    for budget in (0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        thr = np.nanquantile(p[ok], 1 - budget)
        a_thr = np.where(p[ok] > thr, 3, 0)
        s_thr = score(a_thr, y[ok])
        j = (sweep.intervention_rate - budget).abs().idxmin()
        s_ad = sweep.loc[j]
        cmp_rows.append(dict(
            budget=budget,
            threshold_caught=s_thr["caught_escalations"],
            adaptive_caught=int(s_ad.caught_escalations),
            adaptive_rate_actual=float(s_ad.intervention_rate),
            delta=int(s_ad.caught_escalations) - s_thr["caught_escalations"]))
    cdf = pd.DataFrame(cmp_rows)
    cdf.to_csv(TABLES / "policy_matched_budget.csv", index=False)
    print(cdf.round(3).to_string(index=False))
    better = int((cdf.delta > 0).sum())
    print(f"\nadaptive catches more at {better} of {len(cdf)} budgets; "
          f"mean difference {cdf.delta.mean():+.1f} escalations")

    # ---- figure ---------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(sweep.needless_interruptions, sweep.caught_escalations, "-", color="#4C72B0",
               label="adaptive (sweeping the price of interrupting)")
    for _, r in basedf.iterrows():
        ax[0].scatter(r.needless_interruptions, r.caught_escalations, s=70, zorder=3,
                      label=r.policy)
    ax[0].set_xlabel("needless interruptions"); ax[0].set_ylabel("escalations caught")
    ax[0].set_title("What each policy buys"); ax[0].legend(fontsize=8)

    ax[1].plot(sweep.lam, sweep.intervention_rate, label="intervention rate")
    ax[1].plot(sweep.lam, sweep.missed_rate, label="missed escalations")
    ax[1].plot(sweep.lam, sweep.needless_rate, label="needless interruption rate")
    ax[1].set_xlabel("lambda — how dearly we price interrupting")
    ax[1].set_ylabel("rate"); ax[1].set_title("Sensitivity"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "policy_tradeoff.png", dpi=150)
    plt.close(fig)

    print(f"\nwrote {TABLES/'policy_tradeoff.csv'}, {TABLES/'policy_comparison.csv'}, "
          f"{FIGURES/'policy_tradeoff.png'}")


if __name__ == "__main__":
    main()
