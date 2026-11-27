"""Phase 4.2-4.4 - the Ramnauth-grounded intervention policy.

The decision to intervene follows "To Help or Not to Help?" (Ramnauth, Brscic &
Scassellati, 2026), which makes the appropriateness of help a function of human
skill (s_h), system skill (s_r), the utility of helping (U) and its cost (C). We
operationalise all four from IMPACT signals that already exist in the Phase 2
feature matrix - no new features and no new data collection.

    U    calibrated burden score, the train-fold percentile rank of the
         predicted recovery duration (Phase 4.1)
    C    equal-weighted mean of three costs of interrupting, each in [0, 1]
           focus    1 - normalised pre-onset fixation dispersion
                    (tight, undispersed gaze = deep focus = costlier to break)
           phase    1 if the onset falls inside an atomic action, else 0
           load     normalised prior-trial NASA-TLX composite
    s_h  participant skill from their own *previous* trials: fast prior
         recoveries and a low prior anomaly rate both raise skill
    s_r  fixed system skill; the prototype offers text cues, not physical help

    NB = U * s_r - C * s_h

    NB <  0    Silent           cost outweighs utility; let the worker self-correct
    0 <= NB < T Subtle cue      marginal net benefit; brief non-intrusive hint
    NB >= T    Active guidance  clear net benefit; explicit guidance

Every normaliser, tertile cut-point and the threshold T are fitted on the
training fold only and applied to the held-out participant, so no held-out
information reaches its own decision. T is grid-searched to minimise
    w_miss * P(silent | truly High) + w_fa * P(guidance | truly Low).

Outputs
    results/tables/policy_simulation.csv     adaptive vs fixed, per fold + pooled
    results/tables/policy_decisions.csv      per-event U, C, s_h, NB, action
    results/tables/policy_sensitivity.csv    cost weights and s_r sweep
    results/figures/policy_actions.png, policy_sensitivity.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).parent))
from config import (FEATURES, PROCESSED, TABLES, FIGURES, TARGET,
                    SYSTEM_SKILL_DEFAULT, PRIMARY_WINDOW_S)
from modeling import make_models, loso_splits

ACTIONS = ["silent", "cue", "guidance"]
W_MISS, W_FA = 2.0, 1.0        # a missed high-burden event costs twice a false alarm
T_GRID = np.round(np.arange(0.02, 0.60, 0.01), 3)


# ------------------------------------------------------------------ utilities
def _rank_norm(train_vals: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Percentile rank of `vals` within the training distribution, in [0, 1]."""
    t = np.sort(train_vals[np.isfinite(train_vals)])
    if len(t) == 0:
        return np.full(len(vals), 0.5)
    out = np.searchsorted(t, vals, side="right") / len(t)
    return np.where(np.isfinite(vals), out, 0.5)      # neutral when unobservable


def cost_components(fm: pd.DataFrame, tr: np.ndarray, te: np.ndarray) -> dict:
    disp_col = f"g_w{int(PRIMARY_WINDOW_S)}_fixation_dispersion"
    if disp_col in fm.columns:
        d_tr = fm[disp_col].to_numpy(float)[tr]
        d_te = fm[disp_col].to_numpy(float)[te]
        focus = 1.0 - _rank_norm(d_tr, d_te)          # low dispersion -> high focus
        observed = np.isfinite(d_te)
    else:
        focus = np.full(len(te), 0.5)
        observed = np.zeros(len(te), bool)
    phase = fm["p_mid_action"].to_numpy(float)[te]
    load_tr = fm["w_prior_trial_tlx_composite"].to_numpy(float)[tr]
    load = _rank_norm(load_tr, fm["w_prior_trial_tlx_composite"].to_numpy(float)[te])
    return {"focus": focus, "phase": phase, "load": load, "focus_observed": observed}


def human_skill(fm: pd.DataFrame, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """s_h in [0, 1]: fast prior recoveries and few prior anomalies = skilled."""
    rec_tr = fm["h_prior_mean_recovery"].to_numpy(float)[tr]
    rec = 1.0 - _rank_norm(rec_tr, fm["h_prior_mean_recovery"].to_numpy(float)[te])
    rate_tr = fm["h_prior_anomaly_rate_per_min"].to_numpy(float)[tr]
    rate = 1.0 - _rank_norm(rate_tr, fm["h_prior_anomaly_rate_per_min"].to_numpy(float)[te])
    return 0.5 * rec + 0.5 * rate


def decide(nb: np.ndarray, t: float) -> np.ndarray:
    a = np.full(len(nb), 1)                # cue
    a[nb < 0] = 0                          # silent
    a[nb >= t] = 2                         # guidance
    return a


def tune_threshold(nb_tr: np.ndarray, cls_tr: np.ndarray) -> float:
    best_t, best_cost = T_GRID[0], np.inf
    high, low = cls_tr == 2, cls_tr == 0
    for t in T_GRID:
        a = decide(nb_tr, t)
        miss = (a[high] == 0).mean() if high.any() else 0.0
        fa = (a[low] == 2).mean() if low.any() else 0.0
        cost = W_MISS * miss + W_FA * fa
        if cost < best_cost:
            best_cost, best_t = cost, t
    return float(best_t)


def score_actions(actions: np.ndarray, cls: np.ndarray) -> dict:
    high, low, med = cls == 2, cls == 0, cls == 1
    n = len(cls)
    return dict(
        n=n,
        interventions=int((actions > 0).sum()),
        intervention_rate=float((actions > 0).mean()),
        guidance_rate=float((actions == 2).mean()),
        silent_rate=float((actions == 0).mean()),
        unnecessary_avoided=int((low & (actions == 0)).sum()),
        unnecessary_avoided_rate=float((actions[low] == 0).mean()) if low.any() else np.nan,
        missed_high=int((high & (actions == 0)).sum()),
        missed_high_rate=float((actions[high] == 0).mean()) if high.any() else np.nan,
        correct_escalation=int((high & (actions == 2)).sum()),
        correct_escalation_rate=float((actions[high] == 2).mean()) if high.any() else np.nan,
        false_alarm_on_low=int((low & (actions == 2)).sum()),
        false_alarm_rate=float((actions[low] == 2).mean()) if low.any() else np.nan,
        medium_cue_rate=float((actions[med] == 1).mean()) if med.any() else np.nan,
        weighted_cost=float(W_MISS * ((actions[high] == 0).mean() if high.any() else 0)
                            + W_FA * ((actions[low] == 2).mean() if low.any() else 0)),
    )


# ------------------------------------------------------------------ main pass
def run_policy(fm: pd.DataFrame, feats: list[str], s_r: float,
               w_focus: float = 1 / 3, w_phase: float = 1 / 3,
               w_load: float = 1 / 3, collect: bool = False):
    y = fm[TARGET].to_numpy(float)
    X = fm[feats].apply(pd.to_numeric, errors="coerce")
    reg = make_models()["xgboost"]
    per_fold, rows = [], []

    for pid, tr, te in loso_splits(fm):
        q1, q2 = np.quantile(y[tr], [1 / 3, 2 / 3])
        cls_tr, cls_te = np.digitize(y[tr], [q1, q2]), np.digitize(y[te], [q1, q2])

        m = clone(reg)
        m.fit(X.iloc[tr], np.log1p(y[tr]))
        p_tr = np.clip(np.expm1(m.predict(X.iloc[tr])), 0, None)
        p_te = np.clip(np.expm1(m.predict(X.iloc[te])), 0, None)
        U_te = _rank_norm(p_tr, p_te)
        U_tr = _rank_norm(p_tr, p_tr)

        c_te = cost_components(fm, tr, te)
        c_tr = cost_components(fm, tr, tr)
        C_te = w_focus * c_te["focus"] + w_phase * c_te["phase"] + w_load * c_te["load"]
        C_tr = w_focus * c_tr["focus"] + w_phase * c_tr["phase"] + w_load * c_tr["load"]
        sh_te, sh_tr = human_skill(fm, tr, te), human_skill(fm, tr, tr)

        nb_tr = U_tr * s_r - C_tr * sh_tr
        nb_te = U_te * s_r - C_te * sh_te
        T = tune_threshold(nb_tr, cls_tr)

        adaptive = decide(nb_te, T)
        fixed = np.full(len(te), 2)              # fixed timing: guidance every time
        cue_always = np.full(len(te), 1)
        burden_only = np.where(U_te >= 2 / 3, 2, np.where(U_te >= 1 / 3, 1, 0))

        for name, a in (("adaptive", adaptive), ("fixed_guidance", fixed),
                        ("fixed_cue", cue_always), ("burden_threshold_only", burden_only)):
            per_fold.append(dict(fold=pid, policy=name, threshold_T=T,
                                 **score_actions(a, cls_te)))
        if collect:
            for i, ev_i in enumerate(te):
                rows.append(dict(
                    event_id=fm.event_id.iloc[ev_i], fold=pid,
                    participant_id=fm.participant_id.iloc[ev_i],
                    execution_id=fm.execution_id.iloc[ev_i],
                    onset_s=float(fm.onset_s.iloc[ev_i]),
                    y_true=float(y[ev_i]), y_pred=float(p_te[i]),
                    true_class=int(cls_te[i]), U=float(U_te[i]), C=float(C_te[i]),
                    cost_focus=float(c_te["focus"][i]),
                    cost_phase=float(c_te["phase"][i]),
                    cost_load=float(c_te["load"][i]),
                    focus_observed=bool(c_te["focus_observed"][i]),
                    s_h=float(sh_te[i]), s_r=float(s_r), NB=float(nb_te[i]),
                    threshold_T=T, action=ACTIONS[adaptive[i]],
                    action_fixed=ACTIONS[fixed[i]],
                    action_burden_only=ACTIONS[burden_only[i]]))
    return pd.DataFrame(per_fold), pd.DataFrame(rows)


def pooled_from_decisions(dec: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, col in (("adaptive", "action"), ("fixed_guidance", "action_fixed"),
                      ("burden_threshold_only", "action_burden_only")):
        a = dec[col].map({k: i for i, k in enumerate(ACTIONS)}).to_numpy()
        out.append(dict(policy=name, **score_actions(a, dec.true_class.to_numpy())))
    return pd.DataFrame(out)


def main() -> None:
    fm = pd.read_csv(FEATURES / "feature_matrix.csv")
    groups = json.loads((FEATURES / "feature_groups.json").read_text())
    feats = [c for c in groups["C_full"] if c in fm.columns]

    folds, dec = run_policy(fm, feats, SYSTEM_SKILL_DEFAULT, collect=True)
    folds.to_csv(TABLES / "policy_simulation.csv", index=False)
    dec.to_csv(TABLES / "policy_decisions.csv", index=False)

    pooled = pooled_from_decisions(dec)
    print(f"=== policy simulation on IMPACT (s_r = {SYSTEM_SKILL_DEFAULT}, "
          f"w_miss={W_MISS}, w_fa={W_FA}) ===")
    print(pooled[["policy", "n", "intervention_rate", "guidance_rate",
                  "unnecessary_avoided", "unnecessary_avoided_rate",
                  "missed_high", "missed_high_rate", "correct_escalation",
                  "correct_escalation_rate", "false_alarm_on_low",
                  "weighted_cost"]].round(3).to_string(index=False))

    print("\nadaptive action mix by true burden class:")
    print(pd.crosstab(dec.true_class.map({0: "Low", 1: "Medium", 2: "High"}),
                      dec.action, normalize="index").round(3).to_string())
    print(f"\ntuned threshold T per fold: "
          f"{sorted(folds[folds.policy=='adaptive'].threshold_T.unique().tolist())}")

    # --- the interesting HTI case: high utility held back by a high cost
    held = dec[(dec.U >= 0.66) & (dec.action == "silent")]
    esc = dec[(dec.U >= 0.66) & (dec.action == "guidance")]
    print(f"\nhigh-utility events (U >= 0.66): {(dec.U >= 0.66).sum()}")
    print(f"  held back by cost/skill (silent): {len(held)}")
    if len(held):
        print(f"    mean C {held.C.mean():.3f} vs {esc.C.mean():.3f} for escalated; "
              f"mean s_h {held.s_h.mean():.3f} vs {esc.s_h.mean():.3f}")
        print(f"    of these, actually High burden: {(held.true_class==2).sum()} "
              f"/ {len(held)}")

    # ----------------------------------------------------------- sensitivity
    sens = []
    weight_sets = {
        "equal (1/3,1/3,1/3)": (1 / 3, 1 / 3, 1 / 3),
        "focus-heavy (0.6,0.2,0.2)": (0.6, 0.2, 0.2),
        "phase-heavy (0.2,0.6,0.2)": (0.2, 0.6, 0.2),
        "load-heavy (0.2,0.2,0.6)": (0.2, 0.2, 0.6),
        "no-gaze (0,0.5,0.5)": (0.0, 0.5, 0.5),
    }
    for label, (wf, wp, wl) in weight_sets.items():
        f, d = run_policy(fm, feats, SYSTEM_SKILL_DEFAULT, wf, wp, wl, collect=True)
        s = pooled_from_decisions(d)
        r = s[s.policy == "adaptive"].iloc[0].to_dict()
        sens.append(dict(sweep="cost_weights", setting=label,
                         s_r=SYSTEM_SKILL_DEFAULT, **r))
    for s_r in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        f, d = run_policy(fm, feats, s_r, collect=True)
        s = pooled_from_decisions(d)
        r = s[s.policy == "adaptive"].iloc[0].to_dict()
        sens.append(dict(sweep="system_skill", setting=f"s_r={s_r}", s_r=s_r, **r))

    sd = pd.DataFrame(sens)
    sd.to_csv(TABLES / "policy_sensitivity.csv", index=False)
    print("\n=== sensitivity analysis ===")
    print(sd[["sweep", "setting", "intervention_rate", "missed_high_rate",
              "correct_escalation_rate", "false_alarm_rate", "weighted_cost"]]
          .round(3).to_string(index=False))

    # ----------------------------------------------------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ct = pd.crosstab(dec.true_class.map({0: "Low", 1: "Medium", 2: "High"}),
                     dec.action, normalize="index")
    ct = ct.reindex(index=["Low", "Medium", "High"],
                    columns=[a for a in ACTIONS if a in ct.columns], fill_value=0)
    ct.plot(kind="bar", stacked=True, ax=ax[0],
            color=["#B0B0B0", "#4C72B0", "#C44E52"])
    ax[0].set_xlabel("true burden class"); ax[0].set_ylabel("share of events")
    ax[0].set_title("Adaptive policy action mix"); ax[0].legend(title="action")
    ax[0].tick_params(axis="x", rotation=0)
    sc = ax[1].scatter(dec.C * dec.s_h, dec.U * dec.s_r, c=dec.NB, cmap="coolwarm",
                       s=10, alpha=0.7)
    lim = [0, max((dec.C * dec.s_h).max(), (dec.U * dec.s_r).max()) * 1.05]
    ax[1].plot(lim, lim, "k--", lw=1, label="NB = 0")
    ax[1].set_xlabel("cost side  C * s_h"); ax[1].set_ylabel("utility side  U * s_r")
    ax[1].set_title("Ramnauth decision plane"); ax[1].legend()
    fig.colorbar(sc, ax=ax[1], label="net benefit NB")
    fig.tight_layout(); fig.savefig(FIGURES / "policy_actions.png", dpi=150)
    plt.close(fig)

    srs = sd[sd.sweep == "system_skill"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(srs.s_r, srs.missed_high_rate, "o-", label="missed high-burden")
    ax.plot(srs.s_r, srs.false_alarm_rate, "s-", label="false alarm on low")
    ax.plot(srs.s_r, srs.intervention_rate, "^-", label="intervention rate")
    ax.set_xlabel("system skill  s_r"); ax.set_ylabel("rate")
    ax.set_title("Policy sensitivity to system skill"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "policy_sensitivity.png", dpi=150)
    plt.close(fig)

    print(f"\nwrote {TABLES/'policy_simulation.csv'}, "
          f"{TABLES/'policy_decisions.csv'}, {TABLES/'policy_sensitivity.csv'}")


if __name__ == "__main__":
    main()
