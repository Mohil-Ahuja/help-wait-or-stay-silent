"""RQ3b - the cost term, rebuilt as "how long until the next pause?"

13_policy.py found that adding interruption cost and skill to the forecast did
not improve which errors get caught. The diagnosis: 94% of errors in IMPACT begin
mid-action, so "is now a cheap moment?" is almost always "no" and the cost term
had nearly no variance to work with.

What does vary is how long the worker is from a natural pause. Measured from the
annotations, the wait to the next idle moment is 0 s for a quarter of errors,
2.5 s at the median, but over 26 s for the slowest tenth. That is the quantity a
deferral decision actually needs, and it matches Iqbal & Bailey (2008): how
relevant the message is decides which breakpoint you can afford to wait for.

The policy becomes:
    silent                       the error is unlikely to escalate
    wait for the pause           it may escalate, and a pause is close
    speak now (cue or guide)     it is likely to escalate, or the pause is far off
                                 — cue when the model is unsure, guide when it is not

Evaluated on two axes, not one: escalations caught (does it find the right
errors?) and how much of the help lands at a pause rather than mid-action (is the
help delivered considerately?).

Outputs
    results/tables/deferral_comparison.csv
    results/figures/deferral.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import PROCESSED, TABLES, FIGURES

MAX_WAIT_S = 8.0        # beyond this, waiting is itself a cost: speak now


def wait_to_next_pause() -> pd.DataFrame:
    """Seconds from each error's onset to the next idle (null-action) moment."""
    seg = pd.read_csv(PROCESSED / "segments.csv")
    ev = pd.read_csv(PROCESSED / "anomaly_events.csv")
    rows = []
    for ex, g in seg.groupby("execution_id"):
        idle = g[g.is_null].sort_values("start_frame")
        for _, r in ev[ev.execution_id == ex].iterrows():
            nxt = idle[idle.start_frame >= r.onset_frame]
            rows.append(dict(
                event_id=f"{ex}#{int(r.event_index_in_trial)}",
                wait_s=float(nxt.iloc[0].start_s - r.onset_s) if len(nxt) else np.nan))
    return pd.DataFrame(rows)


def onset_is_mid_action() -> pd.DataFrame:
    """Was the worker mid-action when the error began?

    Delivering immediately only *interrupts* if the hands were busy. 94% of
    onsets fall inside an action segment, but the other 6% are already at an
    idle moment, so counting every immediate delivery as an interruption
    overstates what deferral saves.
    """
    seg = pd.read_csv(PROCESSED / "segments.csv")
    ev = pd.read_csv(PROCESSED / "anomaly_events.csv")
    rows = []
    for ex, g in seg.groupby("execution_id"):
        busy = g[~g.is_null]
        for _, r in ev[ev.execution_id == ex].iterrows():
            spanning = busy[(busy.start_frame <= r.onset_frame)
                            & (busy.end_frame >= r.onset_frame)]
            rows.append(dict(
                event_id=f"{ex}#{int(r.event_index_in_trial)}",
                mid_action=bool(len(spanning))))
    return pd.DataFrame(rows)


def evaluate(action: np.ndarray, y: np.ndarray, wait: np.ndarray,
             mid: np.ndarray) -> dict:
    """action: 0 silent, 1 wait for pause, 2 cue now, 3 guide now."""
    helped = action > 0
    deferred = action == 1
    now = action >= 2
    esc = y == 1
    # help delivered at a pause = deferred cases (they land on an idle moment)
    at_pause = deferred.sum()
    return dict(
        interventions=int(helped.sum()),
        rate=float(helped.mean()),
        caught=int((helped & esc).sum()),
        caught_rate=float(helped[esc].mean()) if esc.any() else np.nan,
        needless=int((helped & ~esc).sum()),
        delivered_at_pause=int(at_pause),
        pct_help_at_pause=float(at_pause / helped.sum()) if helped.any() else np.nan,
        interrupted_mid_action=int((now & mid).sum()),
        mean_delay_s=float(wait[deferred].mean()) if deferred.any() else 0.0,
    )


def main() -> None:
    dec = pd.read_csv(PROCESSED / "policy_decisions_v2.csv")
    dec = dec[dec.p_escalate.notna()].reset_index(drop=True)
    dec = dec.merge(wait_to_next_pause(), on="event_id", how="left")
    dec["wait_s"] = dec.wait_s.fillna(dec.wait_s.max())
    dec = dec.merge(onset_is_mid_action(), on="event_id", how="left")
    dec["mid_action"] = dec.mid_action.fillna(True)

    p = dec.p_escalate.to_numpy()
    y = dec.escalated.to_numpy(int)
    wait = dec.wait_s.to_numpy()
    mid = dec.mid_action.to_numpy(bool)
    sd = dec.model_doubt.to_numpy()
    doubt_hi = np.nanpercentile(sd, 66)

    print(f"episodes {len(dec)} | escalations {y.sum()} ({y.mean():.1%})")
    print(f"wait to next pause: median {np.median(wait):.1f}s, "
          f"{(wait <= 2).mean():.0%} within 2s, {(wait > MAX_WAIT_S).mean():.0%} beyond {MAX_WAIT_S:.0f}s\n")

    rows = []
    for budget in (0.10, 0.20, 0.30, 0.40, 0.50):
        thr = np.quantile(p, 1 - budget)
        helped = p > thr

        # Baseline: speak immediately on every error above the threshold.
        a_now = np.where(helped, 3, 0)
        rows.append(dict(policy="speak now", budget=budget,
                         **evaluate(a_now, y, wait, mid)))

        # Deferral policy: same errors, but wait for a near pause unless the
        # error is both likely to escalate and far from one.
        a_def = np.zeros(len(dec), int)
        can_wait = helped & (wait <= MAX_WAIT_S)
        speak = helped & ~can_wait
        a_def[can_wait] = 1
        a_def[speak & (sd > doubt_hi)] = 2
        a_def[speak & (sd <= doubt_hi)] = 3
        rows.append(dict(policy="wait for a pause", budget=budget,
                         **evaluate(a_def, y, wait, mid)))

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "deferral_comparison.csv", index=False)
    print("=== same errors flagged; different delivery ===")
    print(out[["policy", "budget", "interventions", "caught", "needless",
               "pct_help_at_pause", "interrupted_mid_action", "mean_delay_s"]]
          .round(3).to_string(index=False))

    print("\n=== what deferral buys, at each budget ===")
    for b in (0.10, 0.20, 0.30, 0.40, 0.50):
        n = out[(out.policy == "speak now") & (out.budget == b)].iloc[0]
        d = out[(out.policy == "wait for a pause") & (out.budget == b)].iloc[0]
        print(f"  budget {b:.0%}: identical {int(n.caught)} escalations caught | "
              f"mid-action interruptions {int(n.interrupted_mid_action)} -> "
              f"{int(d.interrupted_mid_action)} "
              f"({1 - d.interrupted_mid_action/max(1,n.interrupted_mid_action):.0%} fewer), "
              f"average delay {d.mean_delay_s:.1f}s")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    nowr = out[out.policy == "speak now"]
    defr = out[out.policy == "wait for a pause"]
    ax[0].plot(nowr.budget, nowr.interrupted_mid_action, "o-", color="#C44E52",
               label="speak immediately")
    ax[0].plot(defr.budget, defr.interrupted_mid_action, "o-", color="#4C72B0",
               label="wait for a pause")
    ax[0].set_xlabel("intervention budget"); ax[0].set_ylabel("mid-action interruptions")
    ax[0].set_title("Interruptions while hands are busy"); ax[0].legend(fontsize=9)

    ax[1].hist(wait, bins=40, color="#4C72B0")
    ax[1].axvline(MAX_WAIT_S, color="#C44E52", ls="--",
                  label=f"wait limit {MAX_WAIT_S:.0f}s")
    ax[1].set_xlabel("seconds from error to the next pause")
    ax[1].set_ylabel("errors"); ax[1].set_title("How far is a natural pause?")
    ax[1].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURES / "deferral.png", dpi=150)
    plt.close(fig)

    print(f"\nwrote {TABLES/'deferral_comparison.csv'} and {FIGURES/'deferral.png'}")


if __name__ == "__main__":
    main()
