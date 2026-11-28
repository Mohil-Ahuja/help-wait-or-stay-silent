import sys
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("results"); C = {"none": "#257de0", "random": "#9c9c9c", "session": "#f47230", "oracle": "#00b894"}
LAB = {"none": "Released model", "random": "Muted at random (same count)", "session": "Our gate (held-out sessions)", "oracle": "Gate with true labels"}
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
for ax, suf, title in zip(axs, ["", "_nodrop"], ["All mistakes", "Without 'drop' mistakes"]):
    d = pd.read_csv(R / f"tables/selfaware_metric{suf}.csv")
    d["rid"] = d.index // 5   # 5 conditions per run, in run order (run names repeat)
    if suf == "":   # random-removal F1 from 37_silence_gate.py (same run order, session gate tau 0.5)
        g = pd.read_csv(R / "tables/silence_gate.csv"); g = g[(g.gate == "session") & (g.tau == 0.5)].reset_index(drop=True)
        ses = d[d.cond == "session"].reset_index(drop=True)
        assert (ses.f1 - g.f1).abs().max() < 1e-6, "run order mismatch"
        d.loc[d.cond == "random", "f1"] = g.rand_f1.values
    else:
        d = d[d.cond != "random"]
    for c in ["random", "none", "oracle", "session"]:
        s = d[d.cond == c]
        ax.scatter(s.f1, s.sas, s=42, color=C[c], edgecolor="white", linewidth=1, label=LAB[c], zorder=3)
    ax.axhline(0, color="#bbbbbb", lw=1, zorder=1)
    ax.set_title(title, loc="left", fontsize=12); ax.set_xlabel("ProAssist benchmark F1")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", zorder=0)
axs[0].set_ylabel("Self-fix-aware score\nP(speak | instructor-fixed) − P(speak | self-fixed)")
axs[0].axhline(0.75, color="#555555", lw=1, ls="--"); axs[0].text(0.36, 0.765, "real instructors ≈ 0.75", fontsize=9, color="#555555")
axs[0].legend(frameon=False, fontsize=9, loc="center left")
fig.suptitle("Same benchmark score, very different behaviour: 38 released ProAssist runs on HoloAssist", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(R / "figures/selfaware_metric.png", dpi=150); print("ok")
