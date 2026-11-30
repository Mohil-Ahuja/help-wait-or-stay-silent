"""Check every number the final deck states against the result tables. python -I verify.py <project root>
Each line: claim on the deck · value recomputed from the source · OK / MISMATCH."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

R = Path(sys.argv[1]); T = R / "results" / "tables"; bad = 0


def chk(claim, shown, got, tol, src):
    global bad
    ok = abs(shown - got) <= tol
    bad += (not ok)
    print(f"{'OK ' if ok else 'MISMATCH'}  {claim:<62s} deck {shown:<8g} source {got:<10.4f} {src}")


def sasmean(fn, cond="session"):
    d = pd.read_csv(T / fn); return d[d.cond == cond].sas.mean()


def wins(fn):
    b = pd.read_csv(T / fn.replace("selfaware_metric", "selfaware_metric_boot")) if (T / fn.replace("selfaware_metric", "selfaware_metric_boot")).exists() else None
    return b


# --- metric (sheet 07)
m = pd.read_csv(T / "selfaware_metric_causal1.csv")
for c, v in (("none", 0.01), ("random", 0.01), ("session", 0.28), ("oracle", 0.59)):
    chk(f"SAS mean, {c}", v, m[m.cond == c].sas.mean(), 0.005, "selfaware_metric_causal1.csv")
chk("runs in the metric", 38, int((m.cond == "none").sum()), 0, "selfaware_metric_causal1.csv")
b = pd.read_csv(T / "selfaware_metric_boot_causal1.csv")
print("   boot columns:", list(b.columns)[:12])
# --- deployability (sheet 08)
for fn, cond, v, lab in (("selfaware_metric_causal1.csv", "session", 0.283, "headline gate"),
                         ("selfaware_metric_causal1_p_recognised.csv", "session", 0.195, "gate on video-recognised actions"),
                         ("selfaware_metric_causal1_noise20.csv", "session", 0.183, "20% scrambled"),
                         ("selfaware_metric_causal1_noise40.csv", "session", 0.167, "40% scrambled"),
                         ("selfaware_metric_causal1_nodrop.csv", "session", 0.162, "no drop"),
                         ("selfaware_metric_causal1.csv", "task", 0.194, "unseen task types"),
                         ("selfaware_metric_causal1_nodrop.csv", "task", 0.011, "unseen tasks no drop"),
                         ("selfaware_metric_causal2_nodrop.csv", "task", 0.177, "unseen tasks no drop + history"),
                         ("selfaware_metric_post1_causal1.csv", "session", 0.26, "window 1 s"),
                         ("selfaware_metric_post5_causal1.csv", "session", 0.29, "window 5 s"),
                         ("selfaware_metric_tau0.3_causal1.csv", "session", 0.23, "threshold 0.3"),
                         ("selfaware_metric_tau0.7_causal1.csv", "session", 0.23, "threshold 0.7")):
    chk(f"SAS {lab}", v, sasmean(fn, cond), 0.006, fn)
chk("F1 released (sheet 07)", 0.514, pd.read_csv(T / "data_fix_benchmark.csv").query("reference=='none'").f1_released.mean(), 0.0006, "data_fix_benchmark.csv")
chk("F1 gate", 0.502, pd.read_csv(T / "data_fix_benchmark.csv").query("reference=='none'").f1_gate.mean(), 0.0006, "data_fix_benchmark.csv")
# --- analysis 1 (sheet 05)
h = pd.read_csv(T / "headroom_summary.csv").set_index(["group", "bound"])
chk("ceiling 18% of task time", 18, 100 * h.loc[("all", "loose"), "share_of_task_time"], 0.5, "headroom_summary.csv")
chk("ceiling CI low 11%", 11, 100 * h.loc[("all", "loose"), "ci_low"], 0.5, "headroom_summary.csv")
chk("ceiling CI high 25%", 25, 100 * h.loc[("all", "loose"), "ci_high"], 0.5, "headroom_summary.csv")
chk("ceiling experts 4%", 4, 100 * h.loc[("expert", "loose"), "share_of_task_time"], 0.5, "headroom_summary.csv")
e = pd.read_csv(T / "holo_efficacy_summary.csv"); print("   efficacy summary:\n", e.head(6).to_string())
be = pd.read_csv(T / "breakeven_rule.csv").set_index("group")
for g, v in (("IMPACT expert", 0.6), ("IMPACT novice, practised", 1.0), ("IMPACT novice, new task-variant", 1.7), ("Assembly101 all", 2.8)):
    chk(f"break-even x0.28, {g}", v, 0.28 * be.loc[g, "breakeven_c_eff1"], 0.05, "breakeven_rule.csv")
# --- audit (sheet 06)
a = pd.read_csv(T / "proassist_audit_filtered_by_who.csv").set_index("mistakes")
chk("instructors correct instructor-fixed 78%", 78, 100 * a.loc["instructor-corrected", "real_instructor_corrects"], 0.5, "audit by_who")
chk("instructors correct self-fixed 3%", 3, 100 * a.loc["self-corrected", "real_instructor_corrects"], 0.5, "audit by_who")
chk("training data instructor-fixed 33%", 33, 100 * a.loc["instructor-corrected", "synthetic_corrects"], 0.5, "audit by_who")
chk("training data self-fixed 34%", 34, 100 * a.loc["self-corrected", "synthetic_corrects"], 0.5, "audit by_who")
chk("median synthetic latency on self-fixed 0.34 s", 0.34, a.loc["self-corrected", "syn_median_latency"], 0.005, "audit by_who")
chk("median real latency on self-fixed 3 s", 3.0, a.loc["self-corrected", "real_median_latency"], 0.05, "audit by_who")
mm = m[(m.model == "I5") & (m.run == "dialog-klg_test_L0_I5/notalk0.3") & (m.cond == "none")].iloc[0]
chk("released model speaks on instructor-fixed 54%", 54, 100 * mm.help, 1.0, "selfaware_metric_causal1.csv I5 test")
chk("released model speaks on self-fixed 52%", 52, 100 * mm.intrude, 1.0, "selfaware_metric_causal1.csv I5 test")
# --- detection (sheet 09)
d = pd.read_csv(T / "detect_summary.csv").set_index("model").auroc
im = pd.read_csv(T / "impact_detect.csv")
chk("HoloAssist snapshot 0.58", 0.58, d["D0 frozen pooled video"], 0.005, "detect_summary.csv")
chk("HoloAssist over time 0.60", 0.60, d["D1 temporal video"], 0.005, "detect_summary.csv")
chk("HoloAssist procedure, recognised 0.66", 0.66, d["D3 context, video-recognised actions"], 0.005, "detect_summary.csv")
hv = im.query("dataset=='HoloAssist' and model=='D2 without rel_pos'").auroc.iloc[0]
chk("HoloAssist procedure, known actions 0.76", 0.76, hv, 0.005, "impact_detect.csv")
ip = im.query("dataset=='IMPACT' and subset=='all'").set_index("model").auroc
chk("IMPACT snapshot 0.53", 0.53, ip["V video"], 0.006, "impact_detect.csv")
chk("IMPACT procedure 0.69", 0.69, ip["C context, annotated actions"], 0.005, "impact_detect.csv")
chk("gain HoloAssist +0.18", 0.18, hv - d["D0 frozen pooled video"], 0.006, "derived")
chk("gain IMPACT +0.16", 0.16, ip["C context, annotated actions"] - ip["V video"], 0.006, "derived")
chk("false alarms per mistake, perfect context ~5", 5.1, pd.read_csv(T / "detect_summary.csv").set_index("model").loc["D2 context, annotated actions (no video)", "false_alarms_per_mistake_at_recall_0_5"], 0.05, "detect_summary.csv")
# --- impact (sheet 10)
g = pd.read_csv(T / "gate_impact_causal1.csv")
u = g[g.c == 1.0].groupby("cond").unneeded_h.mean()
chk("unneeded/h released 14.0", 14.0, u["none"], 0.05, "gate_impact_causal1.csv")
chk("unneeded/h random muting 9.2", 9.2, u["random_mistakes"], 0.05, "gate_impact_causal1.csv")
chk("unneeded/h gate 5.7", 5.7, u["session"], 0.05, "gate_impact_causal1.csv")
w = g[g.c == 1.0].pivot_table(index=["model", "run"], columns="cond", values="unneeded_h")
gg = g[g.c == 1.0]; chk("gate fewer than random muting, runs", 38, int((gg[gg.cond == "session"].unneeded_h.values < gg[gg.cond == "random_mistakes"].unneeded_h.values).sum()), 0, "gate_impact_causal1.csv")
nh = g.groupby(["cond", "c"]).net_h.mean()
chk("net s/h gate at 1.7 s: -28", -28, nh[("session", 1.7)], 0.5, "gate_impact_causal1.csv")
chk("net s/h random at 1.7 s: -27", -27, nh[("random_mistakes", 1.7)], 0.5, "gate_impact_causal1.csv")
s = g[(g.cond == "none") & (g.c == 1.0)]
chk("saving per spoken mistake 0.44 s", 0.44, (s.saved_h / s.interruptions_h).mean(), 0.01, "gate_impact_causal1.csv (mean over runs)")
dt = pd.read_csv(T / "data_fix_training.csv").set_index("fix")
chk("data selectivity original -0.01", -0.01, dt.loc["none", "selectivity"], 0.005, "data_fix_training.csv")
chk("data selectivity gate 0.17", 0.17, dt.loc["gate", "selectivity"], 0.005, "data_fix_training.csv")
chk("data selectivity true labels 0.32", 0.32, dt.loc["oracle", "selectivity"], 0.006, "data_fix_training.csv")
chk("turns removed 1.5%", 1.5, dt.loc["oracle", "turns_removed_pct"], 0.05, "data_fix_training.csv")
chk("corrections removed 25%", 25, dt.loc["oracle", "corrections_removed_pct"], 0.5, "data_fix_training.csv")
bb = pd.read_csv(T / "data_fix_benchmark.csv")
chk("fixed reference: gate beats random, runs", 38, int(bb.query("reference=='oracle_all'").gate_wins.sum()), 0, "data_fix_benchmark.csv")
chk("corrections-only fix: gate beats random, runs", 4, int(bb.query("reference=='oracle'").gate_wins.sum()), 0, "data_fix_benchmark.csv")
# --- datasets (sheet 04)
acts = pd.read_parquet(R / "data" / "processed" / "holo_actions.parquet")
chk("HoloAssist self-fixed mistakes 3,061", 3061, (acts.correctness == "Wrong Action, corrected by student").sum(), 0, "holo_actions.parquet")
chk("HoloAssist instructor-fixed 4,052", 4052, (acts.correctness == "Wrong Action, corrected by instructor verbally").sum(), 0, "holo_actions.parquet")
chk("HoloAssist annotated sessions 1,758", 1758, acts.video.nunique(), 0, "holo_actions.parquet")
chk("action classes 47", 47, acts.verb.nunique(), 0, "holo_actions.parquet")
chk("object classes 163", 163, acts.noun.nunique(), 0, "holo_actions.parquet")
ev = pd.read_csv(R / "data" / "processed" / "anomaly_events.csv")
chk("IMPACT errors 933", 933, len(ev), 0, "anomaly_events.csv")
chk("IMPACT people 13", 13, ev.participant_id.nunique(), 0, "anomaly_events.csv")
tr = pd.read_csv(R / "data" / "processed" / "trials.csv")
chk("IMPACT trials 112", 112, len(tr), 0, "trials.csv")
F = np.load(R / "results" / "holo_feats.npz")
chk("video clips 14,174", 14174, len(F["rid"]), 0, "holo_feats.npz")
chk("clips used in detection 13,586", 13586, int(F["ok"].sum()), 0, "holo_feats.npz")
chk("analysis scripts 63", 63, len(list((R / "src").glob("*.py"))), 0, "src/*.py")
rp = json.load(open(R / "results" / "demo" / "replay.json", encoding="utf-8"))
s185 = next(x for x in rp["sessions"] if x["id"] == "z185-sep-09-22-dslr")
chk("cover: instructor speaks 27x", 27, len(s185["instr"]), 0, "replay.json")
chk("cover: ProAssist speaks 56x", 56, len(s185["model"]), 0, "replay.json")
print("\nmismatches:", bad)
a1 = pd.read_csv(T / "proassist_a101.csv").iloc[0]
chk("Assembly101: data corrects 81% of mistakes", 81, 100 * a1.synthetic_corrects_mistake, 0.5, "proassist_a101.csv")
dt0 = pd.read_csv(T / "data_fix_training.csv").set_index("fix")
chk("synthetic corrections 17,156", 17156, dt0.loc["none", "corrections_kept"], 0, "data_fix_training.csv")
es = pd.read_csv(T / "holo_efficacy_summary.csv").iloc[0]
chk("help efficacy 28%", 28, 100 * es.efficacy, 0.6, "holo_efficacy_summary.csv")
chk("efficacy CI low 23%", 23, 100 * es.lo, 0.5, "holo_efficacy_summary.csv")
chk("efficacy CI high 33%", 33, 100 * es.hi, 0.6, "holo_efficacy_summary.csv")
# --- v4 additions (Nov 30): trade-off (08), detection on 3 datasets + full chain (09), EgoPER card (04)
tc = pd.read_csv(T / "tradeoff_curve.csv").groupby(["cond", "tau"], dropna=False)[["help", "intrude"]].mean().reset_index()
g5 = tc[(tc.cond == "gate annotated labels") & (tc.tau == 0.5)].iloc[0]; rel = tc[tc.cond == "released"].iloc[0]
chk("08 gate keeps 88% of needed help", 88, 100 * g5.help / rel.help, 0.5, "tradeoff_curve.csv")
chk("08 speaking on self-fixes 59% (released)", 59, 100 * rel.intrude, 0.5, "tradeoff_curve.csv")
chk("08 speaking on self-fixes 24% (gate)", 24, 100 * g5.intrude, 0.5, "tradeoff_curve.csv")
rnd = tc[tc.cond == "random silencing"].set_index("tau"); gat = tc[tc.cond == "gate annotated labels"].set_index("tau")
chk("08 gate beats random at every threshold (count of 9)", 9, int(((gat.help - gat.intrude) > (rnd.help - rnd.intrude)).sum()), 0, "tradeoff_curve.csv")
ego = pd.read_csv(T / "egoper_detect.csv").query("subset=='all'").set_index("model")
chk("09 EgoPER context 0.84", 0.84, ego.loc["C context, annotated steps", "auroc"], 0.005, "egoper_detect.csv")
chk("09 EgoPER best video 0.63", 0.63, max(ego.loc["V1 video I3D", "auroc"], ego.loc["V2 video TimeSformer", "auroc"]), 0.005, "egoper_detect.csv")
chk("09 gap up to +0.22 (EgoPER)", 0.22, ego.loc["DIFF C - best video", "auroc"], 0.005, "egoper_detect.csv")
chk("09 EgoPER diff CI low > 0", 1, int(ego.loc["DIFF C - best video", "lo"] > 0), 0, "egoper_detect.csv")
chk("09 video range top 0.63", 0.63, ego.loc["V2 video TimeSformer", "auroc"], 0.005, "egoper_detect.csv")
e = pd.read_csv(T / "end_to_end.csv"); q = e[(e.detector == "deployable: recognised action") & (e.recall == 0.5)].set_index("gate")
chk("09 needless interruptions 246 / h", 246, q.loc["gate tau 0.5", "unneeded_total_per_h"], 0.5, "end_to_end.csv")
chk("09 useful interruptions 14 / h", 14, q.loc["gate tau 0.5", "needed_help_per_h"], 0.5, "end_to_end.csv")
chk("09 gate cuts 31% of needless", 31, 100 * (1 - q.loc["gate tau 0.5", "unneeded_total_per_h"] / q.loc["no gate", "unneeded_total_per_h"]), 0.5, "end_to_end.csv")
pf = e[e.detector == "perfect detector"].set_index("gate")
chk("09 perfect detection + gate 70% useful", 70, 100 * pf.loc["gate tau 0.5", "precision"], 0.5, "end_to_end.csv")
chk("09 perfect detection, no gate 57% useful", 57, 100 * pf.loc["no gate", "precision"], 0.5, "end_to_end.csv")
ann = json.load(open(R / "data" / "external" / "egoper" / "annotation.json"))
nerr = sum(sum(t != 0 for t in s["labels"]["action_type"]) for v in ann.values() for s in v["segments"])
ncorr = sum(sum(t == v["actiontype2idx"]["Error_Correction"] for t in s["labels"]["action_type"]) for v in ann.values() for s in v["segments"])
chk("04 EgoPER 504 mistakes", 504, nerr, 0, "egoper/annotation.json")
import zipfile
_ev = 0
for task, v in ann.items():
    z = zipfile.ZipFile(R / "data" / "external" / "egoper" / task.capitalize() / f"{task}_videoclip_timesformer_256.zip")
    have = {Path(n).stem for n in z.namelist() if n.endswith(".npy")}
    _ev += sum(1 for sg in v["segments"] if any(t != 0 for t in sg["labels"]["action_type"]) and sg["video_id"] in have)
chk("04 EgoPER 170 videos with mistakes (both feature sets)", 170, _ev, 0, "egoper annotation + feature zips")
chk("12 EgoPER 42 self-corrections", 42, ncorr, 0, "egoper/annotation.json")
fx = pd.read_csv(T / "task_auroc_fix.csv")
d = fx.analysis.str.contains("CAUSAL=1") & fx.analysis.str.contains("unseen tasks") & ~fx.analysis.str.contains("no drop")
chk("A pooled minus fold-mean within 0.01-0.03 (onset gate)", 0.012, (fx[d].pooled - fx[d].fold_mean).iloc[0], 0.01, "task_auroc_fix.csv")
vs = pd.read_csv(T / "video_selffix.csv").query("split=='unseen tasks'").set_index("model")
chk("D labels + history (fold mean) shown 0.768", 0.768, vs.loc["labels + history", "auroc_fold_mean"], 0.0005, "video_selffix.csv")
print("final mismatches:", bad)
