"""Endterm deck (final). python -I build.py <project root> <out.html>
Every number on a chart is read from results/ or written next to its source script below."""
import json, sys, html
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); T = ROOT / "results" / "tables"
E = html.escape

# ----------------------------------------------------------------- data
sess = next(s for s in json.load(open(ROOT / "results" / "demo" / "replay.json", encoding="utf-8"))["sessions"]
            if s["id"] == "z185-sep-09-22-dslr")
audit = pd.read_csv(T / "proassist_audit_filtered_by_who.csv").set_index("mistakes")
sas = pd.read_csv(T / "selfaware_metric_causal1.csv")
be = pd.read_csv(T / "breakeven_rule.csv").set_index("group")
bench = pd.read_csv(T / "data_fix_benchmark.csv")
dtrain = pd.read_csv(T / "data_fix_training.csv").set_index("fix")
det = pd.read_csv(T / "detect_summary.csv").set_index("model")
imp = pd.read_csv(T / "impact_detect.csv")
gi = pd.read_csv(T / "gate_impact_causal1.csv")
tc = pd.read_csv(T / "tradeoff_curve.csv").groupby(["cond", "tau"], dropna=False)[["help", "intrude"]].mean().reset_index()
e2e = pd.read_csv(T / "end_to_end.csv")
ego = pd.read_csv(T / "egoper_detect.csv").query("subset=='all'").set_index("model").auroc
_q = e2e[(e2e.detector == "deployable: recognised action") & (e2e.recall == 0.5)].set_index("gate")
E2E_UN, E2E_NEED = _q.loc["gate tau 0.5", "unneeded_total_per_h"], _q.loc["gate tau 0.5", "needed_help_per_h"]
E2E_CUT = 100 * (1 - E2E_UN / _q.loc["no gate", "unneeded_total_per_h"])
E2E_PERF = 100 * e2e[(e2e.detector == "perfect detector") & (e2e.gate == "gate tau 0.5")].precision.iloc[0]
vsf = pd.read_csv(T / "video_selffix.csv").query("split=='unseen tasks'").set_index("model").auroc_fold_mean
EFF = 0.28                                                   # HoloAssist help efficacy (27_holoassist_efficacy.py)


def f(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")


# ----------------------------------------------------------------- ribbon (signature motif)
def ribbon(W=1440, H=74, big=False, idp="rb"):
    dur = sess["dur"]; X = lambda t: t / dur * W
    lab = 150 if big else 0; W2 = W - lab; X = lambda t: lab + t / dur * W2
    rows = [("Mistakes", 4, 18), ("Instructor", 28, 20), ("ProAssist", 54, 20)] if not big else \
           [("Mistakes", 10, 34), ("Real instructor", 66, 40), ("ProAssist", 128, 40)]
    sy = 1 if not big else 2.1
    out = [f'<svg class="ribbon{" big" if big else ""}" viewBox="0 0 {W} {H}" width="{W}" height="{H}" aria-hidden="true">']
    if big:
        for name, y, h in rows:
            out.append(f'<text class="rl" x="0" y="{y + h / 2 + 6}">{name}</text>')
            out.append(f'<line class="rlane" x1="{lab}" x2="{W}" y1="{y + h / 2}" y2="{y + h / 2}"/>')
    (my, mh), (iy, ih), (py, ph) = [(r[1], r[2]) for r in rows]
    for m in sess["mistakes"]:
        x0, x1 = X(m["s"]), X(m["e"] + 0); w = max(x1 - x0, 3)
        out.append(f'<rect class="mk {"instr" if m["kind"] == "instructor" else "self"}" x="{x0:.1f}" y="{my}" width="{w:.1f}" height="{mh}" rx="2"/>')
        if m["gate"]:
            out.append(f'<rect class="mute" x="{x0 - 3:.1f}" y="{my - 3}" width="{X(m["e"] + 3) - x0 + 6:.1f}" height="{mh + 6}" rx="3"/>')
    for u in sess["instr"]:
        x = X(u["t"]); out.append(f'<line class="tk ins" x1="{x:.1f}" x2="{x:.1f}" y1="{iy}" y2="{iy + ih}"/>')
    for u in sess["model"]:
        x = X(u["t"]); out.append(f'<line class="tk mod{" muted" if u["muted"] else ""}" x1="{x:.1f}" x2="{x:.1f}" y1="{py}" y2="{py + ph}"/>')
    if not big:
        out.append(f'<rect class="veil" id="{idp}veil" x="0" y="0" width="{W}" height="{H}"/>'
                   f'<line class="head" id="{idp}head" x1="0" x2="0" y1="0" y2="{H}"/>')
    out.append("</svg>")
    return "".join(out)


# ----------------------------------------------------------------- charts
def ax_x(x0, x1, y, ticks, sx, fmt=lambda v: f"{v:g}", unit=""):
    o = [f'<line class="axis" x1="{x0}" x2="{x1}" y1="{y}" y2="{y}"/>']
    for t in ticks:
        o.append(f'<line class="tick" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{y}" y2="{y + 6}"/>'
                 f'<text class="tl" x="{sx(t):.1f}" y="{y + 26}" text-anchor="middle">{fmt(t)}{unit}</text>')
    return "".join(o)


def chart_breakeven():
    W, H = 860, 470; L, R = 300, 820; sx = lambda v: L + v / 6 * (R - L)
    rows = [("Experts", "IMPACT expert"), ("Novices, practised task", "IMPACT novice, practised"),
            ("Novices, new task variant", "IMPACT novice, new task-variant"), ("Toy assembly · Assembly101", "Assembly101 all")]
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Break-even interruption cost by group">']
    for c, src, yy in ((0.46, "", 30), (1.0, "", 8), (1.7, "", 30), (3.64, "", 30), (5.56, "", 30)):
        o.append(f'<line class="ref" x1="{sx(c):.1f}" x2="{sx(c):.1f}" y1="60" y2="{H - 70}"/>')
        o.append(f'<text class="refl" x="{sx(c):.1f}" y="{yy + 14}" text-anchor="middle">{c:g} s</text>')
    o.append(f'<text class="cap" x="{L}" y="{H - 8}">Measured cost of one interruption (dashed) vs break-even cost (bars), seconds</text>')
    for i, (name, key) in enumerate(rows):
        r = be.loc[key]; v, lo, hi = r.breakeven_c_eff1 * EFF, r.ci_lo * EFF, r.ci_hi * EFF
        y = 90 + i * 78
        o.append(f'<text class="rowl" x="{L - 18}" y="{y + 25}" text-anchor="end">{name}</text>')
        o.append(f'<rect class="bar ours grow" x="{L}" y="{y + 8}" width="{sx(v) - L:.1f}" height="30" rx="4" style="--d:{i * 120}ms"/>')
        o.append(f'<line class="ci" x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y + 23}" y2="{y + 23}"/>')
        o.append(f'<text class="vl" x="{sx(hi) + 10:.1f}" y="{y + 30}">{v:.1f} s</text>')
    o.append(ax_x(L, R, H - 64, [0, 1, 2, 3, 4, 5, 6], sx, unit=""))
    o.append("</svg>")
    return "".join(o)


def chart_audit():
    W, H = 880, 420; L, R = 300, 840; sx = lambda v: L + v / 100 * (R - L)
    ins, slf = audit.loc["instructor-corrected"], audit.loc["self-corrected"]
    rows = [("Real instructors", ins.real_instructor_corrects * 100, slf.real_instructor_corrects * 100, "corrections"),
            ("ProAssist training data", ins.synthetic_corrects * 100, slf.synthetic_corrects * 100, "corrections"),
            ("Released ProAssist model", 54, 52, "any speech · I5 test")]
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Share of mistakes corrected, by who fixed them">']
    for g in (0, 25, 50, 75, 100):
        o.append(f'<line class="grid" x1="{sx(g)}" x2="{sx(g)}" y1="40" y2="{H - 70}"/>')
    for i, (name, a, b, note) in enumerate(rows):
        y = 80 + i * 100
        o.append(f'<text class="rowl" x="{L - 22}" y="{y + 6}" text-anchor="end">{name}</text>')
        o.append(f'<text class="rown" x="{L - 22}" y="{y + 30}" text-anchor="end">{note}</text>')
        o.append(f'<line class="dumb" x1="{sx(min(a, b)):.1f}" x2="{sx(max(a, b)):.1f}" y1="{y}" y2="{y}"/>')
        for v, k, dy in ((a, "instr", -18), (b, "self", 34)):
            o.append(f'<circle class="dot {k} pop" cx="{sx(v):.1f}" cy="{y}" r="11" style="--d:{i * 150}ms"/>')
        if abs(a - b) < 8:
            o.append(f'<text class="vl" x="{sx(max(a, b)) + 22:.1f}" y="{y + 7}">{a:.0f}% · {b:.0f}%</text>')
        else:
            o.append(f'<text class="vl c-instr" x="{sx(a):.1f}" y="{y - 22}" text-anchor="middle">{a:.0f}%</text>'
                     f'<text class="vl c-self" x="{sx(b):.1f}" y="{y - 22}" text-anchor="middle">{b:.0f}%</text>')
    o.append(ax_x(L, R, H - 64, [0, 25, 50, 75, 100], sx, unit="%"))
    o.append(f'<text class="cap" x="{L}" y="{H - 8}">Share of mistakes the assistant corrects (speaks on), within the mistake + 3 s</text>')
    o.append("</svg>")
    return "".join(o)


def chart_metric():
    W, H = 1380, 400
    conds = [("none", "Released models", "model"), ("random", "Random muting", "dim"), ("session", "Our gate", "ours"), ("oracle", "Gate, true labels", "ours2")]
    f1 = {"none": bench.query("reference=='none'").f1_released.mean(), "random": bench.query("reference=='none'").f1_random.mean(),
          "session": bench.query("reference=='none'").f1_gate.mean(), "oracle": bench.query("reference=='none'").f1_oracle_gate.mean()}
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Benchmark F1 vs self-fix-aware score">']
    # left: F1
    L1, R1 = 210, 560; sx1 = lambda v: L1 + (v - 0.40) / 0.25 * (R1 - L1)
    o.append(f'<text class="ph" x="{L1}" y="26">Benchmark F1 (what papers report)</text>')
    L2, R2 = 700, 1340; sx2 = lambda v: L2 + (v + 0.1) / 1.1 * (R2 - L2)
    o.append(f'<text class="ph" x="{L2}" y="26">Self-fix-aware score (ours) · each dot = 1 of 38 runs</text>')
    for i, (c, name, k) in enumerate(conds):
        y = 80 + i * 72
        o.append(f'<text class="rowl" x="{L1 - 18}" y="{y + 7}" text-anchor="end">{name}</text>')
        o.append(f'<line class="stem" x1="{L1}" x2="{sx1(f1[c]):.1f}" y1="{y}" y2="{y}"/>'
                 f'<circle class="dot {k}" cx="{sx1(f1[c]):.1f}" cy="{y}" r="9"/>'
                 f'<text class="vl" x="{sx1(f1[c]) + 18:.1f}" y="{y + 7}">{f1[c]:.3f}</text>')
        v = sas[sas.cond == c].sas.values; rg = np.random.default_rng(i)
        for j, x in enumerate(v):
            o.append(f'<circle class="jit {k} pop" cx="{sx2(x):.1f}" cy="{y + rg.uniform(-14, 14):.1f}" r="5" style="--d:{j * 12}ms"/>')
        o.append(f'<line class="meanl" x1="{sx2(v.mean()):.1f}" x2="{sx2(v.mean()):.1f}" y1="{y - 24}" y2="{y + 24}"/>'
                 f'<text class="vl" x="{sx2(v.mean()):.1f}" y="{y - 30}" text-anchor="middle">{f(v.mean())}</text>')
    o.append(f'<line class="ref hi" x1="{sx2(0.67):.1f}" x2="{sx2(0.67):.1f}" y1="44" y2="{H - 62}"/>'
             f'<text class="refl hi" x="{sx2(0.67) + 8:.1f}" y="{H - 70}">real instructors 0.67</text>')
    o.append(ax_x(L1, R1, H - 56, [0.4, 0.5, 0.6], sx1, fmt=lambda v: f"{v:.1f}"))
    o.append(ax_x(L2, R2, H - 56, [0, 0.2, 0.4, 0.6, 0.8, 1.0], sx2, fmt=lambda v: f"{v:.1f}"))
    o.append("</svg>")
    return "".join(o)


def chart_robust():
    rows = [("Annotated actions (headline)", 0.283, "38/38", "ours"), ("Actions recognised from video", 0.195, "38/38", "ours"),
            ("20% of action labels scrambled", 0.183, "38/38", "ours"), ("40% scrambled", 0.167, "37/38", "ours"),
            ("Without the easy ‘drop’ mistakes", 0.162, "31/38", "ours"), ("Task types never seen in training", 0.194, "—", "ours"),
            ("Unseen tasks, no ‘drop’", 0.011, "weak spot", "warn"), ("… + the person’s earlier mistakes", 0.177, "37/38", "ours")]
    W, H = 880, 560; L, R = 370, 770; sx = lambda v: L + v / 0.75 * (R - L)
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Gate score under deployment conditions">']
    for v, lbl, ly in ((0.01, "released ≈ 0", 22), (0.59, "true labels 0.59", 22), (0.67, "instructors 0.67", 42)):
        o.append(f'<line class="ref{" hi" if v == 0.67 else ""}" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{ly + 8}" y2="{H - 62}"/>'
                 f'<text class="refl{" hi" if v == 0.67 else ""}" x="{sx(v):.1f}" y="{ly}" text-anchor="middle">{lbl}</text>')
    for i, (name, v, wins, k) in enumerate(rows):
        y = 50 + i * 56
        o.append(f'<text class="rowl" x="{L - 18}" y="{y + 26}" text-anchor="end">{name}</text>')
        o.append(f'<rect class="bar {k} grow" x="{L}" y="{y + 9}" width="{max(sx(v) - L, 3):.1f}" height="26" rx="4" style="--d:{i * 80}ms"/>')
        o.append(f'<text class="vl" x="{max(sx(v), L + 3) + 10:.1f}" y="{y + 29}">{v:.2f}</text>')
        o.append(f'<text class="wins" x="{W - 4}" y="{y + 29}" text-anchor="end">{wins}</text>')
    o.append(ax_x(L, R, H - 56, [0, 0.2, 0.4, 0.6], sx, fmt=lambda v: f"{v:.1f}"))
    o.append(f'<text class="cap" x="{L}" y="{H - 4}">Mean over 38 runs · right: runs where gate beats random (CI &gt; 0)</text>')
    o.append("</svg>")
    return "".join(o)


def chart_tradeoff():
    W, H = 880, 600; L, R, Tp, B = 110, 850, 30, 520
    sx = lambda v: L + v / 0.65 * (R - L); sy = lambda v: B - v / 0.65 * (B - Tp)
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Help versus intrusion across gate thresholds">']
    for g in (0.2, 0.4, 0.6):
        o.append(f'<line class="grid" x1="{L}" x2="{R}" y1="{sy(g):.1f}" y2="{sy(g):.1f}"/>')
        o.append(f'<text class="tl" x="{L - 26}" y="{sy(g) + 6:.1f}" text-anchor="end">{g:.1f}</text>')
    o.append(f'<line class="ref" x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(0.65):.1f}" y2="{sy(0.65):.1f}"/>'
             f'<text class="refl" x="{sx(0.30):.1f}" y="{sy(0.27):.1f}" transform="rotate(-35 {sx(0.30):.1f} {sy(0.27):.1f})">no selectivity = random muting</text>')
    for cond, k in (("gate video-recognised labels", "ours2"), ("gate annotated labels", "ours")):
        m = tc[tc.cond == cond].sort_values("tau")
        pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(m.intrude, m.help))
        o.append(f'<polyline class="slope {k}" points="{pts}"/>')
        for _, q in m.iterrows():
            o.append(f'<circle class="dot {k}" cx="{sx(q.intrude):.1f}" cy="{sy(q.help):.1f}" r="{7 if q.tau == 0.5 else 4}"/>')
    g5 = tc[(tc.cond == "gate annotated labels") & (tc.tau == 0.5)].iloc[0]
    gv = tc[(tc.cond == "gate video-recognised labels") & (tc.tau == 0.5)].iloc[0]
    kx, ky = sx(0.36), sy(0.17)
    o.append(f'<line class="slope ours" x1="{kx}" x2="{kx + 34}" y1="{ky - 6:.1f}" y2="{ky - 6:.1f}"/>'
             f'<text class="vl" x="{kx + 46}" y="{ky:.1f}">our gate · {g5.help:.2f} / {g5.intrude:.2f}</text>'
             f'<line class="slope ours2" x1="{kx}" x2="{kx + 34}" y1="{ky + 30:.1f}" y2="{ky + 30:.1f}"/>'
             f'<text class="vl sm" x="{kx + 46}" y="{ky + 36:.1f}">from video · {gv.help:.2f} / {gv.intrude:.2f}</text>'
             f'<text class="rown" x="{kx}" y="{ky + 70:.1f}">help / intrude at threshold 0.5</text>')
    rel = tc[tc.cond == "released"].iloc[0]; orc = tc[tc.cond == "oracle"].iloc[0]
    o.append(f'<circle class="dot model" cx="{sx(rel.intrude):.1f}" cy="{sy(rel.help):.1f}" r="11"/>'
             f'<text class="vl" x="{sx(rel.intrude) - 10:.1f}" y="{sy(rel.help) - 22:.1f}" text-anchor="end">ProAssist · {rel.help:.2f} / {rel.intrude:.2f}</text>')
    o.append(f'<circle class="dot self" cx="{sx(orc.intrude):.1f}" cy="{sy(orc.help):.1f}" r="11"/>'
             f'<text class="vl" x="{sx(orc.intrude) + 20:.1f}" y="{sy(orc.help) - 18:.1f}">true labels · {orc.help:.2f} / {orc.intrude:.2f}</text>')
    o.append(ax_x(L, R, B, [0, 0.2, 0.4, 0.6], sx, fmt=lambda v: f"{v:.1f}"))
    o.append(f'<text class="cap" x="{L}" y="{B + 58}">x: speaks when the person fixes it alone (intrude)</text>'
             f'<text class="cap" x="{L - 70}" y="{Tp - 8}">y: speaks when the instructor had to fix it (help)</text>'
             f'<text class="cap" x="{L}" y="{H - 4}">Each dot = one gate threshold, 0.1 to 0.9 (big dot 0.5) · mean of 38 runs</text>')
    o.append("</svg>")
    return "".join(o)


def chart_detect():
    hv = lambda k: det.loc[k, "auroc"]
    ip = imp.query("dataset=='IMPACT' and subset=='all'").set_index("model").auroc
    ha = imp.query("dataset=='HoloAssist'").set_index("model").auroc
    groups = [("HoloAssist · daily tasks · 13,586 actions", [("Video, one snapshot", hv("D0 frozen pooled video"), "model"),
                                                              ("Video over time", hv("D1 temporal video"), "model"),
                                                              ("Procedure, actions recognised from video", hv("D3 context, video-recognised actions"), "mix"),
                                                              ("Procedure, known actions · no video", ha["D2 without rel_pos"], "ours")]),
              ("IMPACT · industrial assembly · 2,136 actions", [("Video, one snapshot", ip["V video"], "model"),
                                                               ("Procedure, known actions · no video", ip["C context, annotated actions"], "ours")]),
              ("EgoPER · cooking · 981 steps", [("Video, one snapshot", max(ego["V1 video I3D"], ego["V2 video TimeSformer"]), "model"),
                                                ("Procedure, known steps · no video", ego["C context, annotated steps"], "ours")])]
    W, H = 900, 640; L, R = 400, 860; sx = lambda v: L + (v - 0.5) / 0.4 * (R - L)
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Mistake detection AUROC, video vs procedure">']
    y = 30
    for gname, rows in groups:
        o.append(f'<text class="ph" x="{L - 380}" y="{y + 4}">{gname}</text>'); y += 22
        for i, (name, v, k) in enumerate(rows):
            o.append(f'<text class="rowl" x="{L - 18}" y="{y + 26}" text-anchor="end">{name}</text>')
            o.append(f'<rect class="bar {k} grow" x="{L}" y="{y + 9}" width="{sx(v) - L:.1f}" height="26" rx="4" style="--d:{i * 100}ms"/>')
            o.append(f'<text class="vl" x="{sx(v) + 10:.1f}" y="{y + 29}">{v:.2f}</text>')
            y += 50
        y += 26
    o.append(ax_x(L, R, H - 60, [0.5, 0.6, 0.7, 0.8, 0.9], sx, fmt=lambda v: f"{v:.1f}"))
    o.append(f'<text class="cap" x="{L}" y="{H - 6}">AUROC, mistake vs matched correct action · 0.5 = chance</text>')
    o.append("</svg>")
    return "".join(o)


def chart_unneeded():
    g = gi[(gi.c == 1.0)].groupby("cond").unneeded_h.mean()
    rows = [("Released model", g["none"], "model"), ("Mute as many at random", g["random_mistakes"] if "random_mistakes" in g else g.filter(like="random").iloc[0], "dim"), ("Our gate", g["session"], "ours")]
    W, H = 470, 300; L, R = 40, 430; sy = lambda v: 230 - v / 16 * 190
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Unneeded interruptions per hour">']
    for i, (name, v, k) in enumerate(rows):
        x = L + 20 + i * 135
        o.append(f'<rect class="bar {k} growy" x="{x}" y="{sy(v):.1f}" width="90" height="{230 - sy(v):.1f}" rx="4" style="--d:{i * 120}ms"/>')
        o.append(f'<text class="big" x="{x + 45}" y="{sy(v) - 12:.1f}" text-anchor="middle">{v:.1f}</text>')
        o.append(f'<text class="rowl sm" x="{x + 45}" y="258" text-anchor="middle">{name.split(" ")[0] if i != 1 else "Random"}</text>')
        o.append(f'<text class="rown" x="{x + 45}" y="282" text-anchor="middle">{["model", "muting", "gate"][i]}</text>')
    o.append(f'<line class="axis" x1="{L}" x2="{R}" y1="230" y2="230"/>')
    o.append("</svg>")
    return "".join(o), rows


def journey():                                   # v2: three rows inside each phase, no overlaps
    W, H = 1440, 360
    phases = [(0, 470, "Sep – mid Nov", "Predict who will struggle", "IMPACT · forecast from what happens before an error",
               [("Forecast escalation", "2.1× chance", "ok"), ("Gaze reveals skill?", "2 of 7 features", "x"), ("Defer help to the next pause", "61–65% land at a pause", "ok")]),
              (485, 955, "Nov 19 – 26", "Is help even worth it?", "the ‘struggle’ label meant the worker fixed it",
               [("Most a perfect helper saves", "18% of task time", "ok"), ("Live help removes", "28%", "ok"), ("‘Wait 2 s’, pupil, video of error", "fail their tests", "x")]),
              (970, 1440, "Nov 27 – 29", "What are assistants taught?", "audit · metric · gate · 140 GB video on HPC",
               [("Training data", "3% vs 34%", "ok"), ("Score + gate, from video", "38 / 38 runs", "ok"), ("Detection needs the procedure", "2 datasets", "ok")])]
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart journey" role="img" aria-label="Project timeline with pivots">']
    for pi, (x0, x1, when, title, sub, evs) in enumerate(phases):
        o.append(f'<rect class="phase" x="{x0}" y="0" width="{x1 - x0}" height="{H}" rx="8"/>'
                 f'<text class="pw" x="{x0 + 24}" y="34">{when}</text><text class="pt" x="{x0 + 24}" y="72">{title}</text>'
                 f'<text class="ps" x="{x0 + 24}" y="98">{E(sub)}</text>')
        for j, (a, b, k) in enumerate(evs):
            y = 150 + j * 70
            o.append(f'<circle class="ev {k} pop" cx="{x0 + 34}" cy="{y}" r="9" style="--d:{(pi * 3 + j) * 90}ms"/>'
                     f'<text class="et {k}" x="{x0 + 58}" y="{y - 3}">{E(a)}</text><text class="eb {k}" x="{x0 + 58}" y="{y + 22}">{E(b)}</text>')
    for x in (477.5, 962.5):
        o.append(f'<circle cx="{x}" cy="60" r="17" class="pivc"/><path class="pivot" d="M{x - 7},60 L{x + 7},60 M{x + 1},53 L{x + 8},60 L{x + 1},67"/>')
    o.append("</svg>")
    return "".join(o)


def chart_datafix():
    rows = [("Original data", dtrain.loc["none", "selectivity"], "model"), ("Fixed, our gate", dtrain.loc["gate", "selectivity"], "ours"),
            ("Fixed, true labels", dtrain.loc["oracle", "selectivity"], "ours"), ("Real instructors", 0.75, "hi")]
    W, H = 470, 290; L = 170; R = 400; sx = lambda v: L + max(v, 0) / 0.8 * (R - L)
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Selectivity of training data">']
    for i, (name, v, k) in enumerate(rows):
        y = 24 + i * 62
        o.append(f'<text class="rowl sm" x="{L - 14}" y="{y + 22}" text-anchor="end">{name}</text>')
        o.append(f'<rect class="bar {k} grow" x="{L}" y="{y + 6}" width="{max(sx(v) - L, 3):.1f}" height="22" rx="3" style="--d:{i * 100}ms"/>')
        o.append(f'<text class="vl" x="{max(sx(v), L + 3) + 10:.1f}" y="{y + 24}">{f(v)}</text>')
    o.append(f'<line class="axis" x1="{L}" x2="{L}" y1="14" y2="{24 + 4 * 62 - 10}"/>')
    o.append("</svg>")
    return "".join(o)


def chart_benchfix():
    b = bench.groupby("reference")[["f1_released", "f1_gate", "f1_oracle_gate", "f1_random"]].mean()
    rows = [("true-label gate", "f1_oracle_gate", "ours2"), ("our gate", "f1_gate", "ours"), ("released", "f1_released", "model"), ("random muting", "f1_random", "dim")]
    W, H = 470, 290; xa, xb = 70, 230; sy = lambda v: 30 + (0.518 - v) / 0.032 * 200
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Benchmark F1 before and after fixing the reference">']
    for name, c, k in rows:
        a, bb = b.loc["none", c], b.loc["oracle_all", c]
        o.append(f'<line class="slope {k}" x1="{xa}" x2="{xb}" y1="{sy(a):.1f}" y2="{sy(bb):.1f}"/>'
                 f'<circle class="dot {k}" cx="{xa}" cy="{sy(a):.1f}" r="6"/><circle class="dot {k}" cx="{xb}" cy="{sy(bb):.1f}" r="6"/>'
                 f'<text class="vl sm" x="{xb + 14}" y="{sy(bb) + 5:.1f}">{bb:.3f} {name}</text>')
    o.append(f'<text class="rown" x="{xa}" y="{H - 22}" text-anchor="middle">today</text><text class="rown" x="{xb}" y="{H - 22}" text-anchor="middle">fixed</text>'
             f'<text class="rown" x="{xa}" y="{H - 4}" text-anchor="middle">reference</text><text class="rown" x="{xb}" y="{H - 4}" text-anchor="middle">reference</text>')
    o.append("</svg>")
    return "".join(o)


# ----------------------------------------------------------------- slides
unneeded_svg, unneeded_rows = chart_unneeded()
S = []


def slide(kicker, body, notes, who, cls=""):
    S.append(dict(kicker=kicker, body=body, notes=notes, who=who, cls=cls))


slide("", f"""
<div class="cover">
  <div class="cv-top"><span class="mono">DS4101 · Human–Technology Interaction · Endterm · Track 2 Research</span><span class="mono">Plaksha University · Dec 2026</span></div>
  <h1 class="cv-title">Help, wait,<br>or <em>stay silent?</em></h1>
  <p class="cv-sub">When a person makes a mistake mid-task, should an AI assistant say anything at all, and what are today’s assistants taught to do?</p>
  <div class="cv-rib">{ribbon(1440, 190, big=True)}</div>
  <div class="cv-legend"><span><i class="sw self"></i>mistake the person fixed alone</span><span><i class="sw instr"></i>mistake the instructor fixed</span><span><i class="sw ins"></i>real instructor speaks · {len(sess['instr'])}×</span><span><i class="sw mod"></i>ProAssist speaks · {len(sess['model'])}×</span><span><i class="sw mute"></i>our gate goes quiet</span></div>
  <div class="cv-team"><span>Jatin Sharma</span><span>Mohil Ahuja</span><span>Vaibhav Dabas</span><span class="mono dim">one real HoloAssist session · setting up a camera · {sess['dur']:.0f} s</span></div>
</div>""", "This is one real recording: someone setting up a camera with a live instructor. Coloured blocks are mistakes: green ones the person fixed alone, orange ones the instructor fixed. Cream ticks are the real instructor talking; blue ticks are ProAssist, a state-of-the-art assistant, talking over the same video, twice as often. Our question: when a person makes a mistake, should an assistant help now, wait, or stay silent? And what are today's assistants actually taught to do?", "Jatin", "s-cover")

slide("01 · Problem statement", """
<h2>AI assistants are being built to <em>speak up</em> while we work. Nobody checks whether speaking is worth it.</h2>
<div class="body rows-1a">
  <div class="cols3">
    <div class="card"><span class="mono k">Why it matters</span><h4>Interrupting costs time</h4><p>One interruption costs <b>0.5 to 5.6 s</b> to get back on task (lab studies). Many mistakes are fixed by the person anyway. A needless word costs time, and over days, trust.</p></div>
    <div class="card"><span class="mono k">Where it applies</span><h4>A research race</h4><p>AR glasses and voice assistants on factory floors, in labs, repair and cooking: <b>proactive task guidance</b> (ProAssist, FLUID).</p></div>
    <div class="card"><span class="mono k">What we deliver</span><h4>Four outputs</h4><p>Evidence for <b>when</b> help pays, an audit of <b>what assistants learn</b>, a <b>metric</b> that sees good silence, and a <b>gate</b> that adds it to any assistant.</p></div>
  </div>
  <div class="qband"><span class="mono k">Our question</span><p>When a person makes a mistake, should an assistant <b>help now</b>, <b>wait</b>, or <b>stay silent</b>? And are today’s assistants learning to make that call?</p></div>
</div>
<p class="foot">Interruption costs: Iqbal &amp; Bailey, CHI 2006 (0.46–1.7 s) · Edwards et al. 2019 (3.64–5.56 s) · ProAssist: Zhang et al., EMNLP 2025 · FLUID: Zhao et al. 2026</p>
""", "The problem. Assistants that watch you work and speak up are a fast-moving research area. But each interruption costs between half a second and five and a half seconds of refocusing, measured in interruption studies, and many mistakes fix themselves. So the human-technology question is not whether an assistant can talk, but when talking is worth it. We deliver four things: evidence for when help pays, an audit of what assistants are taught, a metric for good silence, and a gate that adds it to any assistant.", "Jatin")

slide("02 · Literature survey", """
<h2>Four lines of work that were never put together</h2>
<div class="body">
<table class="lit fill">
<tr><th>Line of work</th><th>What they showed</th><th>Gap → what we add</th></tr>
<tr><td>Mistake detection<span class="dim">Assembly101 · HoloAssist</span></td><td>Vision models can flag assembly mistakes</td><td>What a mistake costs, and whether a word changes it → <b>we measure both</b></td></tr>
<tr><td>Guidance in the field<span class="dim">Funk et al. 2017</span></td><td>Always-on AR guidance made expert assemblers worse</td><td>When help pays, and for whom → <b>a break-even rule</b></td></tr>
<tr><td>Interruption science<span class="dim">Iqbal &amp; Bailey 2006 · Edwards 2019</span></td><td>One interruption costs 0.46–5.6 s</td><td>Never combined with error cost and help efficacy → <b>we combine them</b></td></tr>
<tr><td>Proactive assistants<span class="dim">ProAssist 2025 · FLUID 2026</span></td><td>Trained on LLM-written dialogues; FLUID: only 5% of ProAssist’s interventions match a needed one (humans 83%)</td><td>Where the habit comes from, and whether benchmarks see it → <b>audit, metric, gate</b></td></tr>
</table>
</div>
<p class="foot">Sener et al. CVPR 2022 · Wang et al. ICCV 2023 · Funk et al. PETRA 2017 · Iqbal &amp; Bailey CHI 2006 · Edwards et al. 2019 · Zhang et al. EMNLP 2025 · Zhao et al. arXiv 2611.26491</p>
""", "The literature gives four pieces nobody combined. Vision work detects assembly mistakes. Field studies found always-on guidance made experts slower. Interruption science measures what an interruption costs. And proactive assistants like ProAssist are trained on dialogues written by a language model; FLUID, published this month, shows only five percent of ProAssist's interventions are needed, against 83 percent for humans. Nobody asked where that habit comes from, or whether the benchmarks can even see it. That is our gap.", "Jatin")

slide("03 · Our journey", f"""
<h2>Three questions, two pivots. Each pivot came from a result.</h2>
<div class="body rows-1a">
  <div class="fig">{journey()}</div>
  <div class="stats">
    <div><b>63</b><span>analysis scripts, all public</span></div>
    <div><b>5</b><span>public datasets + 38 model runs</span></div>
    <div><b>140 GB</b><span>of video processed on Plaksha HPC</span></div>
    <div><b>19</b><span>pass bars set before running: <em class="c-ok">13 passed</em>, <em class="c-x">6 failed</em></span></div>
  </div>
</div>
<p class="foot">IMPACT forecast src/10–16 · ceiling and break-even src/17–27 · real-help test src/28 · audit, metric, gate src/30–43 · video and detection src/44–49 · trade-off, end to end src/50–52</p>
""", "How we got here. We started by forecasting who would struggle, on the IMPACT assembly dataset. Two results turned us: gaze did not reveal skill, and the 'struggle' label actually meant the worker caught and fixed the error themselves. So we asked whether help is even worth it. Then real-help data from HoloAssist killed our favourite policy, waiting two seconds, and video of the error failed its bar. That pushed the second pivot: what are assistants taught? Nineteen pass bars, written before running; thirteen passed and six failed, and we report all of them.", "Jatin")

slide("04 · Datasets", """
<h2>Five public datasets, no new participants</h2>
<div class="body rows-1a">
  <div class="ds five">
    <div class="card"><span class="mono k">IMPACT v1.1 · core</span><b class="n">933</b><span>errors · 112 trials · 13 people (4 experts) · 7.7 h · ego + top video, eye tracking, NASA-TLX</span><p>Nobody was helped, so each error’s natural cost is visible.</p></div>
    <div class="card"><span class="mono k">HoloAssist · real help</span><b class="n">7,113</b><span>mistakes with <em class="c-self">who fixed it</em>: 3,061 person alone, 4,052 instructor · 1,758 sessions · 140 GB video</span><p>The only public data that says whether help was needed.</p></div>
    <div class="card"><span class="mono k">ProAssist · audited</span><b class="n">294,125</b><span>LLM-written assistant turns, 17,156 of them corrections, in the 1,289 videos with mistakes (1,630 videos, 121 h in all) · 38 runs of 3 released models</span><p>The system whose habits we test.</p></div>
    <div class="card"><span class="mono k">Assembly101 · replication</span><b class="n">328</b><span>toy-assembly sequences · 48 people · 22 h · mistakes labelled</span><p>Replicates the cost results.</p></div>
    <div class="card"><span class="mono k">EgoPER · replication</span><b class="n">504</b><span>cooking mistakes in 170 videos · 5 recipes · slip, addition, modification, correction</span><p>Third test of the detection result. Access on request.</p></div>
  </div>
  <div class="cols2">
    <p><b>Preprocessing.</b> Aligned clocks; a mistake’s window = start to end + 3 s; who-fixed labels; 29 procedural features (IMPACT); 4 onset features for the gate (action 47 classes, object 163, time, earlier mistakes); video: 24 frames per action → CLIP + MViT embeddings, PCA inside each fold.</p>
    <p><b>Rigour &amp; ethics.</b> Tested on unseen people, sessions or tasks; confidence intervals resample people or videos. Public, anonymised data under their licences (CC BY-NC-SA, CDLA-Permissive, CC BY-NC); no one recruited; no video frames published.</p>
  </div>
</div>
<p class="foot">Wen et al. 2026 (IMPACT) · Wang et al. 2023 (HoloAssist) · Zhang et al. 2025 (ProAssist) · Sener et al. 2022 (Assembly101) · Lee et al. 2024 (EgoPER)</p>
""", "This is a research-track project on five public datasets. IMPACT is the core: 933 errors where nobody helped, so we see what errors cost naturally. HoloAssist has real instructors and, for 7,113 mistakes, records who fixed each one. ProAssist is what we audit: 294 thousand assistant turns written by a language model, plus 38 runs of its released models. Assembly101 and EgoPER replicate. Every model is tested on people, sessions or tasks it never saw, and intervals resample whole people or videos.", "Jatin")

slide("05 · Analysis 1 · When does help pay?", f"""
<h2>There is little to save, and help removes only a quarter of it</h2>
<div class="body split">
  <div class="col">
    <div class="nums">
      <div><b>18%</b><span>of task time is the most a perfect assistant could save (IMPACT, CI 11–25%; experts 4%)</span></div>
      <div><b>28%</b><span>of a remaining mistake is removed when a live instructor speaks (HoloAssist, CI 23–33%)</span></div>
      <div><b>0.46–5.6 s</b><span>is what one interruption costs (lab studies)</span></div>
    </div>
    <p class="take">Speaking on every error pays only if an interruption costs less than the bars. <b>Help pays for novices facing something new, almost never for experts.</b></p>
  </div>
  <div class="fig">{chart_breakeven()}</div>
</div>
<p class="foot">Break-even = efficacy 0.28 × mean saving per error · src/17, 22, 24, 27 · ‘Wait 2 s’ policy rejected on real data (src/28)</p>
""", "First analysis: when does help pay? On IMPACT, a perfect assistant that erased every error would save at most 18 percent of task time, and only 4 percent for experts. Real help is partial: a live instructor removes 28 percent of what is left. Combining these gives a break-even rule. The bars show the most an interruption may cost before help loses time; dashed lines are measured costs. Experts break even at 0.6 seconds, novices on something new at 1.7. So a good assistant mostly stays silent.", "Mohil")

slide("06 · Analysis 2 · What are assistants taught?", f"""
<h2>The training data corrects mistakes real instructors leave alone</h2>
<div class="body split">
  <div class="col">
    <div class="nums">
      <div><b>−0.01</b><span>gap between the two kinds of mistake in the training data (CI −0.03 to 0.01). Real instructors: +0.75.</span></div>
      <div><b>0.34 s</b><span>median time to a synthetic correction on a self-fixed mistake: the generator read the answer. Real: 3 s.</span></div>
      <div><b>81%</b><span>of Assembly101 mistakes get a synthetic correction, though every builder there fixed theirs alone.</span></div>
    </div>
    <p class="take">The gap stays ≈ 0 in 9 robustness checks. <b>The data never learned when to stay quiet.</b></p>
  </div>
  <div class="fig stack">
    <div class="legend"><span><i class="sw instr"></i>mistakes the instructor had to fix</span><span><i class="sw self"></i>mistakes the person fixed alone</span></div>
    {chart_audit()}
  </div>
</div>
<p class="foot">ProAssist filtered train/val/test sets vs HoloAssist labels · bootstrap over videos · src/30–36 · we do <u>not</u> claim the models inherited the habit: they barely detect mistakes</p>
""", "Second analysis: what are today's assistants taught? ProAssist learns from dialogues a language model wrote over HoloAssist videos, and HoloAssist tells us who fixed each mistake. Real instructors correct 78 percent of mistakes they had to fix, and only 3 percent of those people fix alone. The training data corrects both at about a third: no selectivity at all. Its corrections on self-fixed mistakes arrive in a third of a second, impossible live, because the generator read the label. The released model speaks on both about equally too.", "Mohil")

slide("07 · Performance metric", f"""
<h2>The benchmark can’t tell good silence from random silence. Our score can.</h2>
<div class="body rows-1a">
  <div class="fig">{chart_metric()}</div>
  <div class="cols2">
    <p><b>Score</b> = P(speak | instructor had to fix it) − P(speak | person fixed it alone). Always talking = 0, never talking = 0.</p>
    <p><b>Pass bar, set first:</b> gate beats random muting with CI &gt; 0 in <b>38 / 38</b> runs (main run +0.19, CI 0.12–0.27). Tool + tests: <span class="mono">tools/sas_score.py</span></p>
  </div>
</div>
<p class="foot">38 streaming runs of 3 released ProAssist models · window = mistake + 3 s · instructors: any speech, all 1,393 sessions · src/40</p>
""", "So we built a performance metric that can see this. The score is how often the assistant speaks when the instructor had to step in, minus how often it speaks when the person fixed it alone; talking always or never both score zero. Left: benchmark F1, what papers report, is nearly identical for every behaviour. Right: our score. Released models and random muting sit at zero. Our gate reaches 0.28, perfect labels 0.59, real instructors 0.67. It beats random in all 38 runs.", "Mohil")

slide("08 · Deployability", f"""
<h2>A gate that holds up outside the lab</h2>
<div class="body split">
  <div class="col">
    <p class="lede">When a mistake starts, it predicts whether the person will fix it alone, and mutes the assistant if so.</p>
    <ul class="ticks fill">
      <li><b>One dial, honest trade-off.</b> At threshold 0.5 it keeps 88% of needed help and cuts speaking on self-fixes from 59% to 24%. Beats random muting at every setting.</li>
      <li><b>Needs only onset information</b>: the action, time in session, earlier mistakes. Our first version leaked duration; fixed.</li>
      <li><b>Runs from video.</b> Actions recognised by CLIP + MViT: score 0.20, still 38 / 38.</li>
      <li><b>Cheap and universal.</b> A logistic model, no GPU; wraps any assistant because it only mutes.</li>
    </ul>
  </div>
  <div class="fig">{chart_tradeoff()}</div>
</div>
<p class="foot">Out-of-fold by session · video features on Plaksha HPC, 14,174 clips · robustness (noise, no ‘drop’, unseen tasks) in backup · src/37, 40, 45, 50</p>
""", "Can it be deployed? The gate has one dial. Each dot here is one setting; up is helping when help was needed, right is talking over people who would fix it alone. ProAssist sits on the diagonal: no selectivity. Our gate bends toward the top left: at the middle setting it keeps 88 percent of the useful help and cuts talking over self-fixes from 59 to 24 percent. It beats random muting at every setting, needs only what is known at onset, runs from video, and wraps any assistant.", "Mohil")

slide("09 · Analysis 3 · Why don’t assistants notice?", f"""
<h2>Mistakes are a <em>procedure</em> problem, not a seeing problem</h2>
<div class="body split">
  <div class="col">
    <p class="lede">To deploy the gate, something must first notice the mistake. Video barely can: 0.58–0.63.</p>
    <p class="take">Knowing <b>which step</b> the person is on, with no video, beats every video model on <b>three</b> datasets (+0.16 to +0.22 AUROC).</p>
    <div class="nums">
      <div><b>{E2E_UN:.0f} / h</b><span>needless interruptions from the full chain (video → detector → gate) for <b>{E2E_NEED:.0f}</b> useful ones. The gate cuts {E2E_CUT:.0f}% of them, but <b>detection is the bottleneck</b>.</span></div>
      <div><b>{E2E_PERF:.0f}%</b><span>of interruptions would be useful with perfect detection + gate (57% without the gate).</span></div>
    </div>
  </div>
  <div class="fig">{chart_detect()}</div>
</div>
<p class="foot">Unseen sessions / people / videos · bootstrap CIs exclude 0 · full chain: detector recall 0.5, per hour of HoloAssist work · src/47–49, 51</p>
""", "Our third analysis asks why assistants miss mistakes at all, because the gate assumes something noticed the mistake first. Video barely beats chance. But knowing which step of the procedure the person is on, with no video at all, wins on all three datasets: HoloAssist, factory assembly and cooking. We then ran the whole chain end to end: the gate still removes a third of needless interruptions, but false alarms on correct actions swamp it. With perfect detection, seventy percent of interruptions would be useful. So detection is the bottleneck.", "Vaibhav")

ur = unneeded_rows
slide("10 · Impact", f"""
<h2>Fewer needless interruptions, and fixes at the source</h2>
<div class="body cols3 impact">
  <div class="col"><span class="mono k">In use · unneeded interruptions / h</span><div class="fig">{unneeded_svg}</div><p>Fewer than random muting in <b>38 / 38</b> runs. In seconds it is a wash: a comment saves only 0.44 s, so the time lesson is <b>say less</b>.</p></div>
  <div class="col"><span class="mono k">In training data · selectivity</span><div class="fig">{chart_datafix()}</div><p>Deleting 1.5% of turns (25% of corrections) lifts it from −0.01 to <b>0.32</b>. Turn mask released.</p></div>
  <div class="col"><span class="mono k">In the benchmark · F1</span><div class="fig">{chart_benchfix()}</div><p>If the reference is silent where people fix it alone, <b>good silence ranks first</b> (38 / 38).</p></div>
</div>
<p class="foot">src/41, 46 · seconds: net −28 s/h for gate vs −27 random at 1.7 s per interruption (backup) · corrections-only reference fix changed ~10 turns per run and failed its bar</p>
""", "Impact, at three points. In use: ProAssist interrupts people who were about to fix things themselves 14 times an hour; our gate cuts that to 5.7, below random muting in every run. In seconds it is a wash, so the time lesson is simply to say less. In training data: removing one and a half percent of turns makes the data selective, from zero to 0.32. In the benchmark: if the reference itself stays silent where people fix alone, good silence finally ranks first.", "Vaibhav")

slide("11 · Results vs what we set out to do", """
<h2>Nineteen tests set before running, and every Check-in 3 promise kept</h2>
<div class="body split even">
  <div class="col">
    <span class="mono k">Pass bars · 13 passed · 6 failed</span>
    <div class="score">
      <span class="ok">Gate beats random · 38/38</span><span class="ok">History ≠ instructor style</span><span class="ok">Video replaces action labels</span>
      <span class="ok">Video recognises actions</span><span class="ok">Gate on video labels · 38/38</span><span class="ok">Detection above chance</span>
      <span class="ok">Motion helps (+0.02)</span><span class="ok">Procedure beats video</span><span class="ok">Replicates on IMPACT</span>
      <span class="ok">Replicates on EgoPER</span><span class="ok">Beats random at every threshold</span><span class="ok">Main run, 3 thresholds</span>
      <span class="ok">Gate works in the full chain</span>
      <span class="x">‘Wait 2 s’ on real help</span><span class="x">Video of the error (0.13 &lt; 0.15)</span><span class="x">Video adds to labels</span>
      <span class="x">First second helps</span><span class="x">Corrections-only benchmark fix</span><span class="x">Deployable detection</span>
    </div>
  </div>
  <div class="col">
    <span class="mono k">Promised at Check-in 3 → status</span>
    <table class="prom fill">
      <tr><td>Silence gate on released outputs</td><td class="ok">done · 38 runs</td></tr>
      <tr><td>Self-fix-aware metric</td><td class="ok">done · tool + tests</td></tr>
      <tr><td>Harden the audit (matched placebo)</td><td class="ok">done · one claim withdrawn</td></tr>
      <tr><td>Predict ‘fixes it alone’ from video</td><td class="ok">done · replaces labels, adds nothing</td></tr>
      <tr><td class="dim">Beyond the plan</td><td class="dim">data fix · benchmark fix · detection on 3 datasets · full chain</td></tr>
    </table>
  </div>
</div>
<p class="foot">Also negative: person history, gaze and pupil add nothing to the forecast · ‘models inherit the habit’ and ‘instructors noticed’ withdrawn after stricter tests</p>
""", "Against our own plan. We wrote nineteen pass bars before running anything. Thirteen passed: the gate, its trade-off curve, the full chain, the history test, the video pipeline, and detection with two replications. Six failed, including our earlier favourite, waiting two seconds, and a deployable detector. We also withdrew two claims of our own after stricter tests. Everything promised at Check-in 3 is delivered, and we went beyond it.", "Vaibhav")

slide("12 · Limitations & future work", """
<h2>What we can’t claim, and what comes next</h2>
<div class="body cols2">
  <div class="col"><span class="mono k">Limitations</span><ul class="ticks fill">
    <li><b>Borrowed inputs.</b> Help efficacy and interruption costs come from other tasks; HoloAssist is observational.</li>
    <li><b>Partly circular label.</b> ‘Instructor-fixed’ means the instructor spoke; the gate learns from the same kind of label.</li>
    <li><b>Scope.</b> One synthetic dataset and model family; HoloAssist is the only public who-fixed-it data; 13 IMPACT people.</li>
    <li><b>No user study.</b> No direct measure of trust or annoyance.</li></ul></div>
  <div class="col"><span class="mono k">Future work</span><ul class="ticks fill">
    <li><b>Retrain</b> a proactive assistant on the fixed, selective data and score it.</li>
    <li><b>Procedure-aware detection:</b> recognise the action, track the step, then decide whether to speak.</li>
    <li><b>More who-fixed-it data.</b> EgoPER has no helper and only 42 self-corrections.</li>
    <li><b>User study</b> of trust and workload with the gate on and off.</li></ul></div>
</div>
<p class="foot">Efficacy from HoloAssist (observational) · interruption costs from desktop and voice-assistant lab studies · instructor-fixed defined by instructor speech</p>
""", "Limitations. Help efficacy and interruption costs are borrowed from other tasks, and HoloAssist is observational. The instructor-fixed label is partly circular. We audited one synthetic dataset and model family, HoloAssist is the only public data recording who fixed each mistake, and we ran no user study. Next: retrain an assistant on our fixed data, build procedure-aware detection, find more data that records who fixed each mistake, and run a user study on trust and workload.", "Vaibhav")

slide("13 · Conclusion", """
<h2 class="close">A good assistant mostly stays silent.<br><em>Today’s are taught to speak anyway.</em></h2>
<div class="body rows-1a">
  <div class="cols3 concl">
    <div><b>18% · 28%</b><p>Little to save and help is partial: speak mainly to novices facing something new.</p></div>
    <div><b>3% vs 34%</b><p>Real instructors vs training data on mistakes people fix alone, and the benchmark can’t tell.</p></div>
    <div><b>0.01 → 0.28</b><p>A score that sees good silence, and a cheap gate that works from video: unneeded interruptions 14 → 5.7 per hour.</p></div>
  </div>
  <div class="recs"><span class="mono k">For people who build assistants</span><p><b>Data:</b> generate corrections only where help is needed, at times a live assistant could know. <b>Benchmarks:</b> report the self-fix-aware score next to F1. <b>Systems:</b> track the procedure, default to silence.</p></div>
</div>
<p class="foot">Code, tables and tools: github.com/Mohil-Ahuja/help-wait-or-stay-silent · Jatin Sharma · Mohil Ahuja · Vaibhav Dabas</p>
""", "Three takeaways. Help rarely pays, so a good assistant mostly stays silent. Today's assistants are taught the opposite, and the benchmark can't tell. We built a score that can see good silence and a cheap gate, working even from video, that cuts needless interruptions by more than half. For builders: write corrections only where help is needed, report our score next to F1, and track the procedure before speaking. Thank you; we're happy to take questions.", "Vaibhav")

# ---------------- backup
crop = ROOT / "presentation" / "endterm" / "demo_crop.png"
import base64
demo_b64 = base64.b64encode(crop.read_bytes()).decode() if crop.exists() else ""
g = gi.groupby(["cond", "c"]).net_h.mean().unstack()
cond_name = {"none": "Released model", "session": "Our gate", "oracle": "Gate, true labels"}
rcond = ["random_mistakes"]
trs = "".join(f"<tr><td>{n}</td>" + "".join(f"<td class='m'>{g.loc[c, x]:+.1f}</td>" if x == 0.46 else f"<td class='m'>{g.loc[c, x]:+.0f}</td>" for x in (0.46, 1.7, 5.56)) + "</tr>"
              for c, n in list(cond_name.items())[:1] + [(rcond[0], "Random muting, same count")] + list(cond_name.items())[1:] if c in g.index)
slide("Backup A · Methods & validation", """
<h2>How we test, and the leaks we caught in our own work</h2>
<div class="body cols2">
  <div class="col"><span class="mono k">How we test</span><ul class="ticks fill">
    <li>Validation always on <b>unseen people</b> (IMPACT, leave-one-out), <b>sessions</b> or <b>tasks</b> (HoloAssist, GroupKFold).</li>
    <li>CIs from <b>cluster bootstrap</b> over people or videos, never single errors.</li>
    <li>PCA, scaling and encoders fit <b>inside each fold</b>.</li>
    <li>Random-muting control removes the <b>same number</b> of utterances, 50 draws.</li>
    <li>Unseen-task AUROC is the <b>mean over held-out task folds</b>; pooling all folds read 0.01–0.03 higher.</li></ul></div>
  <div class="col"><span class="mono k">Leaks and errors we caught</span><ul class="ticks fill">
    <li>Gate used the mistake’s duration → removed (0.278 → 0.283).</li>
    <li>Instructor score first counted corrections only (0.75) → like-for-like 0.67.</li>
    <li>Detection context used session length → removed (0.766 → 0.760).</li>
    <li>‘Instructors noticed self-fixes’ reversed under matched placebo → withdrawn.</li>
    <li>‘Wait 2 s’ won in simulation, lost on real help → withdrawn.</li>
    <li>Pooled unseen-task AUROC called conservative → it was 0.01–0.03 high; corrected.</li></ul></div>
</div>
<p class="foot">Backup · all scripts in src/, numbered in run order</p>""", "Backup for questions on method.", "", "backup")
slide("Backup B · Impact in seconds", f"""
<h2>In seconds, talking during mistakes loses time at almost any cost</h2>
<div class="body split even">
  <div class="col"><span class="mono k">Net seconds per hour of work, by cost of one interruption</span>
    <table class="prom num fill"><tr><th></th><th>0.46 s</th><th>1.7 s</th><th>5.56 s</th></tr>{trs}</table></div>
  <div class="col"><span class="mono k">Why</span>
    <p class="quote">A comment during a mistake saves only <b>0.44 s</b> on average. Once an interruption costs ≥ 1 s, talking during mistakes loses time for every version, even with perfect labels.</p>
    <p class="take">The gate’s value is <b>who</b> gets interrupted, not seconds.</p></div>
</div>
<p class="foot">Saving = 0.28 × time left in the mistake when the model first speaks; one interruption per mistake spoken on; rework not counted (generous to talking) · src/41</p>""", "Backup: impact in seconds.", "", "backup")
slide("Backup C · What we built", f"""
<h2>What we built, all public</h2>
<div class="body split">
  <div class="col"><div class="shotbox"><img class="shot" src="data:image/png;base64,{demo_b64}" alt="Session replay screenshot"></div><p class="cap2">Session replay: all 74 test sessions, unfiltered. ProAssist speaks on 82% of self-fixed mistakes; with the gate, 40%.</p></div>
  <div class="col"><ul class="ticks fill"><li><b>Audit pipeline</b> · synthetic dialogues vs who-fixed labels (src/30–39)</li><li><b>Score tool</b> · tools/sas_score.py + tests (always/never talk = 0, instructors 0.67)</li><li><b>Gate</b> · tools/selffix_gate.py · unseen sessions 0.05 → 0.35, mutes 4.5% of lines</li><li><b>Video pipeline</b> · hpc/holo_feats.py, 14,174 clips, checkpointed</li><li><b>Selective data mask</b> · data_fix_turn_mask.csv.gz</li></ul></div>
</div>
<p class="foot">github.com/Mohil-Ahuja/help-wait-or-stay-silent</p>""", "Backup: tools.", "", "backup")
it = imp.query("dataset=='IMPACT' and subset!='all'")
rows_e = "".join(f"<tr><td>{s.split(' ')[0]}</td><td class='m'>{int(it[(it.subset == s)].n.iloc[0])}</td><td class='m'>{it[(it.subset == s) & (it.model == 'V video')].auroc.iloc[0]:.2f}</td><td class='m'>{it[(it.subset == s) & (it.model == 'C context, annotated actions')].auroc.iloc[0]:.2f}</td></tr>" for s in it.subset.unique())
slide("Backup D · Video results in detail", f"""
<h2>Video results in detail</h2>
<div class="body cols2">
  <div class="col"><span class="mono k">‘Fixes it alone’ from video · unseen tasks, no drop · AUROC, mean over task folds</span>
    <table class="prom num fill"><tr><td>Action labels</td><td class="m">{vsf["labels"]:.3f}</td></tr><tr><td>Video 2 s before (no labels)</td><td class="m">{vsf["video pre"]:.3f}</td></tr><tr><td>Labels + video</td><td class="m">{vsf["labels + video pre"]:.3f}</td></tr><tr><td>Labels + person history</td><td class="m">{vsf["labels + history"]:.3f}</td></tr></table>
    <p class="cap2">Video replaces labels (pass) but adds nothing (+0.018, CI −0.003–0.040; fail).</p></div>
  <div class="col"><span class="mono k">IMPACT detection by error type · AUROC</span>
    <table class="prom num fill"><tr><th>type</th><th>n</th><th>video</th><th>procedure</th></tr>{rows_e}</table>
    <p class="cap2">Leave-one-person-out, 13 people.</p></div>
</div>
<p class="foot">src/44, 48</p>""", "Backup: video detail.", "", "backup")
slide("Backup E · Gate robustness", f"""
<h2>The gate under deployment conditions</h2>
<div class="body split">
  <div class="col"><ul class="ticks fill">
    <li><b>Scrambled labels:</b> 20% / 40% of actions wrong → 0.18 / 0.17.</li>
    <li><b>Without ‘drop’</b> (the easy case): 0.16, beats random in 31 / 38.</li>
    <li><b>Unseen task types, no ‘drop’:</b> near zero (0.01). Adding the person’s earlier mistakes lifts it to 0.18.</li>
    <li><b>Stable</b> for windows 1–5 s (0.26–0.29) and thresholds 0.3–0.7 (0.23–0.28).</li></ul></div>
  <div class="fig">{chart_robust()}</div>
</div>
<p class="foot">Self-fix-aware score, mean over 38 runs · src/37, 40, 43</p>""", "Backup: gate robustness.", "", "backup")

# ----------------------------------------------------------------- page
CSS = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
JS = (Path(__file__).parent / "deck.js").read_text(encoding="utf-8")
nmain = sum(1 for s in S if s["cls"] != "backup")
parts = []
for i, s in enumerate(S):
    num = f"{i:02d}" if s["cls"] != "backup" else "B"
    parts.append(f'<section class="slide {s["cls"]}" id="s{i + 1}" data-who="{s["who"]}" data-main="{1 if s["cls"] != "backup" else 0}">'
                 + (f'<div class="kicker"><span class="mono">{E(s["kicker"])}</span></div>' if s["kicker"] else "")
                 + s["body"]
                 + (f'<div class="pnum mono">{i:02d} / {nmain - 1:02d}</div>' if s["cls"] not in ("backup", "s-cover") else "")
                 + f'<aside class="notes"><b>{E(s["who"])}</b> {E(s["notes"])}</aside></section>')
words = sum(len(s["notes"].split()) for s in S if s["cls"] != "backup")
page = f"""<title>Help, Wait, or Stay Silent</title>
<meta name="description" content="DS4101 endterm deck">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter+Tight:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap">
<style>{CSS}</style>
<div class="stage" id="stage"><div class="canvas" id="canvas">
{''.join(parts)}
<div class="rib-wrap" id="ribwrap">{ribbon()}</div>
</div></div>
<div class="hud"><button id="prev" aria-label="Previous">←</button><span id="cnt" class="mono">1</span><button id="next" aria-label="Next">→</button><button id="ntog" class="mono">Notes</button></div>
<div class="npanel" id="npanel" hidden></div>
<script>{JS}</script>"""
OUT.write_text(page, encoding="utf-8")
print("slides", len(S), "main", nmain, "notes words", words, "~ %.1f min" % (words / 150), "bytes", len(page))
for s in S:
    if s["cls"] != "backup":
        print(f'{s["who"]:8s} {len(s["notes"].split()):4d}  {s["kicker"][:40]}')
