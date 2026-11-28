"""Builds the three endterm SVG charts from the result tables; prints them as a JSON dict."""
import json, sys
import pandas as pd
T = sys.argv[1]
out = {}

# ---- 1. strip plot: SAS per run by condition (all mistakes)
d = pd.read_csv(f"{T}/selfaware_metric_causal1.csv")
INSTR = 0.67   # real instructors, any speech, all sessions (tools/test_sas_score.py)
rows = [("none", "Released models", "f-err"), ("random", "Muted at random", "f-ink3"),
        ("session", "Our gate", "f-sig"), ("oracle", "Gate, true labels", "f-cool")]
X0, X1, V0, V1 = 300, 1020, -0.1, 1.0
x = lambda v: X0 + (v - V0) / (V1 - V0) * (X1 - X0)
s = [f'<svg viewBox="0 0 1180 400" width="1180" height="400" role="img" aria-label="Self-fix-aware score of 38 released ProAssist runs: released models and random muting near 0, our gate about 0.28, gate with true labels about 0.59, real instructors about 0.67. Benchmark F1 is about the same in all four.">']
for t in [0, 0.25, 0.5, 0.75, 1.0]:
    s.append(f'<line x1="{x(t):.0f}" y1="20" x2="{x(t):.0f}" y2="330" class="s-rule" stroke-dasharray="3 5"/>'
             f'<text x="{x(t):.0f}" y="356" text-anchor="middle" class="t-ink3" font-size="15">{t:g}</text>')
s.append(f'<line x1="{x(INSTR):.0f}" y1="20" x2="{x(INSTR):.0f}" y2="330" class="s-ink" stroke-width="2" stroke-dasharray="7 5"/>'
         f'<text x="{x(INSTR)-8:.0f}" y="36" text-anchor="end" class="t-ink" font-size="15" font-weight="600">REAL INSTRUCTORS ≈ {INSTR:.2f}</text>')
s.append(f'<text x="{X1+40}" y="36" class="t-ink3" font-size="14" letter-spacing="1">BENCHMARK F1</text>')
for i, (c, lab, cls) in enumerate(rows):
    y = 80 + i * 70; v = d[d.cond == c]
    s.append(f'<text x="0" y="{y+7}" class="t-ink" font-size="20">{lab}</text>')
    for j, val in enumerate(v.sas):
        jit = ((j * 7) % 11 - 5) * 2.2
        s.append(f'<circle cx="{x(val):.1f}" cy="{y+jit:.1f}" r="7" class="{cls}" stroke="var(--paper)" stroke-width="1.5"/>')
    m = v.sas.mean()
    s.append(f'<line x1="{x(m):.1f}" y1="{y-24}" x2="{x(m):.1f}" y2="{y+24}" class="s-ink" stroke-width="3"/>')
    s.append(f'<text x="{x(m):.1f}" y="{y-30}" text-anchor="middle" class="t-ink" font-size="17" font-weight="700">{m:.2f}</text>')
    f1 = v.f1.mean() if c != "random" else None
    f1txt = f"{f1:.3f}" if f1 is not None else "≈ gate"
    s.append(f'<text x="{X1+40}" y="{y+7}" class="t-ink2" font-size="19">{f1txt}</text>')
s.append(f'<text x="{X0}" y="388" class="t-ink3" font-size="14" letter-spacing="1">SELF-FIX-AWARE SCORE · ONE DOT = ONE RELEASED RUN</text>')
s.append('</svg>')
out["strip"] = "".join(s)

# ---- 2. robustness bars: gate SAS under deployment stresses
mean = lambda suf, c, v="1": pd.read_csv(f"{T}/selfaware_metric_causal{v}{suf}.csv").query("cond == @c").sas.mean()
items = [("Clean labels, unseen sessions", mean("", "session"), "f-sig"), ("20% of actions mislabelled", mean("_noise20", "session"), "f-sig"),
         ("40% of actions mislabelled", mean("_noise40", "session"), "f-sig"), ("Without 'drop' mistakes", mean("_nodrop", "session"), "f-sig"),
         ("Unseen task types", mean("", "task"), "f-cool"), ("Unseen tasks, no 'drop'", mean("_nodrop", "task"), "f-err"),
         ("…same, + person's history", mean("_nodrop", "task", "2"), "f-cool"),
         ("Random silencing (control)", mean("", "random"), "f-rule")]
print({k: round(v, 3) for k, v, _ in items}, file=__import__("sys").stderr)
W0, W1 = 360, 840; sc = lambda v: (v / 0.30) * (W1 - W0)
s = ['<svg viewBox="0 0 900 486" width="820" height="443" role="img" aria-label="Gate score under deployment stresses: ' + ", ".join(f"{a} {b:.2f}" for a, b, _ in items) + '">']
for i, (lab, v, cls) in enumerate(items):
    y = 20 + i * 56
    s.append(f'<text x="0" y="{y+25}" class="t-ink" font-size="19">{lab}</text>')
    s.append(f'<rect x="{W0}" y="{y+6}" width="{max(sc(v),3):.0f}" height="28" class="{cls}"/>')
    s.append(f'<text x="{W0+max(sc(v),3)+10:.0f}" y="{y+27}" class="t-ink" font-size="19" font-weight="600">{v:.2f}</text>')
s.append(f'<line x1="{W0}" y1="10" x2="{W0}" y2="466" class="s-ink" stroke-width="2"/>')
s.append(f'<text x="{W0}" y="484" class="t-ink3" font-size="14" letter-spacing="1">SELF-FIX-AWARE SCORE OF THE GATE · MEAN OF 38 RUNS</text>')
s.append('</svg>')
out["robust"] = "".join(s)

# ---- 3. unneeded interruptions per hour
g = pd.read_csv(f"{T}/gate_impact_causal1.csv"); g = g[g.c == 1.0].groupby("cond")[["unneeded_h", "interruptions_h"]].mean()
items = [("Released model", g.loc["none"], "f-err"), ("Random silencing, same no. of mistakes", g.loc["random_mistakes"], "f-ink3"),
         ("Our gate", g.loc["session"], "f-sig"), ("Gate, true labels", g.loc["oracle"], "f-cool")]
B0, B1 = 0, 640; sc = lambda v: v / 15 * (B1 - B0)
s = ['<svg viewBox="0 0 760 340" width="700" height="313" role="img" aria-label="Unneeded interruptions per hour: ' + ", ".join(f"{a} {r.unneeded_h:.1f}" for a, r, _ in items) + '">']
for i, (lab, r, cls) in enumerate(items):
    y = 10 + i * 78
    s.append(f'<text x="0" y="{y+18}" class="t-ink" font-size="18">{lab}</text>')
    s.append(f'<rect x="0" y="{y+28}" width="{max(sc(r.unneeded_h),3):.0f}" height="30" class="{cls}"/>')
    s.append(f'<text x="{max(sc(r.unneeded_h),3)+12:.0f}" y="{y+51}" class="t-ink" font-size="22" font-weight="700">{r.unneeded_h:.1f}</text>')
s.append('<text x="0" y="334" class="t-ink3" font-size="14" letter-spacing="1">UNNEEDED INTERRUPTIONS PER HOUR (MODEL SPEAKS ON A SELF-FIXED MISTAKE)</text></svg>')
out["unneeded"] = "".join(s)
print(json.dumps(out))
