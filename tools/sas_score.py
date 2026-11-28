"""Self-fix-aware score (SAS) for any proactive assistant, scored against HoloAssist's who-fixed-it labels.

    python -I tools/sas_score.py utterances.csv [--post 3] [--boot 1000] [--json]

utterances.csv: one row per assistant utterance, columns  video,t  (video = HoloAssist session id,
t = seconds from session start).  Sessions not in the file are ignored; a session in the file with no
utterances in a window counts as silence there.  If several utterances share a mistake window, it counts once.

  help    = P(assistant speaks in [start, end+post] | mistake the real instructor had to correct)
  intrude = P(assistant speaks in [start, end+post] | mistake the person corrected alone)
  SAS     = help - intrude        (talks-always and never-talks both score 0; real instructors ~0.75)

95% CI from a session bootstrap.  Needs data/processed/holo_actions.parquet (holoassist_parse.py)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_mistakes(path=ROOT / "data" / "processed" / "holo_actions.parquet"):
    a = pd.read_parquet(path)
    kind = np.select([a.correctness.str.contains("by instructor", na=False),
                      a.correctness.str.contains("by student", na=False)], ["instructor", "self"], "other")
    m = a[kind != "other"].assign(kind=kind[kind != "other"])
    return m[["video", "task", "start", "end", "verb", "noun", "kind"]].reset_index(drop=True)


def per_session(utt, mistakes, post=3.0):
    """-> DataFrame per session: instr_spoken, instr_n, self_spoken, self_n."""
    rows = []
    ts_by = {v: np.sort(g.t.values) for v, g in utt.groupby("video")}
    for v, g in mistakes[mistakes.video.isin(ts_by)].groupby("video"):
        ts = ts_by[v]
        lo = np.searchsorted(ts, g.start.values, "left"); hi = np.searchsorted(ts, g.end.values + post, "right")
        sp = hi > lo
        isf = g.kind.values == "self"
        rows.append(dict(video=v, instr_spoken=sp[~isf].sum(), instr_n=(~isf).sum(),
                         self_spoken=sp[isf].sum(), self_n=isf.sum()))
    return pd.DataFrame(rows)


def score(tab, nboot=1000, seed=0):
    A = tab[["instr_spoken", "instr_n", "self_spoken", "self_n"]].to_numpy(float)
    t = A.sum(0)
    help_, intr = t[0] / t[1], t[2] / t[3]
    out = dict(sessions=len(A), n_instr=int(t[1]), n_self=int(t[3]), help=help_, intrude=intr, sas=help_ - intr)
    if nboot:
        rg = np.random.default_rng(seed)
        W = np.stack([np.bincount(rg.integers(0, len(A), len(A)), minlength=len(A)) for _ in range(nboot)])
        b = W @ A
        with np.errstate(invalid="ignore", divide="ignore"):
            j = b[:, 0] / b[:, 1] - b[:, 2] / b[:, 3]
        out["sas_lo"], out["sas_hi"] = np.nanpercentile(j, [2.5, 97.5])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv"); ap.add_argument("--post", type=float, default=3.0)
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    utt = pd.read_csv(a.csv)
    missing = {"video", "t"} - set(utt.columns)
    if missing:
        sys.exit(f"missing columns: {sorted(missing)}")
    r = score(per_session(utt, load_mistakes(), a.post), a.boot)
    if a.json:
        print(json.dumps({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}))
    else:
        print(f"{r['sessions']} sessions · {r['n_instr']} instructor-fixed · {r['n_self']} self-fixed mistakes")
        print(f"help    {r['help']:.3f}   (speaks on mistakes that needed the instructor)")
        print(f"intrude {r['intrude']:.3f}   (speaks on mistakes the person fixed alone)")
        ci = f"   95% CI {r['sas_lo']:.3f} to {r['sas_hi']:.3f}" if "sas_lo" in r else ""
        print(f"SAS     {r['sas']:+.3f}{ci}")


if __name__ == "__main__":
    main()
