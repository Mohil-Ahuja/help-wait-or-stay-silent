"""Sanity tests for sas_score.py.  python -I -m pytest tools/test_sas_score.py  (or run directly)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import sas_score as S

M = S.load_mistakes()
VIDS = M.video.unique()


def run(utt, **k):
    return S.score(S.per_session(utt, M, **k), nboot=200)


def test_always_talks_scores_zero():
    # one utterance every 0.25 s through every session -> speaks in every window
    utt = pd.concat([pd.DataFrame(dict(video=v, t=np.arange(0, g.end.max() + 5, 0.25)))
                     for v, g in M.groupby("video")])
    r = run(utt)
    assert r["help"] == 1 and r["intrude"] == 1 and r["sas"] == 0


def test_never_talks_scores_zero():
    utt = pd.DataFrame(dict(video=VIDS, t=-100.0))   # sessions present, nothing near any mistake
    r = run(utt)
    assert r["help"] == 0 and r["intrude"] == 0 and r["sas"] == 0


def test_oracle_scores_one():
    instr = M[M.kind == "instructor"]
    utt = pd.DataFrame(dict(video=instr.video, t=instr.start + 0.1))
    utt = pd.concat([utt, pd.DataFrame(dict(video=VIDS, t=-100.0))])
    r = run(utt)
    # an utterance at an instructor-fixed mistake can fall inside an overlapping self-fixed window
    assert r["help"] == 1 and r["intrude"] < 0.05 and r["sas"] > 0.95


def test_random_talk_is_near_zero():
    rg = np.random.default_rng(1)
    utt = pd.concat([pd.DataFrame(dict(video=v, t=rg.uniform(0, g.end.max(), max(3, int(g.end.max() / 20)))))
                     for v, g in M.groupby("video")])
    r = run(utt)
    assert abs(r["sas"]) < 0.08 and r["sas_lo"] < 0.05


def test_real_instructors_reproduce_paper_number():
    conv = pd.read_parquet(S.ROOT / "data" / "processed" / "holo_conv.parquet")
    ins = conv[conv.purpose.str.startswith("instructor")].rename(columns={"start": "t"})[["video", "t"]]
    r = run(ins)
    assert 0.6 < r["sas"] < 0.9, r
    print("real instructors:", {k: round(float(v), 3) for k, v in r.items()})


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
