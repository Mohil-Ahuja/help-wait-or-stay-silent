"""Self-fix gate: decides, at the moment a mistake starts, whether an assistant should hold its tongue.

Uses only what is known at onset (deployable): the action verb, the object noun, seconds into the session,
and how many mistakes came before.  Trained on all 7,113 HoloAssist mistakes with who-fixed-it labels.
Held-out quality (out-of-fold by session, src/37 with CAUSAL=1): AUROC 0.85 (0.77 without 'drop'; 0.78 on
unseen task types).  Assumes something else has detected that a mistake is happening.

    from selffix_gate import SelfFixGate
    g = SelfFixGate.fit()                      # or SelfFixGate.load("gate.joblib")
    g.p_self_fix("drop", "screw", t_in=95.0, k_prev=2)      # -> probability
    g.decide("drop", "screw", 95.0, 2)                      # -> "mute" or "speak"
    kept = g.filter(utterances, mistakes)                   # wrap any assistant's stream

CLI:  python -I tools/selffix_gate.py fit gate.joblib  |  python -I tools/selffix_gate.py demo"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from sas_score import load_mistakes

FEATS, CAT = ["verb", "noun", "t_in", "k_prev"], ["verb", "noun"]


def _x(verb, noun, t_in, k_prev):
    return pd.DataFrame(dict(verb=np.atleast_1d(verb), noun=np.atleast_1d(noun),
                             t_in=np.log1p(np.atleast_1d(t_in).astype(float)),
                             k_prev=np.atleast_1d(k_prev).astype(float)))


class SelfFixGate:
    def __init__(self, pipe, tau=0.5, post=3.0):
        self.pipe, self.tau, self.post = pipe, tau, post

    @classmethod
    def fit(cls, mistakes=None, tau=0.5, post=3.0):
        m = (load_mistakes() if mistakes is None else mistakes).sort_values(["video", "start"])
        m = m.assign(k_prev=m.groupby("video").cumcount())
        pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT),
                                                ("n", StandardScaler(), ["t_in", "k_prev"])]),
                             LogisticRegression(C=0.3, max_iter=3000))
        pipe.fit(_x(m.verb, m.noun, m.start, m.k_prev), (m.kind == "self").astype(int))
        return cls(pipe, tau, post)

    def p_self_fix(self, verb, noun, t_in, k_prev):
        p = self.pipe.predict_proba(_x(verb, noun, t_in, k_prev))[:, 1]
        return float(p[0]) if p.size == 1 else p

    def decide(self, verb, noun, t_in, k_prev):
        return "mute" if self.p_self_fix(verb, noun, t_in, k_prev) > self.tau else "speak"

    def filter(self, utterances, mistakes):
        """utterances: DataFrame video,t,(...); mistakes: DataFrame video,start,end,verb,noun (detected live).
        Returns utterances with a boolean 'muted' column: inside [start, end+post] of a mistake the gate mutes."""
        m = mistakes.sort_values(["video", "start"]).copy()
        m["k_prev"] = m.groupby("video").cumcount()
        m["p"] = self.p_self_fix(m.verb.values, m.noun.values, m.start.values, m.k_prev.values)
        g = m[m.p > self.tau]
        u = utterances.copy(); u["muted"] = False
        for v, gg in g.groupby("video"):
            idx = u.index[u.video == v]; t = u.loc[idx, "t"].values
            u.loc[idx, "muted"] = ((t[None] >= gg.start.values[:, None]) & (t[None] <= gg.end.values[:, None] + self.post)).any(0)
        return u

    def save(self, path):
        import joblib; joblib.dump(dict(pipe=self.pipe, tau=self.tau, post=self.post), path)

    @classmethod
    def load(cls, path):
        import joblib; d = joblib.load(path); return cls(d["pipe"], d["tau"], d["post"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    g = SelfFixGate.fit()
    if cmd == "fit":
        g.save(sys.argv[2]); print("saved", sys.argv[2])
    else:
        for args in [("drop", "screw", 120, 3), ("drop", "lens", 20, 0), ("insert", "battery", 60, 1),
                     ("rotate", "lens", 15, 1), ("press", "button", 10, 0), ("attach", "leg", 300, 5)]:
            print(f"{args[0]:>7} {args[1]:<8} t={args[2]:>4}s k={args[3]}  P(fixes alone)={g.p_self_fix(*args):.2f}  -> {g.decide(*args)}")
