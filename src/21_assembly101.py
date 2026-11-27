"""Replication of the ceiling on Assembly101 (unassisted toy assembly, 328 sequences, 48 actors).

Annotations: github.com/assembly-101/assembly101-mistake-detection (CC BY-NC 4.0), copied to
data/external/. Each coarse segment is labelled correct / mistake / correction.
    loose  = mistake + correction time,  strict = correction time only
Shares are frame ratios, so they do not depend on the frame rate (hours assume 30 fps).
Usage: python src/21_assembly101.py data/external/assembly101-mistake-detection/annots
"""
import sys, glob, os, re
import pandas as pd, numpy as np
FPS = 30.0
rows = []
for f in glob.glob(os.path.join(sys.argv[1], '*.csv')):
    m = re.search(r'action_both_(\d+)-(\w+?)_\d+_user_id_(\d{4}-\d\d-\d\d_\d{6})', os.path.basename(f))
    d = pd.read_csv(f, header=None, names=['start','end','verb','this','that','label','remark'])
    d = d[d.end > d.start]
    d['dur'] = (d.end - d.start) / FPS
    rows.append(dict(seq=os.path.basename(f), actor=m.group(1), toy=m.group(2), ts=m.group(3),
        total=(d.end.max()-d.start.min())/FPS, annotated=d.dur.sum(),
        mistake=d.loc[d.label=='mistake','dur'].sum(), correction=d.loc[d.label=='correction','dur'].sum(),
        n_mist=(d.label=='mistake').sum(), n_corr=(d.label=='correction').sum(), n=len(d)))
s = pd.DataFrame(rows)
print(f"sequences {len(s)}, actors {s.actor.nunique()}, hours {s.total.sum()/3600:.1f}")
print(f"mistakes {s.n_mist.sum()} ({s.n_mist.sum()/s.n.sum():.1%} of segments), corrections {s.n_corr.sum()}")
print(f"per sequence: mistakes median {s.n_mist.median()}, seqs with >=1 mistake {np.mean(s.n_mist>0):.0%}")
loose = (s.mistake+s.correction).sum()/s.total.sum(); strict = s.correction.sum()/s.total.sum()
pa = s.groupby('actor')[['mistake','correction','total']].sum()
rng = np.random.default_rng(0); bl=[]; bs=[]
for _ in range(2000):
    i = rng.choice(len(pa), len(pa)); x = pa.iloc[i]
    bl.append((x.mistake+x.correction).sum()/x.total.sum()); bs.append(x.correction.sum()/x.total.sum())
print(f"CEILING loose {loose:.1%} (CI {np.percentile(bl,2.5):.1%}-{np.percentile(bl,97.5):.1%}), strict {strict:.1%} (CI {np.percentile(bs,2.5):.1%}-{np.percentile(bs,97.5):.1%})")
share = ((pa.mistake+pa.correction)/pa.total).sort_values(ascending=False)
c = (pa.mistake+pa.correction).sort_values(ascending=False).cumsum()/(pa.mistake+pa.correction).sum()
print(f"actor-level share: median {share.median():.1%}, top-quartile {share.quantile(.75):.1%}; top 20% of actors hold {c.iloc[int(round(.2*len(c)))-1]:.0%} of saveable time")
# practice: order of sequences per actor
s = s.sort_values(['actor','ts']); s['rank'] = s.groupby('actor').cumcount()
s['share'] = (s.mistake+s.correction)/s.total
print(s.groupby(s['rank'].clip(upper=4)).agg(n=('share','size'), share=('share','mean'), mist=('n_mist','mean')).round(3))
import statsmodels.formula.api as smf
m = smf.ols('share ~ rank + C(actor)', data=s).fit(cov_type='cluster', cov_kwds={'groups': s.actor.astype('category').cat.codes})
print(f"within-actor practice slope {m.params['rank']:.4f} per sequence, p={m.pvalues['rank']:.3f}")
s.to_csv(os.path.join(os.path.dirname(__file__), '..', 'results', 'tables', 'a101_sequences.csv'), index=False)
