import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import pandas as pd,numpy as np,glob,sys
from scipy.stats import t
d0=sys.argv[1] if len(sys.argv)>1 else '.'
def ci(x):
    m=x.mean();h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    return f'{m:6.2f} [{m-h:6.2f},{m+h:6.2f}] positive on {(x>0).sum()} of {len(x)}'
for M in 'AB':
    f=sorted(glob.glob(f'{d0}/{M}_*.csv'))
    if not f:continue
    d=pd.concat([pd.read_csv(x) for x in f]);pairs=d.groupby(['dataset','design']).ngroups
    print(f'\n=== Analysis {M}: {len(d)} rows, {d.dataset.nunique()} datasets, {pairs} design-dataset pairs, splits {d['resample'].nunique()}; max |recomputed-saved| {max(abs(d.exact_cz-d.saved_cz).max(),abs(d.exact_no-d.saved_no).max()):.1e}')
    subs=[('all',d)]+([('best design only',d[d.best])] if M=='A' else [])+[('without ozone',d[d.dataset!='ozone_8hr'])]+[(f'{n} qubits',d[d.n==n]) for n in (4,8,12)]
    for lab,g in subs:
        print('--',lab)
        for S in('exact',1000,10000,100000):
            a,b=(('exact_cz','exact_no') if S=='exact' else (f'cz_{S}',f'no_{S}'))
            pdv=(g[a]-g[b]).groupby([g.dataset,g.design]).mean().groupby('dataset').mean() if M=='A' else (g[a]-g[b]).groupby(g.dataset).mean()
            print(f'  CZ minus no CZ, {S}:',ci(pdv))
        if lab=='all':
            for S in(1000,10000,100000):
                for k in('cz','no'):print(f'  {k} loss to exact at {S}:',ci((g[f'{k}_{S}']-g[f'exact_{k}']).groupby(g.dataset).mean()))
