import pandas as pd,numpy as np
from scipy.stats import t
d=pd.read_csv('results_cz_mechanism/cells.csv');print(d.shape,d.isna().sum().sum(),d.duplicated(['dataset','resample','design']).sum(),d.groupby('dataset')['resample'].nunique().unique())
def ci(x):
    h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5;return f'{x.mean():5.2f} [{x.mean()-h:5.2f},{x.mean()+h:5.2f}] {(x>0).sum()}/{len(x)}'
def ds(g,x): return x.groupby([g.dataset,g.design]).mean().groupby('dataset').mean()
sub={'all':d,'no ozone':d[d.dataset!='ozone_8hr'],**{f'n={n}':d[d.n==n] for n in(4,8,12)},'same s':d[d.s_cz==d.s_no],'pca':d[d.design.str.startswith('pca')],'pls':d[d.design.str.startswith('pls')]}
for k,g in sub.items():
    for S in(1000,10000,100000):
        a,p,q=(g[f'acc_{x}_{S}'] for x in('cz_pair','no_pair','no_point'))
        print(k,S,'gain same est',ci(ds(g,a-p)),'| gain paper',ci(ds(g,a-q)),'| pair-point cost for no CZ',ci(ds(g,q-p)))
for dr in range(3):
    for S in(1000,10000,100000): print('draw',dr,S,ci(ds(d,d[f'acc_cz_pair_{S}_draw{dr}']-d[f'acc_no_pair_{S}_draw{dr}'])))
