import pandas as pd
from scipy.stats import t
d=pd.read_csv('results_noise_structure/cells.csv');print(d.shape,'missing',d.isna().sum().sum(),'duplicates',d.duplicated(['dataset','resample','design']).sum(),'splits',d.groupby('dataset')['resample'].nunique().unique())
def ci(x):
    h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5;return f'{x.mean():5.2f} [{x.mean()-h:5.2f},{x.mean()+h:5.2f}] {(x>0).sum()}/{len(x)}'
def ds(g,x): return x.groupby([g.dataset,g.design]).mean().groupby('dataset').mean()
pilot=['kc1','ecg_fivedays','breast_us','breast_cancer']
sub={'all':d,'without the 4 pilot datasets':d[~d.dataset.isin(pilot)],'without pilot and wine, digits17':d[~d.dataset.isin(pilot+['wine','digits17'])],'without ozone':d[d.dataset!='ozone_8hr'],'pca':d[d.design.str.startswith('pca')],'pls':d[d.design.str.startswith('pls')]}
P=[('scaled','point'),('pair','sized'),('fresh','point'),('indep','scaled')]
for k,g in sub.items():
    for a,b in P: print(f'{k:<34}{a} - {b}: extra loss at 1000 shots',ci(ds(g,g[f'acc_{b}_1000']-g[f'acc_{a}_1000'])))
for r in range(3):
    for a,b in P: print('draw',r,a,'-',b,ci(ds(d,d[f'acc_{b}_1000_draw{r}']-d[f'acc_{a}_1000_draw{r}'])))
w=d.groupby('dataset').mean(numeric_only=True);print('centred prediction error at 1000 shots: sized/pair',(w.errpred_sized_1000/w.errpred_pair_1000).mean().round(3),'; centred training error sized/pair',(w.err_sized_1000/w.err_pair_1000).describe()[['min','mean','max']].round(3).to_dict())
