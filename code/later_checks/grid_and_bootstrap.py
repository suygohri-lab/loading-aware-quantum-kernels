import pandas as pd,numpy as np,glob
from scipy.stats import t as T
def ci(v):
    v=np.asarray(v);n=len(v);h=T.ppf(.975,n-1)*v.std(ddof=1)/n**.5;return f'{v.mean():.2f} [{v.mean()-h:.2f},{v.mean()+h:.2f}] n={n}'
R=''  # run from the results folder

K=['dataset','resample'];from math import log,exp
f=pd.read_csv(R+'results_faircost/selected.csv');h=pd.read_csv(R+'results_faircost/selected_new.csv');print(h.rule.unique(),f[f.rule=='fixed'].head(2).T)
gm=lambda x:np.exp(np.log(x).mean())
for nm,d in(('14',f),('12',h)):
    P={r:g.set_index(K) for r,g in d.groupby('rule')};
    for ref in ('cz_f_best','f_best'):
        if ref not in P: print(nm,'no',ref);continue
        x=P[ref];y=P['fixed'].reindex(x.index);rt=x.cost/y.cost;rc=x.circuits/y.circuits
        nc=x.nocz.astype(str)=='True';print(nm,ref,'gates',gm(rt.groupby('dataset').apply(gm)).round(2),'circuits',gm(rc.groupby('dataset').apply(gm)).round(1),'share nocz',nc.mean().round(3),'ratio nocz',gm(rt[nc]) if nc.any() else None,'cz',gm(rt[~nc]))
        for mt in('pca','pls'):
            k=(x.method==mt)&~nc;print('   ',mt,k.sum(),'circ ratio',gm(rc[k]).round(1),'range',rc[k].min().round(1),rc[k].max().round(1),'circuits ex',x.circuits[k].head(2).tolist(),y.circuits[k].head(2).tolist())
# saving bootstrap
c=pd.read_csv(R+'results_beta_confirm/cells.csv');W=c.groupby(K+['shots','arm']).test.mean().unstack(['shots','arm'])*100
SH=[s for s in sorted(c.shots.unique()) if s];ds=W.index.get_level_values(0).unique();sz=c.drop_duplicates(K).set_index(K);print(SH)
def c5(x):
    x=np.asarray(x);n=len(x);s=np.sqrt((1/n+1/9)*x.var(ddof=1));return x.mean()-T.ppf(.975,n-1)*s
arr={(S,a):(W[S][a]-W[0].tune_s).unstack('resample').reindex(ds).values for S in SH for a in('tune_s','once','fixed')}
def need(a,idx):
    ok=[c5(arr[S,a][idx].mean(0))>-2 for S in SH]
    return next((SH[i] for i in range(len(SH)) if all(ok[i:])),np.nan)
print(need('tune_s',range(15)),need('once',range(15)))
rng=np.random.default_rng(0);out=[]
rt={G:gm((G*sz.ntr+sz.nte)/(sz.ntr+sz.nte)) for G in(3,5,12)};print(rt)
for _ in range(5000):
    i=rng.integers(0,15,15);out.append((need('tune_s',i),need('once',i)))
o=pd.DataFrame(out,columns=['t','o']);print(o.value_counts(normalize=True,dropna=False).head(12));r=rt[12]*o.t/o.o
r=r.fillna(0);print('saving quantiles',r.quantile([.025,.05,.5,.95,.975]).round(2).to_dict(),'P>1',(r>1).mean())
for S in(1000,2000):
    d=(W[10*S]['once']-W[S]['tune_s']).groupby('dataset').mean();print('10x shots once - tune',S,'datasets units',ci(d))
b1=pd.read_csv(R+'results_beta_tuning/cells.csv')
