import sys,os,warnings;warnings.filterwarnings('ignore')
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
OUT=os.environ.get('OUT','results_later_checks_rerun');os.makedirs(OUT,exist_ok=True)
import numpy as np,pandas as pd
import beta_confirm as bc,projected_search as m
from pls_reupload_study import rbf_grams
from sklearn.preprocessing import StandardScaler
b=bc.b;ps=bc.ps;w,W=int(sys.argv[1]),int(sys.argv[2]);rows=[]
for name in [*bc.OPENML,*bc.UCR][w::W]:
    X,y=bc.load(name);sp=b.resamples(y)
    for ri in range(20):
        tr,te=sp[ri];seed,yt,ye,a=b.BASE_SEED+ri,y[tr],y[te],len(tr);d=int((X[tr].std(0)>1e-12).sum());n=max(q for q in(4,8,12) if 2*q<=d)
        Z=np.vstack(b.reduce('pca',X[tr],X[te],yt,2*n,seed));sc=StandardScaler().fit(X[tr]);keep=X[tr].std(0)>1e-12
        F=np.vstack([sc.transform(X[tr]),sc.transform(X[te])])[:,keep];lo,hi=F[:a].min(0),F[:a].max(0)
        gl=m.coords(Z,.5,n,1,False);g=m.projected_gamma(gl[:a])
        for arm,G in(('once',{k:m._gauss(gl,k*g) for k in b.MULT}),('rbf_same',rbf_grams(Z)),('rbf_all',rbf_grams(np.pi*(F-lo)/(hi-lo)))):
            cv,s,C=ps.tune(G,yt,a,seed);rows.append(dict(dataset=name,resample=ri,n=n,arm=arm,cv=cv,key=s,C=C,test=b.score(G[s],C,yt,ye)))
    pd.DataFrame(rows).to_csv(f'{OUT}/rbf15_{w}.csv',index=False);print(name,flush=True)
