"""Usage: python finite_shots/equal_shots.py MODE WORKER WORKERS   (MODE A or B, see PLAN.md). Run in the code folder. Environment: REPO (default ..), CELLS, CACHE (datasets), OUT, R (splits), DRAW (noise draw, default 0)."""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import os,sys,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
REPO=os.environ.get('REPO','..')
CELLS=os.environ.get('CELLS',REPO+'/results/results_newdata/cells.csv');CACHE=os.environ.get('CACHE','data_cache');OUT=os.environ.get('OUT','.')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import datasets_cv as D
from pls_reupload_study import reduce
from reupload_scaling_study import reupload_states
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedKFold
D.OPENML.update({"qsar_biodeg":(1494,1055,41),"vehicle":(54,846,18),"segment":(40984,2310,18),"climate_crashes":(1467,540,20),"ozone_8hr":(1487,2534,72),"madelon":(1485,2600,500),"kc1":(1067,2109,21),"pc4":(1049,1458,37)})
D.UCR_TS.update({"gunpoint":("GunPoint",200,150),"italy_power":("ItalyPowerDemand",1096,24),"ecg_fivedays":("ECGFiveDays",884,136),"two_lead_ecg":("TwoLeadECG",1162,82)})
GRID=[.002,.005,.01,.02,.05,.1,.25,.5,1,2,4,8];CS=[.1,1,10,100];SH=(1000,10000,100000)
mode,w,W=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
c=pd.concat([pd.read_csv(REPO+'/results/results_projected/joint_nocz/ps_cells.csv'),pd.read_csv(CELLS)])
c=c[(c.family=='q')&(c.landmarks.astype(str)=='full')&c.design.str.match(r'(pca|pls)_n\d+_B\d')]
names=sorted(c.dataset.unique());R=int(os.environ.get('R',20));jobs=[(n,r) for r in range(R) for n in names][w::W];cache={};rows=[]
def bloch(X,s,n,B):
    out=[]
    for q in range(n):
        p=reupload_states(X[:,sum([[2*n*b+q,2*n*b+n+q] for b in range(B)],[])],s,1,B,cz=False);z=p[:,0].conj()*p[:,1]
        out.append(np.stack([2*z.real,2*z.imag,abs(p[:,0])**2-abs(p[:,1])**2],1))
    return np.stack(out,1)
def pk(a,b):
    K=1
    for q in range(a.shape[1]):K=K*(1+a[:,q]@b[:,q].T)/2
    return K
def psd(K):
    K=(K+K.T)/2;np.fill_diagonal(K,1);e,V=np.linalg.eigh(K);return (V*e.clip(0))@V.T
def fit(K,y,Ke,ye,C):return 100*BA(ye,SVC(kernel='precomputed',C=C).fit(K,y).predict(Ke))
def cv(K,y,f):return [np.mean([fit(K[np.ix_(t,t)],y[t],K[np.ix_(v,t)],y[v],C) for t,v in f]) for C in CS]
def noisy(kind,A,E,s,n,B,S,rng):
    """returns noisy (train kernel, test kernel); S=None exact"""
    if kind=='cz':
        a,e=reupload_states(A,s,n,B),reupload_states(E,s,n,B);K0,K1=abs(a.conj()@a.T)**2,abs(e.conj()@a.T)**2
        def f(S):
            if S is None:return K0,K1
            u=np.triu(rng.binomial(S,K0.clip(0,1))/S,1);return psd(u+u.T),rng.binomial(S,K1.clip(0,1))/S
    else:
        a,e=bloch(A,s,n,B),bloch(E,s,n,B)
        def f(S):
            if S is None:return pk(a,a),pk(e,a)
            q=lambda r:2*rng.binomial(S,((1+r)/2).clip(0,1))/S-1
            qa,qe=q(a),q(e);return psd(pk(qa,qa)),pk(qe,qa)
    return f
for name,ri in jobs:
    if name not in cache:
        X,y,_=D.load_full(name,cache=CACHE)
        if name in("climate_crashes","segment"):X=X[:,2:]
        cache[name]=(X,y,D.resamples(y))
    X,y,sp=cache[name];tr,te=sp[ri];yt,ye=y[tr],y[te];g=c[(c.dataset==name)&(c['resample']==ri)].set_index('design')
    cz=g[~g.index.str.endswith('_nocz')].sort_values(['cv_bacc','cost'],ascending=[False,True]);best=cz.index[0]
    if mode=='B':cz=cz.iloc[:1]
    for des,p in cz.iterrows():
        tw=g.loc[des+'_nocz'];n,B=int(p.n),int(p.B);A,E=reduce(p.method,X[tr],X[te],yt,int(p.k),D.BASE_SEED+ri)
        row=dict(dataset=name,resample=ri,design=des,n=n,B=B,N=len(tr),best=des==best,saved_cz=100*p.test_bacc,saved_no=100*tw.test_bacc)
        rng=np.random.default_rng([(21 if mode=='A' else 22)+100*int(os.environ.get('DRAW',0)),names.index(name),ri,sorted(g.index).index(des)])
        folds=list(StratifiedKFold(3,shuffle=True,random_state=D.BASE_SEED+ri).split(yt,yt))
        for kind,q in(('cz',p),('no',tw)):
            f=noisy(kind,A,E,q.s_star,n,B,None,rng);K,Ke=f(None);row['exact_'+kind]=fit(K,yt,Ke,ye,q.C_star)
            if mode=='A':
                for S in SH:
                    K,Ke=f(S);v=cv(K,yt,folds);row[f'{kind}_{S}']=fit(K,yt,Ke,ye,CS[int(np.argmax(v))])
            else:
                bst={S:(-1,None,None) for S in SH}
                for s in GRID:
                    f=noisy(kind,A,E,s,n,B,None,rng)
                    for S in SH:
                        K,Ke=f(S);v=cv(K,yt,folds);i=int(np.argmax(v))
                        if v[i]>bst[S][0]+1e-12:bst[S]=(v[i],s,fit(K,yt,Ke,ye,CS[i]))
                for S in SH:row[f'{kind}_{S}']=bst[S][2];row[f's_{kind}_{S}']=bst[S][1]
        rows.append(row)
    pd.DataFrame(rows).to_csv(f'{OUT}/{mode}_{w}.csv',index=False)
print(mode,w,len(rows),'done')
