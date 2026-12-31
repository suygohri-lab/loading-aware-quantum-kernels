# Best entangling fidelity design of every split (stored s, C), estimated per point with M random local settings,
# against the same circuit without CZ gates from 3 Pauli settings, and against pair circuits. Equal shots per circuit.
import sys,os,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import datasets_cv as D
from pls_reupload_study import reduce
from reupload_scaling_study import reupload_states
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score as BA
import spot_check as T
OUT=os.environ.get('OUT','results_later_checks_rerun');os.makedirs(OUT,exist_ok=True)
NEW={"qsar_biodeg":(1494,1055,41),"vehicle":(54,846,18),"segment":(40984,2310,18),"climate_crashes":(1467,540,20),"ozone_8hr":(1487,2534,72),"madelon":(1485,2600,500),"kc1":(1067,2109,21),"pc4":(1049,1458,37)}
UC={"gunpoint":("GunPoint",200,150),"italy_power":("ItalyPowerDemand",1096,24),"ecg_fivedays":("ECGFiveDays",884,136),"two_lead_ecg":("TwoLeadECG",1162,82)}
D.OPENML.update(NEW);D.UCR_TS.update(UC)
w,W,R=int(sys.argv[1]),int(sys.argv[2]),20
c=pd.concat([pd.read_csv('results_projected/joint_nocz/ps_cells.csv'),pd.read_csv('results_newdata/cells.csv')])
c=c[(c.family=='q')&(c.landmarks.astype(str)=='full')&c.design.str.match(r'(pca|pls)_n\d+_B\d')]
names=sorted(c.dataset.unique());jobs=[(n,r) for r in range(R) for n in names][w::W];cache={};rows=[]
def bl(X,s,n,B):
    P=[reupload_states(X[:,sum([[2*n*b+q,2*n*b+n+q] for b in range(B)],[])],s,1,B,cz=False) for q in range(n)];out=[]
    for p in P:
        z=p[:,0].conj()*p[:,1];out.append(np.stack([2*z.real,2*z.imag,abs(p[:,0])**2-abs(p[:,1])**2],1))
    return np.stack(out,1)                       # N x n x 3
def pk(a,b):
    K=1
    for q in range(a.shape[1]):K=K*(1+a[:,q]@b[:,q].T)/2
    return K
def clip1(K):
    K=(K+K.T)/2;np.fill_diagonal(K,1);e,V=np.linalg.eigh(K);return (V*e.clip(0))@V.T
for name,ri in jobs:
    if name not in cache:
        X,y,_=D.load_full(name,cache='data_cache')
        if name in("climate_crashes","segment"):X=X[:,2:]
        cache[name]=(X,y,D.resamples(y))
    X,y,sp=cache[name];tr,te=sp[ri];g=c[(c.dataset==name)&(c['resample']==ri)]
    cz=g[~g.design.str.endswith('_nocz')].sort_values(['cv_bacc','cost'],ascending=[False,True]).iloc[0]
    no=g[g.design==cz.design+'_nocz'].iloc[0];n,B=int(cz.n),int(cz.B);yt,ye=y[tr],y[te]
    A,E=reduce(cz.method,X[tr],X[te],yt,int(cz.k),D.BASE_SEED+ri)
    fit=lambda K,Ke,C:100*BA(ye,SVC(kernel='precomputed',C=C).fit(K,yt).predict(Ke))
    folds=list(StratifiedKFold(3,shuffle=True,random_state=D.BASE_SEED+ri).split(yt,yt))
    def fitn(K,Ke):
        v=[np.mean([100*BA(yt[b],SVC(kernel='precomputed',C=C).fit(K[np.ix_(a,a)],yt[a]).predict(K[np.ix_(b,a)])) for a,b in folds]) for C in(.1,1,10,100)]
        return fit(K,Ke,(.1,1,10,100)[int(np.argmax(v))])
    rng=np.random.default_rng([12,names.index(name),ri]);row=dict(dataset=name,resample=ri,n=n,B=B,N=len(tr),st_cz=100*cz.test_bacc,st_no=100*no.test_bacc)
    a,b=reupload_states(A,cz.s_star,n,B),reupload_states(E,cz.s_star,n,B);K0,K1=abs(a.conj()@a.T)**2,abs(b.conj()@a.T)**2
    row['cz_exact']=fit(K0,K1,cz.C_star)
    ra,rb=bl(A,no.s_star,n,B),bl(E,no.s_star,n,B);row['no_exact']=fit(pk(ra,ra),pk(rb,ra),no.C_star)
    for S in(1000,10000):
        u=np.triu(rng.binomial(S,K0.clip(0,1))/S,1);row[f'cz_pair_{S}']=fitn(clip1(u+u.T),rng.binomial(S,K1.clip(0,1))/S)
        q=lambda r:2*rng.binomial(S,((1+r)/2).clip(0,1))/S-1
        qa,qb=q(ra),q(rb);row[f'no_3set_{S}']=fitn(clip1(pk(qa,qa)),pk(qb,qa))
    acc={}
    a,b=a.astype(np.complex64),b.astype(np.complex64)
    for i in range(64):
        U=[T.haar(rng) for _ in range(n)];pa,pb=T.probs(a,U,n),T.probs(b,U,n)
        for S in(1000,10000):
            fa,fb=rng.multinomial(S,pa)/S,rng.multinomial(S,pb)/S;Af=T.Amul(fa,n)
            k=acc.setdefault(S,[0,0]);k[0]=k[0]+fa@Af.T;k[1]=k[1]+fb@Af.T
            if i+1 in(8,32,64):row[f'cz_rm{i+1}_{S}']=fitn(clip1(k[0]/(i+1)),k[1]/(i+1))
    rows.append(row);pd.DataFrame(rows).to_csv(f'{OUT}/per_point_{w}.csv',index=False)
print(w,len(rows),'done')
