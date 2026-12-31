# Referee spot check: (1) which bandwidths the fixed design selects; does a shorter grid keep accuracy;
# (2) per-point randomized-measurement estimate (Haug et al. 2023 type) of the entangling fidelity kernel.
import numpy as np, sys, time
from sklearn.datasets import load_breast_cancer,load_digits,load_wine
from sklearn.model_selection import StratifiedKFold,RepeatedStratifiedKFold,train_test_split
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as BA
GRID=[.002,.005,.01,.02,.05,.1,.25,.5,1,2,4,8];CS=[.1,1,10,100]
def data():
    out={}
    X,y=load_breast_cancer(return_X_y=True);i,_=train_test_split(np.arange(len(y)),train_size=500,stratify=y,random_state=2026);out['breast']=(X[i],y[i])
    out['wine']=load_wine(return_X_y=True)
    X,y=load_digits(return_X_y=True)
    for a,b in((3,8),(1,7),(4,9)):
        m=(y==a)|(y==b);out[f'digits{a}{b}']=(X[m],y[m])
    return out
def prep(Xtr,Xte,k):
    sc=StandardScaler().fit(Xtr);p=PCA(k,random_state=0).fit(sc.transform(Xtr));A,B=p.transform(sc.transform(Xtr)),p.transform(sc.transform(Xte))
    lo,hi=A.min(),A.max();f=lambda Z:np.clip((Z-lo)/(hi-lo),0,1)*np.pi   # one common range
    return f(A),f(B)
def bloch(X,n):   # one block without CZ
    t,p=X[:,:n],X[:,n:];a=np.sin(t)*np.cos(p);b=np.sin(t)*np.sin(p);c=np.cos(t)
    a2=np.cos(t)*a+np.sin(t)*c;c2=-np.sin(t)*a+np.cos(t)*c
    return np.concatenate([np.cos(p)*a2-np.sin(p)*b,np.sin(p)*a2+np.cos(p)*b,c2],1)
def kP(F,G,beta):return np.exp(-beta*(((F**2).sum(1)[:,None]+(G**2).sum(1)[None]-2*F@G.T).clip(0)))
def states(X,n,cz=True):
    t,p=X[:,:n],X[:,n:];N=len(X)
    D=np.ones(2**n)
    if cz:
        k=np.arange(2**n)
        for q in range(n-1):D*=1-2*(((k>>(n-1-q))&1)&((k>>(n-2-q))&1))
    def layer(psi):
        psi=psi.reshape((N,)+(2,)*n)
        for q in range(n):
            U=np.zeros((N,2,2),complex);c,s=np.cos(t[:,q]/2),np.sin(t[:,q]/2);e=np.exp(-.5j*p[:,q])
            U[:,0,0]=e*c;U[:,0,1]=-e*s;U[:,1,0]=e.conj()*s;U[:,1,1]=e.conj()*c
            psi=np.moveaxis(np.einsum('nab,nb...->na...',U,np.moveaxis(psi,q+1,1)),1,q+1)
        return psi.reshape(N,-1)
    z=np.zeros((N,2**n),complex);z[:,0]=1
    return layer(layer(z)*D)
def haar(rng):
    z=(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)));q,r=np.linalg.qr(z);d=np.diag(r);return q*(d/abs(d))
def probs(psi,Us,n):
    N=len(psi);psi=psi.reshape((N,)+(2,)*n)
    for q,U in enumerate(Us):psi=np.moveaxis(np.tensordot(psi,U.astype(psi.dtype),axes=(q+1,1)),-1,q+1)
    p=(abs(psi.reshape(N,-1))**2).astype(float);return p/p.sum(1,keepdims=True)
def Amul(f,n):
    N=len(f);f=f.astype(np.float32);g=f.reshape((N,)+(2,)*n);A=np.array([[1,-.5],[-.5,1]],np.float32)
    for q in range(n):g=np.moveaxis(np.tensordot(g,A,axes=(q+1,1)),-1,q+1)
    return g.reshape(N,-1)*2**n
def fit(Ktr,y,Kte,yte,C):return BA(yte,SVC(kernel='precomputed',C=C).fit(Ktr,y).predict(Kte))
def tune(kern,grid,y,seed=0):
    cv=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(y,y));best={}
    for s in grid:
        K=kern(s)
        for C in CS:
            best[(s,C)]=np.mean([fit(K[np.ix_(a,a)],y[a],K[np.ix_(b,a)],y[b],C) for a,b in cv])
    return best
def pick(b,grid):
    m=max(b[(s,C)] for s in grid for C in CS);c=[k for k in b if k[0] in grid and b[k]>=m-1e-12]
    return min(c,key=lambda k:(abs(np.log(k[0]/.25)),abs(np.log10(k[1])-.5)))
def main():
    D=data();rng=np.random.default_rng(7);sel=[];short={g:[] for g in('5','4','3')}
    G={'5':[.1,.25,.5,1,2],'4':[.25,.5,1,2],'3':[.25,.5,1]};R={}
    for name,(X,y) in D.items():
        for tr,te in RepeatedStratifiedKFold(n_splits=10,n_repeats=2,random_state=2026).split(X,y):
            n=12 if X.shape[1]>=24 else 4
            A,B=prep(X[tr],X[te],2*n)
            def kern(s,Q=None):
                F=bloch(s*A,n);b=1/(3*n*F.var());return kP(F if Q is None else bloch(s*Q,n),F,b)
            t=tune(kern,GRID,y[tr]);k=pick(t,GRID);full=fit(kern(k[0]),y[tr],kern(k[0],B),y[te],k[1]);sel.append(k[0])
            for g in G:
                k2=pick(t,G[g]);short[g].append(fit(kern(k2[0]),y[tr],kern(k2[0],B),y[te],k2[1])-full)
            for nq in(4,8):
                if 2*nq>X.shape[1]:continue
                A,B=prep(X[tr],X[te],2*nq)
                def kF(s):
                    p=states(s*A,nq);return abs(p.conj()@p.T)**2
                s,C=pick(t2:=tune(kF,GRID,y[tr]),GRID);pa,pb=states(s*A,nq),states(s*B,nq)
                ex=fit(abs(pa.conj()@pa.T)**2,y[tr],abs(pb.conj()@pa.T)**2,y[te],C)
                R.setdefault((nq,'exact'),[]).append((name,ex))
                Us=[[haar(rng) for _ in range(nq)] for _ in range(32)]
                Pa=[probs(pa,U,nq) for U in Us];Pb=[probs(pb,U,nq) for U in Us]
                for M in(8,32):
                    for S in(1000,10000,None):
                        Kt=0;Ke=0
                        for i in range(M):
                            fa,fb=(Pa[i],Pb[i]) if S is None else (rng.multinomial(S,Pa[i])/S,rng.multinomial(S,Pb[i])/S)
                            Afa=Amul(fa,nq);Kt=Kt+fa@Afa.T/M;Ke=Ke+fb@Afa.T/M
                        R.setdefault((nq,M,S),[]).append((name,fit(Kt,y[tr],Ke,y[te],C)))
                a0=abs(pa.conj()@pa.T)**2;b0=abs(pb.conj()@pa.T)**2
                for S in(1000,10000):
                    Kt=rng.binomial(S,a0.clip(0,1))/S;Kt=np.triu(Kt,1);Kt=Kt+Kt.T+np.eye(len(Kt));w,V=np.linalg.eigh(Kt);Kt=(V*w.clip(0))@V.T
                    R.setdefault((nq,'pair',S),[]).append((name,fit(Kt,y[tr],rng.binomial(S,b0.clip(0,1))/S,y[te],C)))
        print(name,'done',flush=True)
    sel=np.array(sel);print('selected s:',{s:int((sel==s).sum()) for s in GRID},'of',len(sel))
    for g in G:print('short grid',G[g],'mean change (points)',round(100*np.mean(short[g]),2))
    for nq in(4,8):
        base=np.array([v for _,v in R[(nq,'exact')]]);print('qubits',nq,'exact fidelity+CZ',round(100*base.mean(),1),'splits',len(base))
        for k in R:
            if k[0]==nq and k[1]!='exact':
                v=np.array([v for _,v in R[k]]);print('  ',k,'change',round(100*(v-base).mean(),2),{d:round(100*np.mean([a-b for (nm,a),b in zip(R[k],base) if nm==d]),1) for d in D if any(nm==d for nm,_ in R[k])})
if __name__=='__main__':main()
