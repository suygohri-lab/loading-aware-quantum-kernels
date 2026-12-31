"""Numbers and tables of the checks added for v15 (Section S9). Writes v15_numbers.txt, stab_gain.tex, stab_subsets.tex, stab_rbf.tex, stab_perpoint.tex"""
import pandas as pd,numpy as np,glob,json,os
from scipy.stats import t as T
O=os.environ.get('OUT','results_later_checks_rerun')+'/';F='';os.makedirs(O,exist_ok=True);K=['dataset','resample']
def st(v):
    v=np.asarray(v,float);n=len(v);h=T.ppf(.975,n-1)*v.std(ddof=1)/n**.5;return v.mean(),v.mean()-h,v.mean()+h
def r1(x,d=1):
    s=f'{x:.{d}f}';return s[1:] if float(s)==0 and s[0]=='-' else s
def tx(v,d=1):m,l,h=st(v);return f'${r1(m,d)}$ $[{r1(l,d)}, {r1(h,d)}]$'
N={}
D=[pd.concat(map(pd.read_csv,sorted(glob.glob(p)))) for p in('results_equal_shots/A_*.csv','results_later_checks/equal_shots_draw1_A_*.csv','results_later_checks/equal_shots_draw2_A_*.csv') if len(glob.glob(p))==4];D=[d for d in D if len(d)==4320];N['DRAWS']={1:'one',2:'two',3:'three'}[len(D)]
k=K+['design'];cols=[f'{a}_{S}' for a in('cz','no') for S in(1000,10000,100000)];a=sum(d.set_index(k).sort_index()[cols] for d in D)/len(D);e=D[0].set_index(k).sort_index()
f=lambda x:x.groupby(['dataset','design']).mean().groupby('dataset').mean()
S3=(1000,10000,100000);G=pd.DataFrame({'ex':f(e.exact_cz-e.exact_no)})
for S in S3:G[S]=f(a[f'cz_{S}']-a[f'no_{S}']);G[f'd{S}']=G[S]-G.ex
for i,S in enumerate(S3,1):N[f'G{i}']=tx(G[S]).replace('$ $[',' $ points $[') if i==1 else tx(G[S]);m,l,h=st(-G[f'd{S}']);N[f'D{i}']=f'{m:.1f} $[{l:.1f}, {h:.1f}]$' if S<1e5 else f'{m:.2f} $[{l:.2f}, {h:.2f}]$'
N['L1']=f"{-f(a.cz_1000-e.exact_cz).mean():.1f}";N['L0']=f"{-f(a.no_1000-e.exact_no).mean():.1f}";N['LL1']=f"{-f(a.cz_100000-e.exact_cz).mean():.1f}";N['LL0']=f"{-f(a.no_100000-e.exact_no).mean():.1f}"
N['oz']=[tx(G[c].drop('ozone_8hr')) for c in('ex',*S3)];N['all']=[tx(G[c]) for c in('ex',*S3)]
N['single']={S:[round(float(f(d.set_index(k)[f'cz_{S}']-d.set_index(k)[f'no_{S}']).mean()),2) for d in D] for S in S3}
s=pd.concat([pd.read_csv(F+'results_faircost/'+x,low_memory=False) for x in('selected.csv','selected_new.csv')]);P={r:100*g.set_index(K).sort_index().test_bacc for r,g in s.groupby('rule')}
be=P['cz_q_exact'].groupby(level=0).mean();ceil=set(be.index[be>95]);floor=set(be.index[be<60]);mid=[d for d in be.index if d not in ceil|floor];N['ceil'],N['floor']=sorted(ceil),sorted(floor)
u=lambda v:v.groupby(['digits' if i.startswith('digits') else i for i in v.index]).mean()
b=pd.read_csv(F+'results_beta_tuning/cells.csv');b=b[b['mode']=='exact'].set_index(K);once=100*b[b.arm=='once_0.5'].test
c=pd.concat([pd.read_csv(F+x,low_memory=False) for x in('results_projected/joint_nocz/ps_cells.csv','results_newdata/cells.csv')]);n=b[b.arm=='tune_s'].n
q=c[(c.family=='rbf')&(c.landmarks.astype(str)=='full')&(c.method=='pca')].set_index(K);same=100*q[q.k==2*n.reindex(q.index)].test_bacc;al=100*c[(c.design=='rbf_all')&(c.landmarks.astype(str)=='full')].set_index(K).test_bacc
g=lambda x,y:(x-y).groupby(level=0).mean()
rows=[('CZ chain, exact kernel',G.ex)]+[(f'CZ chain, {t} shots',G[S]) for S,t in zip(S3,('1000','10\\,000','100\\,000'))]+[(f'Change of the gain, {t} shots',G[f'd{S}']) for S,t in zip(S3,('1000','10\\,000','100\\,000'))]
rows2=[('Fixed design minus best entangling design',g(P['fixed'],P['cz_q_exact'])),('Fixed design minus searched RBF',g(P['fixed'],P['rbf_best']))]
L=['\\begin{table}[!htb]','\\caption{Main comparisons on other sets of units, in points of balanced accuracy with 95\\% $t$ intervals over datasets. The third column leaves out nine datasets on which the best entangling design exceeds 95\\% and four on which it stays below 60\\%. The last column counts the three pairs of digits as one dataset. The change of the gain is the gain at finite shots minus the exact gain, paired by dataset.}','\\label{tab:subsets}','\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}','\\begin{tabular}{lccc}','\\toprule','Difference & 26 datasets & 13 mid-range & Digits merged (24) \\\\','\\midrule']
L+=[f'{x} & {tx(v)} & {tx(v[mid])} & {tx(u(v))} \\\\' for x,v in rows]+['\\midrule']+[f'{x} & {tx(v)} & {tx(v[mid])} & {tx(u(v))} \\\\' for x,v in rows2]+['\\bottomrule','\\end{tabular}','\\end{table}']
open(O+'stab_subsets.tex','w').write('\n'.join(L)+'\n')
r=pd.read_csv(F+'results_review/rbf15_cells.csv');W=pd.concat([r[r.arm!='once'],pd.read_csv(F+'results_beta_confirm/cells.csv').query('shots==0')]);W={x:100*y.set_index(K).test for x,y in W.groupby('arm')}
A=dict(fixed=(P['fixed'],W['tune_s']),once=(once,W['once']));C=dict(same=(same,W['rbf_same']),all=(al,W['rbf_all']),best=(P['rbf_best'],None))
new=set(pd.read_csv(F+'results_faircost/selected_new.csv',usecols=['dataset']).dataset)
L=['\\begin{table}[!htb]','\\caption{Projected kernels without CZ gates against RBF kernels, exact kernels, in points of balanced accuracy with 95\\% $t$ intervals over datasets. Same components, RBF kernel on the principal components and scaling of the quantum kernel. The searched RBF kernel was not run on the 15 datasets.}','\\label{tab:rbf}','\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}','\\begin{tabular}{llcccc}','\\toprule','Quantum kernel & RBF kernel & 14, search & 12, new & 26, all & 15, unused \\\\','\\midrule']
for x,nx in(('fixed','Fixed design'),('once','Load-once, $s=0.5$')):
    for y,ny in(('same','same components'),('all','all features'),('best','searched')):
        v=g(A[x][0],C[y][0]);i=np.array([d in new for d in v.index]);z=tx(g(A[x][1],C[y][1])) if C[y][1] is not None else '--';L.append(f'{nx} & {ny} & {tx(v[~i])} & {tx(v[i])} & {tx(v)} & {z} \\\\')
L+=['\\bottomrule','\\end{tabular}','\\end{table}'];open(O+'stab_rbf.tex','w').write('\n'.join(L)+'\n')
N['once-ent']=tx(g(once,P['cz_q_exact']));N['ent-same']=tx(g(P['cz_q_exact'],same));N['15means']={x:round(W[x].groupby(level=0).mean().mean(),1) for x in W}
pp=glob.glob('results_later_checks/per_point_*.csv')
if pp:
    p=pd.concat(map(pd.read_csv,sorted(pp)));N['pp_n']=len(p);N['pp_qubits']=p.n.value_counts().to_dict()
    p=p.set_index(K);dd=lambda m,x,y:g(m[x],m[y]);N['pp']={}
    for lab,m in(('all',p),*[(str(q),p[p.n==q]) for q in(4,8,12)]):
        for S in(1000,10000):
            for M in('pair','rm8','rm32','rm64'):N['pp'][f'{lab}|{S}|{M}']=dict(units=m.index.unique(0).size,splits=len(m),vs_exact=tx(dd(m,f'cz_{M}_{S}','cz_exact')),vs_pair=tx(dd(m,f'cz_{M}_{S}',f'cz_pair_{S}')) if M!='pair' else '',vs_no=tx(dd(m,f'cz_{M}_{S}',f'no_3set_{S}')))
json.dump(N,open(O+'v15_numbers.json','w'),indent=1,default=str);print(json.dumps(N,indent=1,default=str))
if pp and len(p)==520:
    L=['\\begin{table}[!htb]','\\caption{Per-point estimate of the best entangling fidelity kernel from $M$ random local bases: change in balanced accuracy in points against the same kernel estimated with pair circuits at the same shots per circuit. The first row of each block gives the pair circuits against the exact kernel. 95\\% $t$ intervals over the datasets that have at least one split with the given number of qubits; one noise draw. Gates, approximate ratio to the same design without CZ gates at equal shots.}','\\label{tab:perpoint}','\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}','\\begin{tabular}{llcccc}','\\toprule',f" & Gates & All 26 datasets & 4 qubits ({(p.n==4).sum()} splits) & 8 qubits ({(p.n==8).sum()} splits) & 12 qubits ({(p.n==12).sum()} splits) \\\\"]
    for S,t in((1000,'1000'),(10000,'10\\,000')):
        L+=['\\midrule',f'\\multicolumn{{6}}{{l}}{{\\emph{{{t} shots per circuit}}}} \\\\','Pair circuits, minus exact & 279 & '+' & '.join(N['pp'][f'{q}|{S}|pair']['vs_exact'] for q in('all',4,8,12))+' \\\\']
        for M,c_ in(('rm8','7.5'),('rm32',30),('rm64',60)):L.append(f'$M={M[2:]}$, minus pair & {c_} & '+' & '.join(N['pp'][f'{q}|{S}|{M}']['vs_pair'] for q in('all',4,8,12))+' \\\\')
    L+=['\\bottomrule','\\end{tabular}','\\end{table}'];open(O+'stab_perpoint.tex','w').write('\n'.join(L)+'\n')
    for S in(1000,10000):
        for M in('pair','rm8','rm32','rm64'):print(S,M,{q:N['pp'][f'{q}|{S}|{M}']['vs_no'] for q in('all','4','8','12')})
