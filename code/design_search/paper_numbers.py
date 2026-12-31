"""Every number of the new text and tables, from results_projected and results_leakfix/lfo_refit.  python design_search/paper_numbers.py [root]
Reads the folders results_projected and results_leakfix below the current folder; see README.md, version 2.3.0."""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
from pathlib import Path
import numpy as np, pandas as pd
import projected_search as m
from extended_study import corrected
RP = Path(sys.argv[1] if len(sys.argv) > 1 else "results_projected"); PUB = Path("results_leakfix/lfo_refit")
K = ["dataset", "resample"]
def ci(d, r=1/9):
    c = corrected(np.asarray(d, float), 1.0, r); return tuple(100*c[k] for k in ("mean", "lo", "hi"))
def f(t): return "%.1f [%.1f, %.1f]" % t
def pc(p, a, b, r=1/9): return f(ci((p[a]-p[b]).dropna().groupby(level="resample").mean().values, r))
def halving(cells):
    """structure = reduction x circuit x kernel construction; rung 0 on 150 points; the better half goes on."""
    out = []
    q = cells[cells.family == "q"].copy(); q["pj"] = q.landmarks.astype(str) == "proj"; q["st"] = q.design + q.pj.map({True: "|P", False: "|F"})
    N0 = 150; g = 12
    from pareto_search import n_circuits_refit
    for kk, t in q.groupby(K):
        s = t.drop_duplicates("st").sort_values("cv0", ascending=False, kind="stable")
        keep = s.st.iloc[:int(np.ceil(len(s)/2))]
        r0 = 0; r0_2q = 0
        for r in s.itertuples():
            pls = r.method == "pls"
            c = (3*g*N0*(3 if pls else 1)) if r.pj else ((n_circuits_refit(N0, 0, "full") - N0*(N0-1)//2) if pls else g*N0*(N0-1)//2)
            r0 += c; r0_2q += c*(r.cost_2q/r.circuits)
        u = t[t.st.isin(keep)]
        b = u.sort_values(["cv_bacc", "cost"], ascending=[False, True]).iloc[0]
        full = t.sort_values(["cv_bacc", "cost"], ascending=[False, True]).iloc[0]
        out.append(dict(dataset=kk[0], resample=kk[1], test_bacc=b.test_bacc, same=(b.st == full.st) and str(b.landmarks) == str(full.landmarks), same_circuit=b.design == full.design,
                        saved=1-(r0+u.circuits.sum())/t.circuits.sum(), saved_2q=1-(r0_2q+u.cost_2q.sum())/t.cost_2q.sum()))
    return pd.DataFrame(out)
if __name__ == "__main__":
    c = pd.read_csv(RP/"joint/ps_cells.csv", low_memory=False); s = pd.read_csv(RP/"joint/ps_selected.csv")
    h = halving(c); hp = halving(c[c.landmarks.astype(str) != "proj"])
    p = s.pivot_table(index=["resample", "dataset"], columns="rule", values="test_bacc")
    p["q_sh"] = h.set_index(["resample", "dataset"]).test_bacc; p["f_sh"] = hp.set_index(["resample", "dataset"]).test_bacc
    print("HALVING joint: same design %.0f%%, circuits saved %.0f%%, 2q saved %.0f%%; - best %s; - rbf %s" % (100*h.same.mean(), 100*h.saved.median(), 100*h.saved_2q.median(), pc(p, "q_sh", "q_best"), pc(p, "q_sh", "rbf_best")))
    print("HALVING fidelity only (v2.2.0 reported 69%%, 52%%): same circuit %.0f%%, saved %.0f%%" % (100*hp.same_circuit.mean(), 100*hp.saved.median()))
    for a, b in (("q_best","q_default"),("q_knee","q_default"),("q_knee","q_best"),("q_knee","q_exact"),("q_best","rbf_best"),("q_knee","rbf_best"),("q_best","rbf_all"),("q_knee","rbf_all"),("f_best","rbf_best")): print(a, "-", b, pc(p, a, b))
    J = s[s.rule == "q_knee"].set_index(K); B = s[s.rule == "q_best"].set_index(K)
    print("same design best/knee %.0f%%" % (100*((J.design+J.landmarks.astype(str)) == (B.design+B.landmarks.astype(str)).reindex(J.index)).mean()))
    print("knee: 4 qubits %.0f%%, 8 %.0f%%, 12 %.0f%%; PCA %.0f%%; projected %.0f%%; 50 landmarks %.0f%%; one block %.0f%%" % tuple(100*x for x in ((J.design.str.contains("_n4_")).mean(), J.design.str.contains("_n8_").mean(), J.design.str.contains("_n12_").mean(), J.design.str.startswith("pca").mean(), (J.landmarks.astype(str)=="proj").mean(), (J.landmarks.astype(str)=="50").mean(), J.design.str.contains("_B1").mean())))
    Jp = J[J.landmarks.astype(str)=="proj"]; print("projected with one block %.0f%%" % (100*Jp.design.str.contains("_B1").mean()))
    dd = c[c.family == "q_default"].set_index(K).cost
    print("median cost vs default (all gates): best %.2f knee %.3f; gm best %.2f knee %.3f" % ((B.cost/dd).median(), (J.cost/dd).median(), np.exp(np.log(B.cost/dd).mean()), np.exp(np.log(J.cost/dd).mean())))
    q = c[c.family == "q"]; pj = q.landmarks.astype(str) == "proj"
    tot, tp = q.groupby(K).cost_2q.sum(), q[pj].groupby(K).cost_2q.sum(); E = s[s.rule == "q_exact"].set_index(K)
    print("search / knee median %.0f; search / exact design %.1f; projected-only search / exact design %.2f; break-even %.0f" % ((tot/J.cost_2q).median(), (tot/E.cost_2q).median(), (tp/E.cost_2q).median(), (tot/(E.cost_2q-J.cost_2q)).median()))
    # same design by either cost
    k2 = []
    for kk, g in q.groupby(K):
        g = g[g.cv_bacc >= g.cv_bacc.max()-.01-1e-12]
        a = g.sort_values(["cost","cv_bacc"], ascending=[True,False]).iloc[0]; b = g.sort_values(["cost_2q","cost","cv_bacc"], ascending=[True,True,False]).iloc[0]
        k2.append(a.name == b.name)
    print("same knee by either unit %.0f%%" % (100*np.mean(k2)))
    r2 = {}
    for kk, g in q.groupby(K):
        g = g[g.cv_bacc >= g.cv_bacc.max()-.01-1e-12]; r2[kk] = g.sort_values(["cost_2q","cost","cv_bacc"], ascending=[True,True,False]).iloc[0].cost_2q
    lr = np.log(E.cost_2q/pd.Series(r2).rename_axis(K).reindex(E.index)).groupby(level="resample").mean()
    print("saving when designs are ranked by two-qubit gates %.0f [%.0f, %.0f]" % tuple(np.exp(v/100) for v in ci(lr.values)))
    print("\nEPS (two-qubit gates)")
    for e in (0, .005, .01, .02, .03):
        x = m.select_all(c, e); r = m.cost_ratio(x, "q_exact", "q_knee", "cost_2q"); r2 = m.cost_ratio(x, "q_exact", "q_knee", "cost"); print(e, "2q %.0f [%.0f, %.0f]  all %.0f" % (r["gm"], r["lo"], r["hi"], r2["gm"]), m.pts(m.diff(x, "q_knee", "rbf_best")))
    print("\nMETRICS")
    for met in ("test_acc","test_prec","test_f1","test_auc"):
        pm = s.pivot_table(index=["resample","dataset"], columns="rule", values=met); print(met, *[f"{a}-{b} {pc(pm,a,b)}" for a,b in (("q_best","q_default"),("q_knee","rbf_best"),("q_best","rbf_best"))])
    print("\nTABLE B3")
    for d in ["pima","ilpd","wine","breast_cancer","ionosphere","sonar","spambase","digits17","digits38","digits49","pneumonia","breast_us","ecg200","forda"]:
        x = p.xs(d, level="dataset"); print(f"{d:14s}", f(ci((x.q_best-x.rbf_best).values)), "|", f(ci((x.q_knee-x.rbf_best).values)))
    z = p.groupby(level="dataset").mean(); 
    from scipy.stats import t as T
    for a in ("q_best","q_knee"):
        v = 100*(z[a]-z.rbf_best); w = T.ppf(.975, 13)*v.std(ddof=1)/14**.5; print("dataset as unit", a, "%.1f [%.1f, %.1f]" % (v.mean(), v.mean()-w, v.mean()+w))
    n17 = p.drop("digits17", level="dataset"); print("without digits17", pc(n17,"q_best","rbf_best"), pc(n17,"q_knee","rbf_best"), " fidelity:", pc(n17,"f_best","rbf_best"))
    # no CZ
    sn = pd.read_csv(RP/"joint_nocz/ps_selected.csv"); pn = sn.pivot_table(index=["resample","dataset"], columns="rule", values="test_bacc"); jn = sn[sn.rule=="q_knee"]
    print("\nNOCZ gain", pc(pn,"q_best","q_default"), "knee", pc(pn,"q_knee","q_default"), "knee zero 2q %.0f%%" % (100*(jn.cost_2q==0).mean()), "knee-rbf", pc(pn,"q_knee","rbf_best"), "best-rbf", pc(pn,"q_best","rbf_best"))
    pn["cz_knee"] = p.q_knee; print("NOCZ knee - knee of the main search", pc(pn,"q_knee","cz_knee"))
    # device
    print("\nTABLES 7 AND B4 (raw)")
    D = pd.read_csv(RP/"device/device_cells.csv"); O = pd.read_csv(PUB/"device/pd_cells.csv")
    fk = s[s.rule=="f_knee"].set_index(K); jk = J
    rows = {}
    for bk in ("FakeFez","FakeSherbrooke","FakeCusco"):
        o = O[(O.backend==bk)&(O.variant=="raw")]
        a = D[(D.backend==bk)&(D.rule=="q_knee")]
        miss = D[(D.rule=="q_knee")&D.backend.str.contains("fidelity")]
        comp = []; un = 0
        for r in miss.itertuples():
            same = jk.loc[(r.dataset,r.resample),["design","landmarks"]].astype(str).tolist()==fk.loc[(r.dataset,r.resample),["design","landmarks"]].astype(str).tolist()
            x = o[(o.dataset==r.dataset)&(o["resample"]==r.resample)&(o.rule=="knee_nys")]
            if same and len(x) and str(jk.loc[(r.dataset,r.resample),"landmarks"])!="full": comp.append(x)
            else: un += 1
        full = pd.concat([a]+comp)
        sets = {"joint": full, "p_knee": D[(D.backend==bk)&(D.rule=="p_knee")], **{r: o[o.rule==r] for r in ("knee_nys","knee_exact","best_exact","angle_pca4")}}
        for n, t in sets.items():
            ch = lambda col: f(ci((t[col]-t.bacc_ideal).groupby(t["resample"]).mean().values, .5))
            print(bk, f"{n:11s} n={len(t)} ideal {100*t.bacc_ideal.mean():.1f} dev {100*t.bacc_device.mean():.1f} change {ch('bacc_device')} shots {ch('bacc_shotonly')} gates {t.twoq_per_circuit.median() if 'twoq_per_circuit' in t else ''}")
        print("   joint: fidelity cells not matched", un, "matched", len(comp))
        P = pd.concat([t.assign(rule=n) for n,t in sets.items()]).pivot_table(index=["resample","dataset"], columns="rule", values="bacc_device")
        P["rbf"] = D[D.rule=="rbf_best"].set_index(["resample","dataset"]).bacc_device
        print("   rbf mean %.1f" % (100*P.rbf.mean()), *[f"{a}-{b} {pc(P,a,b,.5)};" for a,b in (("joint","rbf"),("joint","knee_nys"),("joint","angle_pca4"),("p_knee","knee_nys"),("p_knee","rbf"),("p_knee","angle_pca4"),("angle_pca4","rbf"))])
    # controls
    for kind in ("teacher","huang"):
        print("\nCONTROL", kind); S = pd.read_csv(RP/f"control_{kind}_joint/pc_selected.csv")
        base = pd.read_csv(PUB/f"control_{kind}/pc_cells.csv", low_memory=False); new = pd.read_csv(RP/f"control_{kind}/cells.csv", low_memory=False); new = new[~new.design.str.endswith("_nocz")]
        C = pd.concat([base,new])
        for lab in ("G41","G81","IQP4"):
            P = S[S.label==lab].pivot_table(index=["resample","dataset"], columns="rule", values="test_bacc")
            P["q_sh"] = halving(C[C.label==lab]).set_index(["resample","dataset"]).test_bacc
            g = (P.oracle-P.rbf_best).mean()
            print(lab, *[f"{r}: {pc(P,r,'rbf_best')} ({100*(P[r]-P.rbf_best).mean()/g:.0f}%)" for r in ("oracle","q_best","q_knee","q_sh")], "| ext", pc(P,"rbf_ext","rbf_best"), "| oracle-rbf_teacher", pc(P,"oracle","rbf_teacher"))
            if lab == "G41": print("   per dataset", {d: round(100*(x.q_best-x.rbf_best).mean(),1) for d,x in P.groupby(level="dataset")})
        N = pd.read_csv(RP/f"noisy_{kind}/device_cells.csv"); OC = pd.read_csv(PUB/f"noisy_{kind}/nc_cells.csv"); S1 = S[S.label=="G41"]
        a1, a2 = (S1[S1.rule==r].set_index(K) for r in ("q_knee","f_knee"))
        for bk in ("FakeFez","FakeSherbrooke"):
            o = OC[OC.backend==bk]; a = N[(N.backend==bk)&(N.rule=="q_knee")]; comp=[]; un=0
            for r in N[(N.rule=="q_knee")&N.backend.str.contains("fidelity")].itertuples():
                k=(r.dataset,r.resample); x=o[(o.dataset==k[0])&(o["resample"]==k[1])&(o.model==("knee_exact" if str(a1.loc[k,"landmarks"])=="full" else "knee_nys"))]
                if a1.loc[k,"design"]==a2.loc[k,"design"] and len(x): comp.append(x)
                else: un+=1
            t = pd.concat([a]+comp).set_index(["resample","dataset"]); rb = OC[OC.model=="rbf_best"].set_index(["resample","dataset"]).bacc_device
            print(bk, "joint n",len(t),"unmatched",un, *[f"{col} {f(ci((t[col]-rb).dropna().groupby(level='resample').mean().values,.5))}" for col in ("bacc_ideal","bacc_shotonly","bacc_device")])
