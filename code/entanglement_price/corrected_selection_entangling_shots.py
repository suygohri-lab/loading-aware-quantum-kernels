import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import corrected_selection as z,pandas as pd
from joblib import Parallel,delayed
WHICH=[("cz_q_exact",6,1)]
c,m,K=z.c,z.m,z.K
sel=pd.read_csv("results_faircost/selected.csv",low_memory=False);sel["k"]=sel.k.astype(float);sel=sel[sel.rule=="cz_q_exact"]
row={(r["dataset"],r["resample"]):r for _,r in sel.iterrows()}
if __name__=="__main__":
    df=pd.DataFrame(sum(Parallel(-1)(delayed(z.shots_split)(*j,{"cz_q_exact":row[j[0],j[1]]},WHICH) for j in c.splits(m.D14)),[]))
    df.to_csv(z.OUT/"shots_cells_entangling.csv",index=False)
    t=df.pivot_table(index=K,columns="shots",values="test_bacc")
    with open(z.OUT/"shots_report_entangling.txt","w") as f:
        for s in m.SHOTS_P:
            l=f"cz_q_exact {s:6d}: {c.pts(t[s]-t[0])}";print(l);f.write(l+"\n")
