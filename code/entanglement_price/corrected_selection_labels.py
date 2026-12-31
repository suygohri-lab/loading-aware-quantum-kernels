"""C2 and C3 of PLAN_corrected_selection.md.  Run from the results folder: python ../code/entanglement_price/corrected_selection_labels.py"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import corrected_selection as z
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from qkcommon import fidelity_gram
from datasets_cv import load_full, resamples
c, K, OUT = z.c, z.K, z.OUT


def job(lab, name, ri, X, Zall, y, tr, te, fit):
    import pareto_control as pc
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    Z = z.train_features(X, tr, lab)
    if fit == "signs":
        s = np.sign([np.corrcoef(Z[tr, j], Zall[tr, j])[0, 1] for j in range(Z.shape[1])])
        kind, n, B = pc.LABELS[lab]
        sc = StandardScaler().fit(X[tr]); keep = X[tr].std(0) > 1e-12
        V = sc.transform(X)[:, keep]
        P = PCA(n_components=Z.shape[1], random_state=z.BASE_SEED).fit(V[tr]).transform(V) * s
        if kind == "reupload":
            lo, hi = P[tr].min(), P[tr].max()
        else:
            lo, hi = P[tr].min(0), P[tr].max(0)
        Z = (P - lo) * (np.pi / (hi - lo))
        flipped = float((s < 0).mean())
    else:
        P = pc.label_states(Z, lab, pc.S_LABEL[lab])
        f = fidelity_gram(P, P) @ np.random.default_rng(pc.TEACHER_SEED[lab]).standard_normal(len(Z))
        y = (f > np.median(f[tr])).astype(int)
        flipped = np.nan
    saved = z.train_features
    z.train_features = lambda *a: Z
    try:
        rows = z.one(lab, name, ri, X, Z, y, tr, te, fit)
    finally:
        z.train_features = saved
    cc = float(np.mean([abs(np.corrcoef(Z[tr, j], Zall[tr, j])[0, 1]) for j in range(Z.shape[1])]))
    for r in rows:
        r.update(flipped=flipped, match=cc)
    return rows


if __name__ == "__main__":
    import pareto_control as pc
    jobs = []
    for name in pc.DATASETS:
        X, _, _ = load_full(name)
        for lab in ("G41", "G81", "IQP4"):
            Z = pc.global_features(X, lab)
            y, _ = pc.engineered_labels(Z, lab)
            jobs += [(lab, name, ri, X, Z, y, tr, te, fit) for fit in ("signs", "relabel") for ri, (tr, te) in enumerate(resamples(y))]
    df = pd.DataFrame(sum(Parallel(-1)(delayed(job)(*j) for j in jobs), []))
    df.to_csv(OUT / "features_cells_labels.csv", index=False)
    L = []
    for (lab, fit), d in df.groupby(["label", "fit"]):
        u = d[d.model.isin(["full", "50", "100", "200", "proj"])]
        S = {"oracle": d[d.model == "oracle"], "rbf_same": d[d.model == "rbf"]}
        if len(u):
            S.update(q_best=pd.DataFrame([c.best(g) for _, g in u.groupby(K)]), q_knee=pd.DataFrame([c.knee(g) for _, g in u.groupby(K)]),
                     proj=pd.DataFrame([c.best(g) for _, g in u[u.model == "proj"].groupby(K)]), cz=u[(u.model == "full") & ~u.nocz], nocz=u[(u.model == "full") & u.nocz])
        b = {k: v.set_index(K).test_bacc.sort_index() for k, v in S.items()}
        L += ["", f"{lab} {fit}: components with flipped sign {d.flipped.mean():.1%}, mean |correlation| with the labelling components {d.match.mean():.3f}; accuracy " + ", ".join(f"{k} {100 * v.mean():.1f}" for k, v in b.items())]
        L += [f"  {k:8s} - rbf_same {c.pts(b[k] - b['rbf_same'])}" for k in b if k != "rbf_same"]
        if "cz" in b:
            L += [f"  {k:8s} - oracle {c.pts(b[k] - b['oracle'])}" for k in ("q_best", "q_knee", "proj")]
            L.append(f"  exact fidelity kernel, CZ minus no CZ {c.pts(b['cz'] - b['nocz'])}; without CZ gates: q_best {S['q_best'].nocz.mean():.0%}, q_knee {S['q_knee'].nocz.mean():.0%}")
    (OUT / "features_report_labels.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
