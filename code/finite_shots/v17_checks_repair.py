"""Addition to PLAN_v17_checks.md (D, E). Run from the results folder: python ../code/finite_shots/v17_checks_repair.py shots|structure"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
OUT = Path("results_v17_checks")
REP = ("clip", "none", "clip_both")


def variants(K, Ke):
    e, V = np.linalg.eigh((K + K.T) / 2)
    P, U = (V * e.clip(0)) @ V.T, V[:, e > 0]
    return dict(clip=(P, lambda x: x), none=(K, lambda x: x), clip_both=(P, lambda x: x @ U @ U.T))


def shots_split(name, ri, Xtr, Xte, ytr, yte, row):
    import corrected_selection as z, pareto_shots as psh
    from sklearn.svm import SVC
    from sklearn.metrics import balanced_accuracy_score as BA
    m, ntr, out, seed = z.m, len(ytr), [], z.BASE_SEED + ri
    keep = psh.clip_psd
    psh.clip_psd = lambda K: K                                        # raw sampled matrix; the repairs follow below
    for rule, i_r in (("q_exact", 5), ("cz_q_exact", 6)):
        r = row[rule]
        n, B, cz, s = int(r.n), int(r.B), not z.ps.is_nocz(r.design), float(r.s_star)
        X = np.vstack(z.reduce(r.method, Xtr, Xte, ytr, int(r.k), seed))
        if cz:
            S0 = z.reupload_states(X, s, n, B, cz=True); G0 = z.fidelity_gram(S0, S0)
        else:
            Q = m.coords(X, s, n, B, False); G0 = z.product_gram(Q, n)
        for S in [0] + m.SHOTS_P:
            rng = np.random.default_rng([z.BASE_SEED, 71, ri, i_r, S])
            G = G0 if S == 0 else psh.noisy_gram(G0, ntr, None, S, rng, "plain") if cz else z.product_gram(m.sample_coords(Q, S, rng), n)
            K = (G[:ntr, :ntr] + G[:ntr, :ntr].T) / 2
            if S: np.fill_diagonal(K, 1)
            for rep, (P, f) in ({k: (K, lambda x: x) for k in REP} if S == 0 else variants(K, None)).items():
                pred = SVC(kernel="precomputed", C=float(r.C_star), max_iter=2000000).fit(P, ytr).predict(f(G[ntr:, :ntr]))
                out.append(dict(dataset=name, resample=ri, rule=rule, repair=rep, shots=S, test_bacc=float(BA(yte, pred))))
    psh.clip_psd = keep
    return out


def shots():
    import corrected_selection as z
    sel = pd.read_csv("results_faircost/selected.csv", low_memory=False); sel["k"] = sel.k.astype(float)
    row = {(r["rule"], r["dataset"], r["resample"]): r for _, r in sel.iterrows()}
    R = ("q_exact", "cz_q_exact")
    d = pd.DataFrame(sum(Parallel(4)(delayed(shots_split)(*j, {r: row[r, j[0], j[1]] for r in R}) for j in z.c.splits(z.m.D14)), []))
    d.to_csv(OUT / "shots_repair_cells.csv", index=False)
    L = []
    for r in R:
        for rep in REP:
            t = d[(d.rule == r) & (d.repair == rep)].pivot_table(index=z.K, columns="shots", values="test_bacc")
            ok = {s: z.c.pooled(t[s] - t[0])[1] > -100 * z.m.MARGIN for s in z.m.SHOTS_P}
            L += [f"{r:11s}{rep:10s}{s:7d}: {z.c.pts(t[s] - t[0])}" for s in z.m.SHOTS_P]
            L.append(f"   {r} {rep}: within the margin from {next((s for s in ok if all(ok[u] for u in ok if u >= s)), None)} shots")
    (OUT / "shots_repair_report.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))


def structure_job(name, ri, c, names):
    import noise_structure as ns
    m, D = ns.m, ns.D
    f = OUT / "parts_structure" / f"{name}_{ri}.csv"
    if f.exists(): return
    z = np.load(OUT / "data" / f"{name}.npz"); X, y = z["X"], z["y"]
    tr, te = D.resamples(y)[ri]; yt, ye = y[tr], y[te]
    g = c.set_index("design"); order = sorted(g.index)
    folds = list(m.StratifiedKFold(3, shuffle=True, random_state=D.BASE_SEED + ri).split(yt, yt)); rows = []
    for des in [d for d in order if d.endswith("_nocz")]:
        p = g.loc[des]; n, B = int(p.n), int(p.B)
        A, E = m.reduce(p.method, X[tr], X[te], yt, int(p.k), D.BASE_SEED + ri)
        ba, be = m.bloch(A, p.s_star, n, B), m.bloch(E, p.s_star, n, B)
        K, Kt = m.pk(ba, ba), m.pk(be, ba)
        row = dict(dataset=name, resample=ri, design=des, exact=m.score(K, yt, Kt, ye, p.C_star))
        rng = np.random.default_rng([41, names.index(name), ri, order.index(des)])
        for S in ns.SHOTS:                                            # same stream and steps as noise_structure.job, draw 0
            sd, sde = np.sqrt(ns.point_var(ba, ba, S)), np.sqrt(ns.point_var(be, ba, S))
            qa, qe, qa2 = ns.measure(ba, S, rng), ns.measure(be, S, rng), ns.measure(ba, S, rng)
            T, Te = m.unit(m.pk(qa, qa)), m.pk(qe, qa)
            u = np.triu(sd * rng.standard_normal(K.shape), 1); I, Ie = u + u.T, sde * rng.standard_normal(Kt.shape)
            f1 = ns.norm(m.centre(T - K)) / ns.norm(m.centre(I))
            f2 = ns.norm(ns.centred_rows(Te - Kt, T - K)) / ns.norm(ns.centred_rows(Ie, f1 * I))
            R, Re = m.sample_pairs(K, Kt, S, rng)
            Sm = max(10, int(round(S * (ns.norm(m.centre(T - K)) / ns.norm(m.centre(R - K))) ** 2)))
            pa, pe = ns.measure(ba, Sm, rng), ns.measure(be, Sm, rng)
            if S not in (1000, 10000): continue
            arms = dict(point=(T, None, Te), fresh=(T, m.pk(qa, qa2), m.pk(qe, qa2)), scaled=(m.unit(K + f1 * I), None, Kt + f2 * Ie),
                        pair=(R, None, Re), sized=(m.unit(m.pk(pa, pa)), None, m.pk(pe, pa)))
            for arm, (M, Kv, Ke) in arms.items():
                for rep, (P, h) in variants(M, Ke).items():
                    row[f"{rep}_{arm}_{S}"] = ns.tuned(P, P if Kv is None else h(Kv), yt, h(Ke), ye, folds)[0]
        rows.append(row)
    pd.DataFrame(rows).to_csv(f, index=False)


def structure():
    import cz_mechanism as Z
    (OUT / "parts_structure").mkdir(exist_ok=True)
    c = Z.saved_designs("results_projected/joint_nocz/ps_cells.csv", "results_newdata/cells.csv"); names = sorted(c.dataset.unique())
    Parallel(4)(delayed(structure_job)(n, r, c[(c.dataset == n) & (c["resample"] == r)], names) for r in range(int(os.environ.get("SPLITS", 20))) for n in names)
    d = pd.concat([pd.read_csv(f) for f in sorted((OUT / "parts_structure").glob("*.csv"))]); d.to_csv(OUT / "structure_repair_cells.csv", index=False)
    w = d.groupby(["dataset", "design"]).mean(numeric_only=True).groupby("dataset").mean(); L = [f"{len(d)} rows, {len(w)} datasets"]
    for S in (1000, 10000):
        for rep in REP:
            for a, b, t in (("scaled", "point", "consistency, point-sized"), ("pair", "sized", "consistency, pair-sized"), ("fresh", "point", "training points measured again"), ("pair", "point", "as measured")):
                x = w[f"{rep}_{b}_{S}"] - w[f"{rep}_{a}_{S}"]; q = Z.ci(x)
                L.append(f"{S:6d} {rep:10s}{a + ' - ' + b:16s}{t:32s}{q[0]:6.2f} [{q[1]:5.2f},{q[2]:5.2f}] >0 on {(x > 0).sum()}")
    (OUT / "structure_repair_report.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    dict(shots=shots, structure=structure)[sys.argv[1]]()
