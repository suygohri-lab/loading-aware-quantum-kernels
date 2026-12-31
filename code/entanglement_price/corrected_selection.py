"""Selections with the corrected costs in the later experiments, and teacher features fitted on the training part only.
Plan: PLAN_corrected_selection.md.  Run from the results folder: python ../code/entanglement_price/corrected_selection.py shots | control | features | device"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import os, sys
os.environ.setdefault("QK_LABELS", "teacher")
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
import cost_first_search as c, fair_costs as F, pareto_search as ps, projected_search as m
from datasets_cv import BASE_SEED, load_full, resamples
from extended_study import S_WIDE, corrected
from pls_reupload_study import reduce
from qkcommon import fidelity_gram
from reupload_scaling_study import reupload_states
OUT, K = Path("results_corrected_selection"), c.K
OUT.mkdir(exist_ok=True)


def product_gram(R, n):
    """Fidelity kernel of product states from their Bloch vectors; R: (points, 3 n), any order of the 3 n values per qubit as in m.coords"""
    R = R.reshape(len(R), n, 3)
    G = np.ones((len(R), len(R)))
    for q in range(n):
        G *= (1 + R[:, q] @ R[:, q].T) / 2
    return G


def finish(G, ntr):
    G = G.copy()
    A = (G[:ntr, :ntr] + G[:ntr, :ntr].T) / 2
    np.fill_diagonal(A, 1)
    w, V = np.linalg.eigh(A)
    G[:ntr, :ntr] = (V * w.clip(0)) @ V.T
    return G


# ---------------------------------------------------------------------------------------------- A
RULES = [("fixed", 0, 1), ("q_knee", 1, 1), ("q_best", 2, 1), ("fixed_cz", 3, 1), ("f_knee", 4, 1), ("q_exact", 5, 1), ("q_exact_pairs", 5, 0)]


def shots_split(name, ri, Xtr, Xte, ytr, yte, row, which=RULES):
    import pareto_shots as psh
    seed, ntr, out = BASE_SEED + ri, len(ytr), []
    rl = np.random.default_rng(seed)
    land = {k: np.sort(rl.choice(ntr, k, replace=False)) for k in ps.LANDMARKS if k < ntr}
    for rule, i_r, point in which:
        r = row[rule.replace("_pairs", "")]
        n, B, cz, s = int(r.n), int(r.B), not ps.is_nocz(r.design), float(r.s_star)
        X = np.vstack(reduce(r.method, Xtr, Xte, ytr, int(r.k), seed))
        proj, lm = str(r.landmarks) == "proj", str(r.landmarks)
        point_ = proj or (point and not cz)
        if point_:
            Q = m.coords(X, s, n, B, cz)
            gam = m.projected_gamma(Q[:ntr])
        else:
            P = reupload_states(X, s, n, B, cz=cz)
            G0 = fidelity_gram(P, P)
        L = None if lm in ("full", "proj") else land[int(lm)]
        for S in [0] + m.SHOTS_P:
            rng = np.random.default_rng([BASE_SEED, 71, ri, i_r, S])
            if point_:
                q = Q if S == 0 else m.sample_coords(Q, S, rng)
                if proj:
                    G = m._gauss(q, gam)
                else:
                    G = psh.exact_gram(product_gram(q, n), L)
                    G = finish(G, ntr) if S and L is None else G
            else:
                G = psh.exact_gram(G0, L) if S == 0 else psh.noisy_gram(G0, ntr, L, S, rng, "plain")
            pred = SVC(kernel="precomputed", C=float(r.C_star)).fit(G[:ntr, :ntr], ytr).predict(G[ntr:, :ntr])
            out.append(dict(dataset=name, resample=ri, rule=rule, design=r.design, landmarks=lm, shots=S, stored_bacc=r.test_bacc,
                            test_bacc=float(BA(yte, pred)), circuits=r.circuits, cost_2q=r.cost_2q, cost=r.cost))
    return out


def do_shots():
    sel = pd.read_csv("results_faircost/selected.csv", low_memory=False)
    sel["k"] = sel.k.astype(float)
    row = {(r["rule"], r["dataset"], r["resample"]): r for _, r in sel.iterrows()}
    names = [x[0].replace("_pairs", "") for x in RULES]
    df = pd.DataFrame(sum(Parallel(-1)(delayed(shots_split)(*j, {r: row[r, j[0], j[1]] for r in names}) for j in c.splits(m.D14)), []))
    df.to_csv(OUT / "shots_cells.csv", index=False)
    ex = df[df.shots == 0]
    old = pd.read_csv("results_costfirst/shots_cells.csv")
    J = df.assign(landmarks=df.landmarks.astype(str)).merge(old.assign(landmarks=old.landmarks.astype(str)), on=K + ["rule", "design", "landmarks", "shots"], suffixes=("", "_old"))
    pt = ~J.design.str.endswith("_nocz") | (J.landmarks == "proj")
    L = [f"exact cells that differ from the search: {(abs(ex.test_bacc - ex.stored_bacc) > 1e-9).mean():.2%}",
         f"unchanged design and estimator: {pt.sum()} cells, largest difference to the earlier run {(J.test_bacc - J.test_bacc_old)[pt].abs().max():.1e}"]
    for r, *_ in RULES:
        t = df[df.rule == r].pivot_table(index=K, columns="shots", values="test_bacc")
        ok = {}
        for s in m.SHOTS_P:
            v = c.pooled(t[s] - t[0])
            ok[s] = v[1] > -100 * m.MARGIN
            L.append(f"  {r:14s} {s:6d}: {c.pts(t[s] - t[0])} | accuracy {100 * t[s].groupby(level='dataset').mean().mean():.2f}")
        need = next((s for s in m.SHOTS_P if all(ok[u] for u in m.SHOTS_P if u >= s)), None)
        L.append(f"  {r}: loss within the margin from {need} shots")
    (OUT / "shots_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------- B
def do_control():
    L, kept = ["POSITIVE CONTROL, rules with the corrected costs (points)"], []
    old = pd.read_csv("results_costfirst/control_selected.csv", low_memory=False)
    for kind in ("teacher", "huang"):
        fid = pd.read_csv(f"results_leakfix/control_{kind}/pc_cells.csv", low_memory=False)
        cells = pd.concat([fid, pd.read_csv(f"results_projected/control_{kind}/cells.csv", low_memory=False)], ignore_index=True)
        ref = pd.read_csv(f"results_projected/control_{kind}_joint/pc_selected.csv")
        ref = ref[ref.rule.isin(["rbf_best", "oracle"])]
        for lab, x in cells.groupby("label"):
            sizes = F.sizes_of(x)
            q = x[(x.family == "q")].reset_index(drop=True)
            a = q.landmarks.astype(str) == "proj"
            q = pd.concat([ps.refit_cost(q[~a]), q[a]]).sort_index()
            q = c.quantum(F.recost(q, sizes))
            R = c.rules(q)
            S = {k: R[k] for k in ("q_best", "q_knee", "cz_q_exact")}
            S["fixed"] = c.fixed_rules(q)["pca", 12, False]
            S.update({r_: ref[(ref.label == lab) & (ref.rule == r_)] for r_ in ("rbf_best", "oracle")})
            b = {k: v.set_index(K).test_bacc.sort_index() for k, v in S.items()}
            L += ["", f"{kind} {lab}: no CZ gates {S['q_knee'].nocz.mean():.0%} (q_knee), {S['q_best'].nocz.mean():.0%} (q_best); projected {(S['q_knee'].landmarks == 'proj').mean():.0%}"]
            for r in ("q_best", "q_knee"):
                o = old[(old.kind == kind) & (old.label == lab) & (old.rule == r)].set_index(K).sort_index()
                n = S[r].set_index(K).sort_index()
                L.append(f"  {r}: same circuit as before {(o.design == n.design).mean():.0%}, also same construction {((o.design == n.design) & (o.landmarks.astype(str) == n.landmarks.astype(str))).mean():.0%}; new minus old {c.pts(n.test_bacc - o.test_bacc)}")
            L += [f"  {x_:8s} - {y:8s} {c.pts(b[x_] - b[y])}" for x_, y in (("oracle", "rbf_best"), ("q_best", "rbf_best"), ("q_knee", "rbf_best"), ("fixed", "rbf_best"))]
            kept += [v.assign(rule=k, kind=kind, label=lab) for k, v in S.items()]
    pd.concat(kept).to_csv(OUT / "control_selected.csv", index=False)
    (OUT / "control_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------- C
def train_features(X, tr, label):
    """pareto_control.global_features with every step fitted on the training part"""
    import pareto_control as pc
    kind, n, B = pc.LABELS[label]
    k = 2 * n * B if kind == "reupload" else n
    sc = StandardScaler().fit(X[tr])
    keep = X[tr].std(0) > 1e-12
    Z, p = sc.transform(X)[:, keep], None
    p = PCA(n_components=k, random_state=BASE_SEED).fit(Z[tr])
    Z = p.transform(Z)
    if kind == "reupload":
        lo, hi = Z[tr].min(), Z[tr].max()
        return (Z - lo) * (np.pi / (hi - lo))
    return MinMaxScaler(feature_range=(0.0, np.pi)).fit(Z[tr]).transform(Z)


def rbf_row(lab, name, ri, Z, y, tr, te):
    X = np.vstack([Z[tr], Z[te]])
    D = ((X[:, None] - X[None]) ** 2).sum(-1)
    G, N = {s: np.exp(-s * s * D) for s in S_WIDE}, len(tr)
    cv, s, C = ps.tune(G, y[tr], N, BASE_SEED + ri)
    pred = SVC(kernel="precomputed", C=C).fit(G[s][:N, :N], y[tr]).predict(G[s][N:, :N])
    return dict(label=lab, dataset=name, resample=ri, model="rbf", nocz=True, cv_bacc=cv, s_star=s, C_star=C, test_bacc=float(BA(y[te], pred)), cost=0.0, cost_2q=0.0)


def one(lab, name, ri, X, Zall, y, tr, te, fit):
    import pareto_control as pc
    Z = Zall if fit == "all" else train_features(X, tr, lab)
    if lab != "IQP4":
        rows = c.features_split(lab, name, ri, Z, y, tr, te)
    else:
        P = pc.label_states(np.vstack([Z[tr], Z[te]]), lab, pc.S_LABEL[lab])
        G, N = {pc.S_LABEL[lab]: fidelity_gram(P, P)}, len(tr)
        cv, s, C = ps.tune(G, y[tr], N, BASE_SEED + ri)
        pred = SVC(kernel="precomputed", C=C).fit(G[s][:N, :N], y[tr]).predict(G[s][N:, :N])
        rows = [dict(label=lab, dataset=name, resample=ri, model="oracle", nocz=False, cv_bacc=cv, s_star=s, C_star=C, test_bacc=float(BA(y[te], pred)))]
    rows.append(rbf_row(lab, name, ri, Z, y, tr, te))
    T = F.gate_table() if lab != "IQP4" else None
    _, n, B = pc.LABELS[lab]
    out = float(((Z[te] < 0) | (Z[te] > np.pi)).mean())
    for r in rows:                                             # corrected costs
        if r["model"] in ("full", "50", "100", "200", "proj"):
            pt = r["nocz"] or r["model"] == "proj"
            k = r["model"] if r["model"] == "full" else (0 if r["model"] == "proj" else int(r["model"]))
            circ = m.proj_circuits(len(tr), len(te), False) if pt else ps.n_circuits(len(tr), len(te), k)
            r["cost"] = circ * T[n, B, not r["nocz"]][int(pt)]
        r.update(fit=fit, outside=out)
    return rows


def do_features():
    import pareto_control as pc
    jobs = []
    for name in pc.DATASETS:
        X, _, _ = load_full(name)
        for lab in ("G41", "G81", "IQP4"):
            Z = pc.global_features(X, lab)
            y, _ = pc.engineered_labels(Z, lab)
            jobs += [(lab, name, ri, X, Z, y, tr, te, fit) for fit in ("all", "train") for ri, (tr, te) in enumerate(resamples(y))]
    df = pd.DataFrame(sum(Parallel(-1)(delayed(one)(*j) for j in jobs), []))
    df.to_csv(OUT / "features_cells.csv", index=False)
    analyse_features(df)


def analyse_features(df):
    ref = pd.read_csv("results_projected/control_teacher_joint/pc_selected.csv")
    old = pd.read_csv("results_costfirst/features_cells.csv")
    J = df[(df.fit == "all")].merge(old, on=["label", "dataset", "resample", "model", "nocz"], suffixes=("", "_old"))
    L = [f"check, features fitted on all points: {len(J)} cells, largest difference to the earlier run {(J.test_bacc - J.test_bacc_old).abs().max():.1e}"]
    B = {}
    for (lab, fit), d in df.groupby(["label", "fit"]):
        u = d[d.model.isin(["full", "50", "100", "200", "proj"])]
        S = {"oracle": d[d.model == "oracle"], "rbf_same": d[d.model == "rbf"], "rbf_best": ref[(ref.label == lab) & (ref.rule == "rbf_best")]}
        if len(u):
            S.update(q_best=pd.DataFrame([c.best(g) for _, g in u.groupby(K)]), q_knee=pd.DataFrame([c.knee(g) for _, g in u.groupby(K)]),
                     proj=pd.DataFrame([c.best(g) for _, g in u[u.model == "proj"].groupby(K)]),
                     cz=u[(u.model == "full") & ~u.nocz], nocz=u[(u.model == "full") & u.nocz])
        b = {k: v.set_index(K).test_bacc.sort_index() for k, v in S.items()}
        B[lab, fit] = b
        L += ["", f"{lab}, features fitted on {fit}: test values outside [0, pi] {d.outside.mean():.2%}; mean accuracy " + ", ".join(f"{k} {100 * v.mean():.1f}" for k, v in b.items())]
        if len(u):
            L.append(f"  without CZ gates: q_best {S['q_best'].nocz.mean():.0%}, q_knee {S['q_knee'].nocz.mean():.0%}")
        for x in ("oracle", "q_best", "q_knee", "proj", "rbf_same"):
            if x in b:
                L.append(f"  {x:8s} - rbf_best {c.pts(b[x] - b['rbf_best'])}")
                if x != "oracle":
                    L.append(f"  {x:8s} - oracle   {c.pts(b[x] - b['oracle'])}")
        if "cz" in b:
            L.append(f"  exact fidelity kernel, CZ minus no CZ {c.pts(b['cz'] - b['nocz'])}")
            L.append("  share of the oracle's advantage: " + ", ".join(f"{k} {(b[k] - b['rbf_best']).mean() / (b['oracle'] - b['rbf_best']).mean():.0%}" for k in ("q_best", "q_knee")))
    L += ["", "TRAIN minus ALL"]
    for lab in ("G41", "G81", "IQP4"):
        L += [f"  {lab} {k:8s} {c.pts(B[lab, 'train'][k] - B[lab, 'all'][k])}" for k in B[lab, "all"] if k != "rbf_best"]
    (OUT / "features_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------- D
def device_split(name, ri, Xtr, Xte, ytr_f, yte_f, r, backends, control):
    """cost_first_search.device_split, extended to fidelity kernels of circuits without CZ gates"""
    import noisy_control as nc
    import qiskit_ibm_runtime.fake_provider as fp
    from foldtune import tune_infold_subset
    from pareto_device import score
    from pareto_shots import exact_gram
    from qiskit_aer import AerSimulator
    from shots_device_study import _subset, exp_z, run_counts
    seed = BASE_SEED + ri
    pick = nc.subset if control else _subset
    itr, ite = pick(ytr_f, 40, seed), pick(yte_f, 20, seed)
    ytr, yte, ntr = ytr_f[itr], yte_f[ite], len(itr)
    n, B, k, cz, lm = int(r.n), int(r.B), int(float(r.k)), not ps.is_nocz(r.design), str(r.landmarks)
    base = dict(dataset=name, resample=ri, rule="q_knee", design=r.design, landmarks=lm)
    if cz and (lm != "proj" or n > 8):
        return [dict(base, backend="skipped")]
    land = None if lm in ("full", "proj") else np.sort(np.random.default_rng(seed).choice(ntr, 10, replace=False))

    def gram(Q, gam, N, shots=False):
        if lm == "proj":
            return m._gauss(Q, gam)
        G = exact_gram(product_gram(Q, n), land)
        return finish(G, N) if shots and land is None else G

    def grams(X, N):
        if lm == "proj":
            return m.proj_grams(X, N, n, B, cz)
        return {s: gram(m.coords(X, s, n, B, cz), None, N) for s in S_WIDE}
    a, b = reduce(r.method, Xtr, Xte, ytr_f, k, seed)
    X = np.vstack([a[itr], b[ite]])
    if r.method == "pls":
        _, s, C = tune_infold_subset(lambda Xa, Xb, ya: reduce("pls", Xa, Xb, ya, k, seed), lambda V: grams(V, len(V)), Xtr, ytr_f, itr, seed)
    else:
        _, s, C = ps.tune(grams(X, ntr), ytr, ntr, seed)
    Q0 = m.coords(X, s, n, B, cz)
    gam = m.projected_gamma(Q0[:ntr])

    def sc(Q, shots=True):
        G = gram(Q, gam, ntr, shots)
        return score(G[:ntr, :ntr], G[ntr:, :ntr], C, ytr, yte)[0]
    ideal, shot, out = sc(Q0, False), sc(m.sample_coords(Q0, 1000, np.random.default_rng([seed, 72]))), []
    for bn in backends:
        be = getattr(fp, bn)()
        sim = AerSimulator.from_backend(be, method="density_matrix")
        sim.set_options(max_parallel_threads=1)
        Fh = np.zeros((len(X), n, 3))
        for first in (range(0, n, 4) if not cz else [0]):
            w = 4 if not cz else n
            part = [i for b_ in range(B) for h in (0, n) for i in range(2 * n * b_ + h + first, 2 * n * b_ + h + first + w)]
            for i_b, (T, par) in enumerate(c.templates(be, w, B, cz, first).values()):
                cn = run_counts(sim, [T.assign_parameters(dict(zip(par, s * x[part]))) for x in X], 1000, seed + 7 * i_b + 1000 * first)
                Fh[:, first:first + w, i_b] = [exp_z(z, 1000, w) for z in cn]
        out.append(dict(base, backend=bn, s_star=s, C_star=C, bacc_ideal=ideal, bacc_shotonly=shot, bacc_device=sc(Fh.reshape(len(X), -1))))
    return out


def do_device():
    import noisy_control as nc
    import pareto_device as pdv
    from pareto_control import engineered_labels, global_features
    sel = pd.read_csv("results_faircost/selected.csv", low_memory=False)
    ctl = pd.read_csv(OUT / "control_selected.csv", low_memory=False)
    jobs, tag = [], []
    for control, names, back, t in ((False, pdv.DATASETS, pdv.BACKENDS, sel), (True, nc.DATASETS, nc.BACKENDS, ctl[(ctl.kind == "teacher") & (ctl.label == nc.LABEL)])):
        t = t[t.rule == "q_knee"].set_index(K)
        for name in names:
            X, y, _ = load_full(name)
            y = engineered_labels(global_features(X, nc.LABEL), nc.LABEL)[0] if control else y
            for ri, (tr, te) in enumerate(resamples(y, folds=10, repeats=2)[:10]):
                jobs.append((name, ri, X[tr], X[te], y[tr], y[te], t.loc[(name, ri)], back, control))
                tag.append("control" if control else "natural")
    res = Parallel(-1, verbose=5)(delayed(device_split)(*j) for j in jobs)
    df = pd.DataFrame([dict(labels=t, **r) for t, rows in zip(tag, res) for r in rows])
    df.to_csv(OUT / "device_cells.csv", index=False)
    analyse_device(df)


def analyse_device(df):
    old = pd.read_csv("results_costfirst/device_cells.csv")
    L = []
    I = ["dataset", "resample"]

    def ci(v):
        x = corrected(100 * v.dropna().groupby(level="resample").mean().values, 1.0, 0.5)
        return "%6.1f [%6.1f, %6.1f]" % (x["mean"], x["lo"], x["hi"])
    for lab, folder in (("natural", "device"), ("control", "noisy_teacher")):
        d0 = df[df.labels == lab]
        rbf = pd.read_csv(f"results_projected/{folder}/device_cells.csv")
        rbf = rbf[rbf.rule == "rbf_best"].drop_duplicates(I).set_index(I).bacc_ideal.sort_index()
        L += ["", f"{lab}: skipped {(d0.backend == 'skipped').sum()} of 40; kernels {d0.drop_duplicates(I).landmarks.value_counts().to_dict()}"]
        for bn in [x for x in d0.backend.unique() if x != "skipped"]:
            d = d0[d0.backend == bn].set_index(I).sort_index()
            o = old[(old.labels == lab) & (old.backend == bn) & (old.rule == "q_knee")].set_index(I).sort_index()
            j = d.join(o, rsuffix="_old", how="inner")
            same = j[(j.design == j.design_old) & (j.landmarks == "proj")]
            mean = lambda col: 100 * d[col].groupby(level="resample").mean().mean()
            L.append(f"  {bn:15s} ideal {mean('bacc_ideal'):.1f} shots {mean('bacc_shotonly'):.1f} device {mean('bacc_device'):.1f} ({len(d)}); device-ideal {ci(d.bacc_device - d.bacc_ideal)}; "
                     f"shots-ideal {ci(d.bacc_shotonly - d.bacc_ideal)}; ideal-RBF {ci(d.bacc_ideal - rbf)}; device-RBF {ci(d.bacc_device - rbf)}; same design as before in {len(same)}, largest difference there "
                     f"{(same.bacc_device - same.bacc_device_old).abs().max():.3f} device, {(same.bacc_ideal - same.bacc_ideal_old).abs().max():.1e} ideal")
    (OUT / "device_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"shots": do_shots, "control": do_control, "features": do_features, "device": do_device}[sys.argv[1]]()
