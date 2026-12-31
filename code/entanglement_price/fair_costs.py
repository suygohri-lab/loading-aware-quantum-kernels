"""Costs of version 2.4.0: circuits without CZ gates are priced per point, and compiled gates are counted.

Two corrections of the cost used up to version 2.4.0; no kernel is recomputed.
 1. Without CZ gates the state is a product of single-qubit states, so its fidelity kernel is prod_q (1 + r_q . r'_q) / 2.
    The Bloch vectors r_q are read out with three circuits per point.  Every kernel of such a circuit, exact, Nystroem or
    projected, therefore needs the circuits of the projected kernel, 3 (|S| N + N_te), and not one circuit per pair.
 2. Gates are counted after compilation (ibm_sherbrooke, level 3, median of five seeds), with the gates that change the
    measurement basis.  Up to version 2.4.0 the gates of the abstract circuit were counted, without the basis changes.

Usage (from the results folder):
  python ../code/entanglement_price/fair_costs.py compile     # results_faircost/compiled_gates.csv (needs Qiskit; half a minute)
  python ../code/entanglement_price/fair_costs.py select      # results_faircost/report.txt, selected.csv: the 14 datasets of the search
  python ../code/entanglement_price/fair_costs.py new         # results_faircost/report_new.txt, selected_new.csv: the 12 new datasets"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import cost_first_search as c
import pareto_search as ps
import projected_search as m

OUT, K = Path("results_faircost"), c.K
STRUCTS = [(4, 0)] + list(ps.STRUCTS)               # B = 0: angle encoding of four features (default design)


def compile_counts(seeds=5):
    from qiskit import QuantumCircuit, transpile
    from qiskit.transpiler import CouplingMap
    from qiskit_ibm_runtime.fake_provider import FakeFez, FakeSherbrooke

    from pareto_device import reupload_template
    rows, rng = [], np.random.default_rng(c.BASE_SEED)

    def state(n, B, cz):
        if B == 0:
            q = QuantumCircuit(n)
            for i, a in enumerate(rng.uniform(0.2, np.pi - 0.2, n)):
                q.ry(a, i)
            return q
        q, a = reupload_template(n, B, "a", cz)
        return q.assign_parameters(rng.uniform(0.2, np.pi - 0.2, len(a)))

    for name, be in (("ibm_sherbrooke", FakeSherbrooke()), ("ibm_fez", FakeFez())):
        basis = [g for g in be.operation_names if g in {"cx", "ecr", "cz", "rz", "sx", "x"}]
        cmap = CouplingMap(list(be.coupling_map.get_edges()))
        for n, B in STRUCTS:
            for cz in ((True, False) if B else (False,)):
                circ = {"pair": state(n, B, cz).compose(state(n, B, cz).inverse())}
                for P in "XYZ":
                    q = state(n, B, cz)
                    if P == "Y":
                        q.sdg(range(n))
                    if P != "Z":
                        q.h(range(n))
                    circ[P] = q
                for kind, q in circ.items():
                    ops = [transpile(q, basis_gates=basis, coupling_map=cmap, optimization_level=3, seed_transpiler=s).count_ops() for s in range(seeds)]
                    cnt = lambda f: float(np.median([sum(v for g, v in o.items() if f(g)) for o in ops]))
                    rows.append(dict(backend=name, n=n, B=B, cz=cz, circuit=kind, gates=cnt(lambda g: True), gates_not_rz=cnt(lambda g: g != "rz"),
                                     two_qubit=cnt(lambda g: g in ("cx", "ecr", "cz"))))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "compiled_gates.csv", index=False)


def gate_table(backend="ibm_sherbrooke", col="gates"):
    """{(n, B, cz): (gates of the pair circuit, mean gates of the three point circuits)}"""
    d = pd.read_csv(OUT / "compiled_gates.csv")
    d = d[d.backend == backend]
    out = {}
    for k, g in d.groupby(["n", "B", "cz"]):
        v = g.set_index("circuit")[col]
        out[k] = v["pair"], v[["X", "Y", "Z"]].mean()
    return out


def recost(cells, sizes, backend="ibm_sherbrooke", col="gates"):
    """cells with circuits, cost and cost_2q replaced; sizes: {(dataset, resample): (N, N_te)}"""
    T, T2 = gate_table(backend, col), gate_table(backend, "two_qubit")
    q = cells.copy()
    lm = q.landmarks.astype(str)
    point = (lm == "proj") | q.design.str.endswith("_nocz") | (q.B == 0)
    circ, cost, two = [], [], []
    for d, r, n, B, meth, pt, old, des in zip(q.dataset, q["resample"], q.n, q.B, q.method, point, q.circuits, q.design):
        if n == 0:                                   # RBF kernel
            circ.append(0.0), cost.append(0.0), two.append(0.0)
            continue
        cz = not (des.endswith("_nocz") or B == 0)
        x = m.proj_circuits(*sizes[d, r], meth == "pls") if pt else float(old)
        circ.append(x), cost.append(x * T[int(n), int(B), cz][int(pt)]), two.append(x * T2[int(n), int(B), cz][int(pt)])
    q["circuits"], q["cost"], q["cost_2q"] = circ, cost, two
    return q


def refit_pairs(cells):
    """Charge the PLS refits of the inner folds to the pair circuits, as was already done for the 14 search datasets.
    The saved cells of the 12 new datasets price them without the refits; recost() counts them for point circuits only."""
    a = cells.landmarks.astype(str) == "proj"
    return pd.concat([ps.refit_cost(cells[~a]), cells[a]]).sort_index()


def sizes_of(cells):
    d = cells[cells.family == "q_default"]
    return {(r.dataset, r.resample): ps._solve_split(int(r.circuits)) for r in d.itertuples()}


def search_cost(q, col="cost"):
    """Gates of a whole search; every circuit without CZ gates is run once and serves all of its kernels."""
    a = q[q.nocz].drop_duplicates(K + ["design"])
    return pd.concat([a, q[~q.nocz]]).groupby(K)[col].sum()


def halving(q):
    out, N0, g = [], ps.N0, len(ps.S_WIDE)
    for kk, t in q.groupby(K):
        t = t.assign(st=np.where(t.nocz, t.design, t.design + np.where(t.landmarks == "proj", "|P", "|F")))
        s = t.sort_values("cv0", ascending=False, kind="stable").drop_duplicates("st")
        r0 = sum(3 * g * N0 * (3 if r.method == "pls" else 1) if r.landmarks == "proj" or r.nocz else
                 (ps.n_circuits_refit(N0, 0, "full") - N0 * (N0 - 1) // 2 if r.method == "pls" else g * N0 * (N0 - 1) // 2) for r in s.itertuples())
        u = t[t.st.isin(s.st.iloc[:int(np.ceil(len(s) / 2))])]
        b, f = c.best(u), c.best(t)
        one = lambda v: pd.concat([v[v.nocz].drop_duplicates("design"), v[~v.nocz]]).circuits.sum()
        out.append({**b.to_dict(), "same": b.design == f.design and b.landmarks == f.landmarks, "saved": 1 - (r0 + one(u)) / one(t)})
    return pd.DataFrame(out)


COLS = K + ["design", "landmarks", "method", "n", "B", "k", "nocz", "s_star", "C_star", "cv_bacc", "test_acc", "test_bacc", "test_prec", "test_f1",
            "test_auc", "circuits", "cost", "cost_2q"]


def analyse(q, ref, nystroem):
    """Selected designs {rule: frame} and the report lines.  ref: rows of the RBF and default designs with column rule"""
    S = c.rules(q)
    F = c.fixed_rules(q)
    S.update(fixed=F["pca", 12, False], fixed_cz=F["pca", 12, True])
    S.update({r: ref[ref.rule == r] for r in ("rbf_best", "q_default")})
    if nystroem:
        S["q_sh"] = halving(q)
    keep = pd.concat([v.reindex(columns=COLS).assign(rule=r) for r, v in S.items()])
    S = {r: v.set_index(K).sort_index() for r, v in S.items()}
    b = {r: v.test_bacc for r, v in S.items()}
    cell = q.set_index(K + ["design", "landmarks"])
    twin = lambda t, x: cell.loc[[(d, r, v.design, x) for (d, r), v in t.iterrows()]].reset_index().set_index(K).sort_index()
    L = ["ACCURACY (points)"]
    pairs = [("q_knee", "q_exact"), ("q_best", "q_exact"), ("fixed", "q_exact"), ("fixed", "cz_q_exact"), ("q_knee", "cz_q_exact"), ("q_best", "cz_q_exact"),
             ("q_exact", "cz_q_exact"), ("fixed", "q_knee"), ("fixed", "q_best"), ("fixed", "fixed_cz"), ("q_knee", "q_best"), ("q_knee", "cz_q_knee"), ("q_best", "cz_q_best")]
    pairs += [(a, "rbf_best") for a in ("q_best", "q_knee", "fixed", "fixed_cz", "q_exact", "cz_q_exact", "f_knee")] + [(a, "q_default") for a in ("q_best", "q_knee", "fixed", "rbf_best")]
    pairs += [("q_sh", "q_best")] if nystroem else []
    L += [f"  {a:10s} - {x:10s} {c.pts(b[a] - b[x])}" for a, x in pairs]
    L += ["", "COST: ratio of compiled gates (geometric mean)"]
    L += [f"  {a:10s} / {x:8s} {c.times(S[a].cost / S[x].cost)}" for a in ("cz_q_exact", "q_exact") for x in ("fixed", "fixed_cz", "q_knee", "q_best", "f_knee", "q_default")]
    L += [f"  cz_q_exact / {x:9s} two-qubit gates {c.times(S['cz_q_exact'].cost_2q / S[x].cost_2q)}" for x in ("fixed_cz", "cz_q_knee")]
    L += [f"  {a} / {x} {c.times(S[a].cost / S[x].cost)}" for a, x in (("fixed_cz", "fixed"), ("q_knee", "fixed"))]
    e = S["q_exact"]
    L.append(f"  q_exact without CZ gates in {e.nocz.mean():.0%} of splits; saving of fixed there {c.ratio((e.cost / S['fixed'].cost)[e.nocz])[0]:.2f}, elsewhere {c.ratio((e.cost / S['fixed'].cost)[~e.nocz])[0]:.1f}")
    t = twin(S["cz_q_exact"], "proj")
    L.append(f"  cz_q_exact -> its projected kernel: {c.times(S['cz_q_exact'].cost / t.cost)}; two-qubit gates {c.times(S['cz_q_exact'].cost_2q / t.cost_2q)}; accuracy {c.pts(t.test_bacc - S['cz_q_exact'].test_bacc)}; minus rbf {c.pts(t.test_bacc - b['rbf_best'])}")
    t2 = twin(S["cz_q_exact"].assign(design=S["cz_q_exact"].design + "_nocz"), "full")
    L.append(f"  cz_q_exact -> the same without CZ gates, fidelity kernel: {c.times(S['cz_q_exact'].cost / t2.cost)}; accuracy {c.pts(t2.test_bacc - S['cz_q_exact'].test_bacc)}")
    f_ = twin(S["fixed"], "full")
    L.append(f"  fixed with the fidelity kernel instead (same circuits): accuracy minus fixed {c.pts(f_.test_bacc - b['fixed'])}; minus cz_q_exact {c.pts(f_.test_bacc - b['cz_q_exact'])}; minus rbf {c.pts(f_.test_bacc - b['rbf_best'])}")
    if nystroem:
        t = twin(S["cz_q_exact"], "50")
        L.append(f"  cz_q_exact -> its Nystroem kernel, 50 landmarks: {c.times(S['cz_q_exact'].cost / t.cost)}; accuracy {c.pts(t.test_bacc - S['cz_q_exact'].test_bacc)}; minus rbf {c.pts(t.test_bacc - b['rbf_best'])}")
    L += ["", "WHAT WAS SELECTED"]
    for r in ("q_best", "q_knee", "f_knee", "q_exact", "cz_q_knee", "cz_q_exact"):
        t = S[r]
        L.append(f"  {r}: no CZ gates {t.nocz.mean():.0%}, projected {(t.landmarks == 'proj').mean():.0%}, exact fidelity {(t.landmarks == 'full').mean():.0%}, one block {(t.B == 1).mean():.0%}, "
                 f"PCA {(t.method == 'pca').mean():.0%}, qubits 4/8/12 " + "/".join(f"{(t.n == n).mean():.0%}" for n in c.CAPS) + f"; median s {t.s_star.median():g}")
    L.append("  q_knee without CZ gates, by dataset: " + ", ".join(f"{k} {v:.0%}" for k, v in S["q_knee"].nocz.groupby(level=0).mean().items()))
    L.append("  saving of q_knee and fixed over cz_q_exact, by dataset: " + ", ".join(
        f"{k} {np.exp(v):.0f}/{np.exp(w):.0f}" for (k, v), w in zip(np.log(S['cz_q_exact'].cost / S['q_knee'].cost).groupby(level=0).mean().items(), np.log(S['cz_q_exact'].cost / S['fixed'].cost).groupby(level=0).mean())))
    tot = search_cost(q)
    L += ["", f"SEARCH (medians): search / q_knee {(tot / S['q_knee'].cost).median():.0f}; search / cz_q_exact {(tot / S['cz_q_exact'].cost).median():.1f}; search / fixed {(tot / S['fixed'].cost).median():.0f}"]
    if nystroem:
        L.append(f"  halving: same design {S['q_sh'].same.mean():.0%}, circuits saved {S['q_sh'].saved.median():.0%}")
    L += ["", "FIXED RULES: cv; minus rbf_best; minus q_knee; saving over cz_q_exact"]
    for (method, cap, cz), v in F.items():
        v = v.set_index(K).sort_index()
        L.append(f"  {method} up to {cap:2d} qubits, {'CZ' if cz else 'no CZ'}: cv {100 * v.groupby(level=0).cv_bacc.mean().mean():.2f}; {c.pts(v.test_bacc - b['rbf_best'])}; {c.pts(v.test_bacc - b['q_knee'])}; {c.times(S['cz_q_exact'].cost / v.cost)}")
    L += ["", "MARGIN EPS: saving over cz_q_exact; no CZ gates; minus rbf_best; minus cz_q_exact"]
    for x in (0, .005, .01, .02, .03):
        t = c.rules(q, x)["q_knee"].set_index(K).sort_index()
        L.append(f"  {x:5.3f}: {c.times(S['cz_q_exact'].cost / t.cost)}; {t.nocz.mean():.0%}; {c.pts(t.test_bacc - b['rbf_best'])}; {c.pts(t.test_bacc - b['cz_q_exact'])}")
    return keep, L


def run(new):
    if new:
        cells = refit_pairs(pd.read_csv("results_newdata/cells.csv", low_memory=False))
        ref = pd.read_csv("results_newdata/selected.csv", low_memory=False)
        ref = ref.assign(rule=ref.rule.replace({"rbf": "rbf_best"}))
        ref = pd.concat([ref[ref.rule == "rbf_best"], cells[cells.family == "q_default"].assign(rule="q_default")])
    else:
        cells = pd.read_csv("results_projected/joint_nocz/ps_cells.csv", low_memory=False)
        ref = pd.read_csv("results_projected/joint_nocz/ps_selected.csv")
        ref = pd.concat([ref[ref.rule == "rbf_best"], cells[cells.family == "q_default"].assign(rule="q_default")])
    sizes = sizes_of(cells)
    ref = pd.concat([ref[ref.rule == "rbf_best"], recost(ref[ref.rule == "q_default"], sizes)])
    keep, L = analyse(c.quantum(recost(cells[cells.family == "q"], sizes)), ref, not new)
    tag = "_new" if new else ""
    keep.to_csv(OUT / f"selected{tag}.csv", index=False)
    q0 = cells[cells.family == "q"]
    L += ["", "OTHER WAYS TO COUNT: cz_q_exact / fixed"]
    for be, col in (("ibm_sherbrooke", "gates"), ("ibm_sherbrooke", "gates_not_rz"), ("ibm_fez", "gates"), ("ibm_fez", "gates_not_rz")):
        q = c.quantum(recost(q0, sizes, be, col))
        a, f = c.rules(q)["cz_q_exact"].set_index(K).sort_index(), c.fixed_rules(q)["pca", 12, False].set_index(K).sort_index()
        L.append(f"  {be} {col}: {c.times(a.cost / f.cost)}")
        L += [f"     circuits: {c.times(a.circuits / f.circuits)}"] if col == "gates" else []
    (OUT / f"report{tag}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"compile": compile_counts, "select": lambda: run(False), "new": lambda: run(True)}[sys.argv[1]]()
