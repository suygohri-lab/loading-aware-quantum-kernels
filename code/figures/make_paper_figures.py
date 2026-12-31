"""All figures of the paper, version 2.4.0. Every value and every circuit comes from the result files or the code of
this release; nothing is drawn or typed by hand.

  Fig1.pdf   : diagram, a fidelity kernel loads pairs of points and a projected kernel loads single points
  Fig2.pdf   : diagram, the parts of the study
  Fig3.pdf   : the circuit G(4,1) and the circuit of the fixed design, read from pareto_device.reupload_template
  Fig4.pdf   : what the CZ gates cost and what they add, for the fidelity and the projected kernel on all 26 datasets
               (results_projected/joint_nocz, results_newdata/cells.csv, costs of fair_costs.py)
  Fig5.pdf   : (a) accuracy against loading cost (results_projected/joint_nocz, results_faircost/selected.csv),
               (b) cost of the exact fidelity kernel over that of the projected kernel of the same circuit, against N,
                   for the 14 datasets of the search and the 12 new ones (results_newdata/cells.csv)
  Fig6.pdf   : the fixed design against the best entangling fidelity design and the searched RBF kernel on all 26 datasets
               (results_faircost/selected.csv, results_faircost/selected_new.csv)
  Fig7.pdf   : (a) accuracy against shots (results_costfirst/shots_cells.csv),
               (b) entangling layouts under simulated device noise (results_onestudy/gdevice)
  FigD1.pdf  : loading cost and accuracy of the fixed encodings (results_onestudy/figres)
  FigB1.pdf  : amplitude encoding after reducing the data (results_onestudy/figres)

Usage (from the results folder):  python ../code/figures/make_paper_figures.py [output_folder] [Fig1 Fig5 ...]"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import t as student

import fair_costs as fc                              # before extended_study: it sets the bandwidth grid of the search
from extended_study import corrected

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results_costfirst")
K = ["dataset", "resample"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})
GREY, BAND = "#6B6B6B", "#E9E9E9"
# one colour and one marker per design, the same in every figure
DESIGN = {"fixed": ("fixed design", "#D9A400", "P"), "q_knee": ("$\\varepsilon$-optimal", "#C25E00", "D"),
          "q_best": ("maximum accuracy", "#7A5195", "*"), "cz_q_exact": ("best entangling fidelity", "#1F3A5F", "s")}
# the two groups of datasets, the same in Figs 5b and 6
SEARCH, NEW = dict(color="#2E8B7A", marker="o", label="14 search datasets"), dict(color="#222222", marker="D", label="12 new datasets")


def letter(ax, s, x, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


# ------------------------------------------------------------------------------------------ diagrams (units: inches)
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, head=None, fc="white", ec=GREY, lw=0.8, size=7):
    """Box with its lower left corner at (x, y); optional bold first line."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=lw, zorder=2))
    if head:
        ax.text(x + w / 2, y + h - 0.06, head, ha="center", va="top", fontsize=size, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + (h - 0.16) / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25, zorder=3)


def arrow(ax, *points):
    """Straight segments through the points, with a head at the last one."""
    for p, q in zip(points[:-2], points[1:-1]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#333333", lw=0.9, solid_capstyle="round", zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=7, color="#333333", lw=0.9,
                                 shrinkA=0, shrinkB=0, zorder=1))


def figure1():
    """Pairs of points against single points."""
    fig, ax = canvas(5.15, 2.75)
    FID, PROJ = DESIGN["cz_q_exact"][1], DESIGN["fixed"][1]
    box(ax, 0.02, 1.27, 0.66, 0.6, "$N$ training\npoints $\\mathbf{x}$")
    for y, c, title, steps, count in (
            (1.72, FID, "Entangling circuit, fidelity kernel: a circuit for every pair",
             ("Load $\\mathbf{x}$\n$U(\\mathbf{x})$", "Un-load $\\mathbf{x}'$\n$U^\\dagger(\\mathbf{x}')$", "Measure\nthe overlap"), "$N(N-1)/2$\ncircuits"),
            (0.52, PROJ, "No entangling gates, or projected kernel: 3 per point",
             ("Load $\\mathbf{x}$\n$U(\\mathbf{x})$", "Measure all\nqubits in\n$X$, $Y$ or $Z$", "Compare\npoints\nclassically"), "$3N$\ncircuits")):
        ax.add_patch(FancyBboxPatch((0.93, y), 3.35, 0.92, boxstyle="round,pad=0,rounding_size=0.05", fc="#F6F6F6", ec=c, lw=1.3, zorder=0))
        ax.text(1.0, y + 0.86, title, fontsize=7, fontweight="bold", va="top")
        for i, t in enumerate(steps):
            box(ax, 1.02 + 0.83 * i, y + 0.1, 0.72, 0.52, t, fc="white", size=7)
            if i:
                arrow(ax, (1.02 + 0.83 * i - 0.11, y + 0.36), (1.02 + 0.83 * i, y + 0.36))
        ax.text(3.88, y + 0.36, count, fontsize=8, ha="center", va="center")
        m = y + 0.36
        arrow(ax, (0.68, 1.57), (0.8, 1.57), (0.8, m), (0.93, m))
        arrow(ax, (4.28, m), (4.4, m), (4.4, 1.57), (4.5, 1.57))
    box(ax, 4.5, 1.22, 0.63, 0.7, "Kernel\nmatrix,\nSVM")
    box(ax, 0.02, 0.05, 5.11, 0.3, "Loading cost  =  circuits, summed over all bandwidths tried  ×  shots per circuit  ×  gates per circuit", fc=BAND, ec=BAND)
    return fig


def figure2():
    """Parts of the study: a design is built, scored on accuracy and cost, chosen, and tested."""
    fig, ax = canvas(5.15, 3.72)

    def band(y, h, title):
        ax.add_patch(FancyBboxPatch((0.02, y), 5.11, h, boxstyle="round,pad=0,rounding_size=0.05", fc="#F6F6F6", ec="#BBBBBB", lw=0.8, zorder=0))
        ax.text(0.1, y + h - 0.05, title, fontsize=7.5, fontweight="bold", va="top")
    band(2.58, 1.12, "1  A design: how the data are loaded and compared")
    g = 0.13
    w = (4.95 - 3 * g) / 4
    xs = [0.1 + i * (w + g) for i in range(4)]
    for x, head, t in zip(xs, ("Features", "Circuit", "Kernel", "Classifier"),
                          ("PCA or PLS,\n8 to 32 features,\nscaled to angles", "4 to 12 qubits,\n1 or 2 blocks,\nCZ chain or none",
                           "exact fidelity,\nNyström or\nprojected", "SVM, tuned\nbandwidth $s$ and\nconstant $C$")):
        box(ax, x, 2.66, w, 0.78, t, head)
    for x in xs[1:]:
        arrow(ax, (x - g, 3.05), (x, 3.05))
    band(1.3, 1.05, "2  The comparisons, on 14 datasets")
    fx, fc = DESIGN["fixed"][1], DESIGN["q_knee"][1]
    box(ax, 0.1, 1.38, 1.55, 0.7, "with or without CZ gates:\nloading cost and accuracy", "Same circuit")
    box(ax, 1.82, 1.38, 1.55, 0.7, "lowest cost with accuracy\nwithin $\\varepsilon$ of the best", "Search per dataset", ec=fc, lw=1.4)
    box(ax, 3.5, 1.38, 1.55, 0.7, "PCA, 1 block, no CZ gates,\nprojected kernel", "Fixed design", ec=fx, lw=1.4)
    arrow(ax, (2.57, 2.58), (2.57, 2.35))
    band(0.04, 1.03, "3  The tests")
    arrow(ax, (2.57, 1.3), (2.57, 1.07))
    for x, head, t in zip(xs, ("RBF kernel", "New data", "Shots and noise", "Known advantage"),
                          ("searched on the\nsame grid", "pairs and fixed design,\n12 new datasets", "finite shots, three\nIBM noise models", "labels made by a\nquantum kernel")):
        box(ax, x, 0.12, w, 0.66, t, head)
    return fig


def draw_circuit(ax, qc, x0, dx):
    """Draw a Qiskit circuit of RY, RZ and CZ gates; one column per layer of rotations, CZ gates one after another."""
    n, depth, xs = qc.num_qubits, {q: 0 for q in range(qc.num_qubits)}, []
    gates = []
    for ins in qc.data:
        qs = [qc.find_bit(q).index for q in ins.qubits]
        col = max(depth[q] for q in qs)
        if ins.operation.name == "cz" and gates and gates[-1][0] == "cz":
            col = max(col, gates[-1][2] + 1)
        gates.append((ins.operation.name, qs, col, ins.operation.params))
        for q in qs:
            depth[q] = col + 1
    ncz = [g[2] for g in gates if g[0] == "cz"]
    if ncz:                                          # rotations after a chain start in one column
        gates = [g if g[2] <= min(ncz) or g[0] == "cz" else (g[0], g[1], max(ncz) + 1 + (g[0] == "rz"), g[3]) for g in gates]
    pos, x = {}, x0                                  # narrow columns for CZ gates
    for c in range(max(g[2] for g in gates) + 1):
        step = 0.2 if c in ncz else dx
        pos[c] = x + step / 2
        x += step
    for q in range(n):
        y = (n - 1 - q) * 0.36 + 0.2
        ax.plot([x0 - 0.05, x + 0.06], [y, y], color="#333333", lw=0.8, zorder=0)
        ax.text(x0 - 0.08, y, "$|0\\rangle$", fontsize=7.5, ha="right", va="center")
    for name, qs, c, par in gates:
        ys = [(n - 1 - q) * 0.36 + 0.2 for q in qs]
        if name == "cz":
            ax.plot([pos[c]] * 2, ys, color=GREY, lw=1.0, zorder=1)
            ax.scatter([pos[c]] * 2, ys, s=13, color="black", zorder=2)
        else:
            i = par[0].index + 1 if hasattr(par[0], "index") else None
            ax.add_patch(Rectangle((pos[c] - dx / 2 + 0.025, ys[0] - 0.135), dx - 0.05, 0.27, fc="#DCE8F4" if name == "ry" else "white", ec="#333333", lw=0.7, zorder=2))
            ax.text(pos[c], ys[0], "$R_%s(sx_%d)$" % (name[1].upper(), i), fontsize=7, ha="center", va="center", zorder=3)
    return x, sorted({g[0] for g in gates}), len(gates)


def figure3():
    """G(4,1) and the circuit of the fixed design on four qubits, read from the circuits that were simulated."""
    from pareto_device import reupload_template
    fig, ax = canvas(5.15, 1.72)
    dx = 0.47
    for cz, x0, title in ((True, 0.34, "a"), (False, 3.2, "b")):
        qc, _ = reupload_template(4, 1, "a", cz)
        _, kinds, k = draw_circuit(ax, qc, x0, dx)
        print("Fig. 3", "with CZ" if cz else "fixed design", kinds, k, "gates")
        ax.text(x0 - 0.3, 1.68, title, fontsize=10, fontweight="bold", va="top")
        ax.text(x0 - 0.12, 1.665, "$G(4,1)$, with a chain of CZ gates" if cz else "Fixed design, no CZ gates", fontsize=7.5, va="top")
    return fig


ENC = {"angle": ("Angle", "#2E6DA4"), "iqp": ("IQP", "#B8407A"), "zz": ("ZZ", "#2E8B7A"), "amplitude": ("Amplitude", "#222222")}


def figure_d1():
    """Accuracy of the fixed encodings against the two-qubit gates that load one point."""
    res = Path("results_onestudy/figres")
    q = pd.read_csv(res / "qs_paired_vs_rbf.csv")
    q = q[q.metric == "test_bacc"]
    g = pd.read_csv(res / "gate_counts.csv")
    g = g[(g["mode"] == "routed") & (g.opt_level == 3) & (g.circuit == "state")].set_index(["embedding", "n"]).twoq_median
    amp = pd.read_csv(res / "loading_counts.csv")
    amp = amp[(amp.family == "dense_real") & (amp.toolchain == "qiskit_routed_opt3")].groupby("n").twoq.median()
    fig, ax = plt.subplots(figsize=(4.5, 2.9))
    ax.axhspan(-2, 2, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    for k in ("angle/fidelity", "angle/projected", "iqp/fidelity", "iqp/projected", "zz/fidelity", "zz/projected", "amplitude/fidelity"):
        e, kind = k.split("/")
        s = q[q.kernel == k].sort_values("n_qubits")
        x = np.array([amp[int(np.ceil(np.log2(n)))] if e == "amplitude" else g[(e, n)] for n in s.n_qubits], float)
        y = 100 * s["mean"].values
        lab, c = ENC[e]
        mk = "D" if e == "amplitude" else "o" if kind == "fidelity" else "s"
        shift = {"angle/fidelity": -0.05, "angle/projected": 0.05}.get(k, 0)
        ax.errorbar(x + shift, y, yerr=[y - 100 * s.lo.values, 100 * s.hi.values - y], fmt="-" + mk, color=c, lw=0.7, elinewidth=0.7, ms=4,
                    mfc=c if kind == "fidelity" else "white", mew=0.9, label=f"{lab}, {kind}", zorder=3)
        print("Fig. D1", k, dict(zip(s.n_qubits, zip(x.round(1), y.round(2)))))
        if e == "amplitude":
            for xi, yi, n in zip(x, y, s.n_qubits):
                ax.annotate(f"$d={n}$", (xi, yi), xytext={4: (5, -9), 6: (5, -9)}.get(n, (-5, 4)), textcoords="offset points",
                            fontsize=7, ha="left" if n in (4, 6) else "right")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(-0.3, 900)
    ax.set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Compiled two-qubit gates to load one point")
    ax.set_ylabel("Balanced accuracy minus\ntuned RBF kernel (points)")
    ax.legend(loc="lower right", handletextpad=0.4)
    return fig


def figure_b1():
    """Amplitude encoding of reduced data: accuracy change against the saving in gates."""
    r = pd.read_csv("results_onestudy/figres/v2_reduction_pooled.csv")
    r = r[r.scope == ("real datasets" if (r.scope == "real datasets").any() else "all datasets")].dropna(subset=["median_gate_saving"])
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axhspan(-2, 2, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    for key, lab, c, mk in (("pca", "PCA", "#2E6DA4", "o"), ("randproj", "random projection", "#B8407A", "^"), ("no dim", "fewer points only", "#222222", "s")):
        s = r[r.setting.str.startswith(key)]
        y = 100 * s["mean"].values
        ax.errorbar(s.median_gate_saving, y, yerr=[y - 100 * s.lo.values, 100 * s.hi.values - y], fmt=mk, color=c, ms=4, lw=0.8, label=lab, zorder=3)
        print("Fig. B1", lab, list(zip(s.median_gate_saving.round(1), y.round(1))))
    ax.set_xscale("log")
    ax.set_xlim(2.6, 24)
    ax.set_xticks([3, 5, 10, 20], ["3×", "5×", "10×", "20×"])
    ax.minorticks_off()
    ax.set_xlabel("Saving in two-qubit gates")
    ax.set_ylabel("Change in balanced\naccuracy (points)")
    ax.legend(loc="lower left")
    return fig


def figure4():
    """Same circuit with and without the CZ chain: gates and accuracy, one point per dataset (mean over designs and splits)."""
    fig, ax = plt.subplots(figsize=(4.5, 2.9))
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    res = {"full": [], "proj": []}
    for path, g in (("results_projected/joint_nocz/ps_cells.csv", SEARCH), ("results_newdata/cells.csv", NEW)):
        cells = pd.read_csv(path, low_memory=False)
        q = fc.recost(cells[cells.family == "q"], fc.sizes_of(cells))
        q["landmarks"], q["cz"] = q.landmarks.astype(str), ~q.design.str.endswith("_nocz")
        q["design"] = q.design.str.replace("_nocz", "")
        for lm in ("full", "proj"):
            t = q[q.landmarks == lm].pivot_table(index=K + ["design"], columns="cz", values=["test_bacc", "cost"])
            d = pd.DataFrame(dict(gain=100 * (t["test_bacc", True] - t["test_bacc", False]), lr=np.log(t["cost", True] / t["cost", False])))
            d = d.groupby(level=K).mean().groupby(level="dataset").mean()
            res[lm].append(d)
            ax.scatter(np.exp(d.lr), d.gain, s=20, marker=g["marker"], facecolor=g["color"] if g is SEARCH else "white", edgecolor=g["color"], lw=0.9,
                       zorder=3, label=g["label"] if lm == "full" else None)
    for lm, lab in (("full", "Fidelity kernel"), ("proj", "Projected kernel")):
        d = pd.concat(res[lm])
        w = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        x, y = np.exp(d.lr.mean()), d.gain.mean()
        ax.errorbar([x], [y], xerr=[[x - np.exp(d.lr.mean() - w.lr)], [np.exp(d.lr.mean() + w.lr) - x]], yerr=[[w.gain], [w.gain]], fmt="s", color="#C0392B", ms=6,
                    capsize=3, lw=1.6, zorder=5, label="mean of the 26 and 95% interval" if lm == "full" else None)
        print("Fig. 4", lm, len(d), "x%.3g" % x, "%.2f [%.2f, %.2f]" % (y, y - w.gain, y + w.gain))
        ax.text(x, 4.75, f"{lab}\n{x:.0f}× the gates,\n{y:+.1f} points", ha="center", va="bottom", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(1, 1500)
    ax.set_ylim(-1.8, 6.6)
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1×", "3×", "10×", "30×", "100×", "300×", "1000×"])
    ax.minorticks_off()
    ax.set_xlabel("Gates with the CZ chain relative to the same circuit without it")
    ax.set_ylabel("Balanced accuracy added\nby the CZ chain (points)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, handletextpad=0.3, columnspacing=1.0)
    return fig


def figure5():
    cells = pd.read_csv("results_projected/joint_nocz/ps_cells.csv", low_memory=False)
    cells = fc.recost(cells[cells.family.isin(["q", "q_default"])], fc.sizes_of(cells))
    sel = pd.read_csv("results_faircost/selected.csv", low_memory=False)
    q = cells[cells.family == "q"].copy()
    q["landmarks"] = q.landmarks.astype(str)
    q["key"] = q.design + "|" + q.landmarks
    cnt = q.groupby("dataset").key.nunique()
    full = cnt[cnt == cnt.max()].index
    d0 = cells[cells.family == "q_default"][K + ["test_bacc", "cost"]]

    def rel(t):
        t = t[t.dataset.isin(full)].merge(d0, on=K, suffixes=("", "_def"))
        return t.assign(dB=100 * (t.test_bacc - t.test_bacc_def), lr=np.log10(t.cost.where(t.cost > 0) / t.cost_def))
    P = rel(q).groupby(["key", "landmarks"])[["dB", "lr"]].mean().reset_index()
    P["ratio"], P["nocz"] = 10 ** P.lr, P.key.str.contains("_nocz")
    R = rel(sel).groupby("rule")[["dB", "lr"]].mean()
    kind = np.where(P.landmarks == "proj", "projected", np.where(P.landmarks == "full", "exact", "Nyström"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(4.9, 3.0), gridspec_kw=dict(width_ratios=[2.4, 1], wspace=0.5))
    for k, mk in (("projected", "^"), ("Nyström", "o"), ("exact", "s")):
        for nocz in (True, False):
            d = P[(P.nocz == nocz) & (kind == k)]
            ax.scatter(d.ratio, d.dB, s=20, marker=mk, facecolor="#A9A9A9" if nocz else "white", edgecolor=GREY,
                       lw=0.7, zorder=3, label=f"{k}, {'no CZ gates' if nocz else 'CZ chain'}")
    front, top = [], -1e9
    for _, r in P.sort_values(["ratio", "dB"], ascending=[True, False]).iterrows():
        if r.dB > top:
            front.append(r)
            top = r.dB
    F = pd.DataFrame(front)
    ax.step(F.ratio, F.dB, where="post", color="black", lw=0.8, zorder=2)
    rbf = R.loc["rbf_best", "dB"]
    ax.axhline(rbf, color=GREY, ls="--", lw=0.9, zorder=1)
    ax.text(6500, rbf + 0.08, "searched RBF kernel (no quantum cost)", color=GREY, fontsize=7, ha="right", va="bottom")
    ax.scatter([1], [0], marker="X", s=45, color="black", zorder=6)
    ax.text(0.8, 0.13, "default\ndesign", fontsize=7, va="bottom", ha="center")
    for rule, (lab, col, mk) in DESIGN.items():
        x, y = 10 ** R.loc[rule, "lr"], R.loc[rule, "dB"]
        ax.scatter([x], [y], marker=mk, s=110 if mk == "*" else 48, color=col, edgecolor="black", lw=0.7, zorder=8 if rule == "fixed" else 7, label=lab)
        print(rule, "x%.3f" % x, "%.2f" % y)
    print("RBF %.2f" % rbf, "datasets", len(full), "settings", len(P), F[["key", "ratio", "dB"]].round(2).values.tolist())
    ax.set_xscale("log")
    t = [1, 10, 100, 1000]
    ax.set_xticks(t, [f"{v:g}×" for v in t])
    ax.minorticks_off()
    ax.set_xlim(0.3, 9000)
    ax.set_ylim(min(-0.6, P.dB.min() - 0.3), 5.5)
    ax.set_xlabel("Gates relative to the default design")
    ax.set_ylabel("Balanced accuracy gain over\nthe default design (points)")
    N = np.logspace(2, 4, 50)
    pair, point = fc.gate_table()[4, 1, True]
    bx.plot(N, pair * (12 * N * (N - 1) / 2 + N / 9 * N) / (point * 3 * (12 * N + N / 9)), color=GREY, lw=1.0, label="Proposition 1")
    new = pd.read_csv("results_newdata/cells.csv", low_memory=False)
    new = fc.recost(new[new.family == "q"], fc.sizes_of(new)).assign(landmarks=lambda d: d.landmarks.astype(str))
    for data, lab, st in ((q, "14 search", dict(s=17, color=SEARCH["color"], lw=0, zorder=3)),
                          (new, "12 new", dict(s=26, marker="D", facecolor="none", edgecolor=NEW["color"], lw=0.8, zorder=4))):
        d = data[data.design == "pca_n4_B1"]
        g = d.pivot_table(index="dataset", columns="landmarks", values="cost")
        n0 = d[d.landmarks == "proj"].groupby("dataset").circuits.mean() / (3 * (12 + 1 / 9))
        y = (g["full"] / g["proj"]).reindex(n0.index)
        bx.scatter(n0, y, label=lab, **st)
        print(lab, len(y), "N %.0f to %.0f" % (n0.min(), n0.max()), "ratio %.0f to %.0f" % (y.min(), y.max()))
    bx.legend(loc="upper center", bbox_to_anchor=(0.3, -0.24), handletextpad=0.3, borderpad=0)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xticks([100, 1000, 10000], ["100", "1k", "10k"])
    bx.set_yticks([30, 100, 300, 1000, 3000], ["30×", "100×", "300×", "1000×", "3000×"])
    bx.minorticks_off()
    bx.set_xlabel("Training points $N$")
    bx.set_ylabel("Exact fidelity / projected,\nsame circuit (gates)")
    letter(ax, "a", -0.14)
    letter(bx, "b", -0.62)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.36, -0.03), ncol=2, handletextpad=0.2, columnspacing=1.2)
    return fig


NAMES = dict(breast_cancer="Breast cancer", wine="Wine", digits38="Digits 3/8", digits17="Digits 1/7", digits49="Digits 4/9",
             ionosphere="Ionosphere", sonar="Sonar", pima="Pima", ilpd="ILPD", spambase="Spambase", pneumonia="PneumoniaMNIST",
             breast_us="BreastMNIST", ecg200="ECG200", forda="FordA", qsar_biodeg="QSAR biodeg.", vehicle="Vehicle",
             segment="Segment", climate_crashes="Climate crashes", ozone_8hr="Ozone 8 h", madelon="Madelon", kc1="KC1", pc4="PC4",
             gunpoint="GunPoint", italy_power="ItalyPower", ecg_fivedays="ECGFiveDays", two_lead_ecg="TwoLeadECG")


def figure6():
    """Fixed design minus the two references, for every dataset and for the means with datasets as units."""
    old = pd.read_csv("results_faircost/selected.csv", low_memory=False)
    new = pd.read_csv("results_faircost/selected_new.csv", low_memory=False)
    refs = (("cz_q_exact", "cz_q_exact", "Minus best entangling\nfidelity design (points)"),
            ("rbf_best", "rbf_best", "Minus searched\nRBF kernel (points)"))
    order = {}                                     # datasets sorted by panel a
    fig, axes = plt.subplots(1, 2, figsize=(3.95, 5.7), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (r_old, r_new, xl) in zip(axes, refs):
        def diff(s, ref):
            b = {k: g.set_index(K).sort_index().test_bacc for k, g in s.groupby("rule")}
            return 100 * (b["fixed"] - b[ref])
        D, y, ticks, units = (diff(old, r_old), diff(new, r_new)), 0, [], []
        ax.axvspan(-2, 2, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=GREY, lw=0.8, zorder=1)
        for d, c, mk, lab in ((x, g["color"], g["marker"], g["label"]) for x, g in zip(D, (SEARCH, NEW))):
            m = d.groupby(level="dataset").mean()
            units.append(m)
            for name in order.setdefault(lab, list(m.sort_values(ascending=False).index)):
                z = corrected(d.loc[name].values, 1.0, 1 / 9)
                ax.plot([z["lo"], z["hi"]], [y, y], color=c, lw=0.9, zorder=2)
                ax.plot(z["mean"], y, mk, color=c, mfc=c if mk == "o" else "white", ms=4, mew=0.9, zorder=3)
                ticks.append((y, NAMES[name]))
                y -= 1
            y = mean_row(ax, m, y, c, lab, ticks)
        mean_row(ax, pd.concat(units), y + 0.4, "black", "all 26 datasets", ticks)
        ax.set_xlabel(xl)
        ax.set_xlim(-17.5, 15.5)
        ax.set_ylim(y - 0.6, 0.8)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([a for a, _ in ticks], [b for _, b in ticks])
    for lab in axes[0].get_yticklabels():
        lab.set_fontweight("bold" if lab.get_text().startswith("Mean") else "normal")
    axes[1].spines["left"].set_visible(False)
    letter(axes[0], "a", 0.0, 1.0)
    letter(axes[1], "b", 0.0, 1.0)
    return fig


def mean_row(ax, m, y, color, lab, ticks):
    """Diamond: mean over datasets with its 95% t interval, datasets as units."""
    w = student.ppf(0.975, len(m) - 1) * m.std(ddof=1) / len(m) ** 0.5
    ax.fill([m.mean() - w, m.mean(), m.mean() + w, m.mean()], [y, y + 0.36, y, y - 0.36], color=color, lw=0, zorder=4)
    ticks.append((y, "Mean, " + lab))
    print(lab, "%.2f [%.2f, %.2f]" % (m.mean(), m.mean() - w, m.mean() + w))
    return y - 1.4


def figure7():
    s = pd.read_csv("results_costfirst/shots_cells.csv")
    grid = [1000, 2000, 5000, 10000, 20000, 50000]
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.7, 2.6), gridspec_kw=dict(wspace=0.55))
    for r, ls, fx in (("fixed", "-", 0.92), ("q_knee", "-", 0.97), ("q_best", "-.", 1.03), ("q_exact", "--", 1.08)):
        lab, c, m = DESIGN[r] if r in DESIGN else ("best exact fidelity", *DESIGN["cz_q_exact"][1:])
        per = s[s.rule == r].groupby(["shots", "resample"]).test_bacc.mean().mul(100)
        z = [corrected(per.loc[g].values, 1.0, 1 / 9) for g in grid]
        a.errorbar(np.array(grid) * fx, [v["mean"] for v in z], yerr=[v["mean"] - v["lo"] for v in z], color=c, marker=m, ms=6 if m == "*" else 4, mec="black", mew=0.4, lw=1.1,
                   ls=ls, elinewidth=0.6, label=lab)
    a.set_xscale("log")
    a.set_xticks([1000, 10000, 50000], ["1k", "10k", "50k"])
    a.minorticks_off()
    a.set_xlabel("Shots per circuit")
    a.set_ylabel("Balanced accuracy (%)")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24))
    gd = pd.read_csv("results_onestudy/gdevice/gd_cells.csv")
    gd["loss"] = 100 * (gd.bacc_device - gd.bacc_ideal)
    rng = np.random.default_rng(0)
    for be, c, m, nm in (("FakeFez", "#2E6DA4", "o", "ibm_fez"), ("FakeSherbrooke", "#6B6B6B", "^", "ibm_sherbrooke")):
        d = gd[gd.backend == be]
        b.scatter(d.twoq_routed + rng.uniform(-6, 6, len(d)), d.loss, s=6, color=c, alpha=0.25, marker=m, lw=0, zorder=1)
        g = d.groupby("graph").agg(g=("twoq_routed", "mean"), l=("loss", "mean")).loc[["none", "chain", "corr_top", "full"]]
        b.plot(g.g, g.l, color=c, marker=m, ms=5, lw=1.2, zorder=3, label=nm + " noise model")
    b.axhline(0, color="#BBBBBB", lw=0.7, zorder=0)
    b.set_xlim(-25, 470)
    b.set_ylim(-75, 15)
    top = b.secondary_xaxis("top")
    top.set_xticks([0, 54, 130, 427], ["none", "chain", "corr.", "all"], fontsize=7, rotation=55, ha="left", rotation_mode="anchor")
    top.tick_params(length=2)
    b.set_xlabel("Compiled two-qubit gates\nper circuit")
    b.set_ylabel("Change in balanced\naccuracy (points)")
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.34))
    letter(a, "a", -0.2)
    letter(b, "b", -0.2)
    return fig


FIGURES = dict(Fig1=figure1, Fig2=figure2, Fig3=figure3, Fig4=figure4, Fig5=figure5, Fig6=figure6, Fig7=figure7, FigB1=figure_b1, FigD1=figure_d1)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or FIGURES:
        fig = FIGURES[name]()
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=200)
        plt.close(fig)
        print("written:", OUT / f"{name}.pdf")
