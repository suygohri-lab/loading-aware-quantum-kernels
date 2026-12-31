"""Figures 1 to 8 and S1 to S3 as printed.  Same as make_figures_v19.py, with two changes:

  - Fig. 2, the circuits, is drawn with the circuit drawer of Qiskit (QuantumCircuit.draw("mpl"), which uses matplotlib).
    The circuits are the ones that were simulated: they come from pareto_device.reupload_template.
  - Fig. S3: the positions of the layout names on the top axis are computed from the data, not typed in.
All figures are drawn by matplotlib.  Every plotted value is read from a result file; Fig. 1 is a diagram without data.
docs/FIGURES.md lists the data file of each figure.  Needs qiskit and pylatexenc.
Usage (from the results folder):  python ../code/figures/make_figures_v21.py OUTPUT_FOLDER [Fig2 FigS1 ...]"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
import numpy as np
import pandas as pd
import make_figures_v19 as m
from make_figures_v19 import p, plt, OUT
from extended_study import corrected


def figure2():
    """(a) G(4,1) with its chain of CZ gates, (b) the same circuit without them; lettering of at least 8 pt."""
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter
    from pareto_device import reupload_template
    width, height, left, unit = 6.02, 1.92, 1.32, 0.8361111      # inches; space for the qubit names; one unit of the drawer
    spans = [left + 7.35, left + 4.15]                           # drawing units of the two circuits
    per = width / sum(spans)                                     # inches per drawing unit, the same for both circuits
    style = {"name": "bw", "fontsize": 9.3 * unit ** 2 / per, "subfontsize": 8.4 * unit ** 2 / per,
             "margin": [left, 0.0, 0.05, -0.05], "displaycolor": {"ry": ("#DCE8F4", "#000000"), "rz": ("#FFFFFF", "#000000")}}
    fig, x = plt.figure(figsize=(width, height)), 0.0
    for cz, span, tag in ((True, spans[0], "(a)"), (False, spans[1], "(b)")):
        qc, a = reupload_template(4, 1, "a", cz)
        qc = qc.assign_parameters({p: Parameter("$sx_{%d}$" % (p.index + 1)) for p in a})
        out = QuantumCircuit(*[QuantumRegister(1, "q_%d" % (i + 1)) for i in range(4)])
        rotations = 0
        for ins in qc.data:                                      # a barrier, not drawn, lines up the second layer of rotations
            if ins.operation.name == "cz":
                rotations = -1
            elif rotations == -1:
                out.barrier()
                rotations = 1
            out.append(ins.operation, [qc.find_bit(q).index for q in ins.qubits])
        ax = fig.add_axes([x / width, 0, span * per / width, 4.0 * per / height])
        out.draw("mpl", ax=ax, initial_state=True, plot_barriers=False, fold=-1, style=style)
        assert ax.get_xlim()[1] <= span - left, ax.get_xlim()
        ax.set_xlim(-left, span - left)
        for t in ax.texts:                                       # q\_1 is printed as q with subscript 1
            t.set_text(t.get_text().replace("{q\\_", "{q_"))
        fig.text(x / width + 0.004, 0.995, tag, fontsize=10, fontweight="bold", va="top")
        x += span * per
        print("Fig. 2", tag, dict(out.count_ops()), "smallest lettering %.1f pt" % min(t.get_fontsize() for t in ax.texts))
    return fig


def route(ax, x, y, w, h, color, dashed, title, boxes, cells, count):
    """One way to the kernel matrix: a small circuit, the circuits it needs as filled cells, and their number."""
    from matplotlib.patches import Arc
    ax.add_patch(p.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=color, lw=1.4, ls="--" if dashed else "-", zorder=0))
    ax.text(x + 0.08, y + h - 0.06, title, fontsize=8, fontweight="bold", va="top")
    wires, x0 = [y + 0.16 + 0.17 * i for i in range(3)], x + 0.12
    for v in wires:
        ax.plot([x0, x0 + 1.62], [v, v], color="#333333", lw=0.8, zorder=1)
    for (text, width, joined), left in zip(boxes, (x0 + 0.1, x0 + 0.72)):
        for v0, v1 in ([(wires[0], wires[2])] if joined else [(v, v) for v in wires]):
            ax.add_patch(p.Rectangle((left, v0 - 0.07), width, v1 - v0 + 0.14, fc=color if joined else "white", ec="#333333", lw=0.7, zorder=2, alpha=1))
            ax.text(left + width / 2, (v0 + v1) / 2, text, fontsize=8, ha="center", va="center", color="white" if joined else "black", zorder=3)
    for v in wires:                                              # measurement
        ax.add_patch(p.Rectangle((x0 + 1.42, v - 0.07), 0.2, 0.14, fc="white", ec="#333333", lw=0.7, zorder=2))
        ax.add_patch(Arc((x0 + 1.52, v - 0.035), 0.13, 0.13, theta1=0, theta2=180, lw=0.7, zorder=3))
        ax.plot([x0 + 1.52, x0 + 1.57], [v - 0.035, v + 0.045], color="black", lw=0.7, zorder=3)
    c, gx, gy = 0.085, x + 1.89, y + 0.09
    for i, j, on in cells:
        ax.add_patch(p.Rectangle((gx + j * c, gy + (5 - i) * c), c, c, fc=color if on else "white", ec="#999999", lw=0.4, zorder=2))
    ax.text(x + w - 0.38, y + 0.345, count, fontsize=8.5, ha="center", va="center")


def example():
    """Two principal components of the breast cancer data and an SVM on the projected kernel of a one-qubit circuit."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from projected_search import _gauss, coords
    X, y = load_breast_cancer(return_X_y=True)
    Z = PCA(2).fit_transform(StandardScaler().fit_transform(X))
    lo, hi = Z.min(), Z.max()
    keep = np.random.default_rng(1).choice(len(y), 70, replace=False)
    Z, y = np.pi * (Z[keep] - lo) / (hi - lo), y[keep]
    box = [Z[:, 0].min() - 0.12, Z[:, 0].max() + 0.12, Z[:, 1].min() - 0.12, Z[:, 1].max() + 0.12]
    gx, gy = np.meshgrid(np.linspace(*box[:2], 200), np.linspace(*box[2:], 200))

    A, B = (coords(Q, 0.5, 1, 1, cz=False) for Q in (Z, np.c_[gx.ravel(), gy.ravel()]))        # <X>, <Y>, <Z> of the fixed design's circuit
    kern = lambda P, Q: _gauss(P, 2.0, Q)
    svm = SVC(kernel="precomputed", C=10).fit(kern(A, A), y)
    return Z, y, box, gx, gy, svm.decision_function(kern(B, A)).reshape(gx.shape)


def figure1():
    """The three ways to a kernel matrix, from data to classifier."""
    fig, ax = p.canvas(6.02, 3.72)
    dark, mid, gold = p.DESIGN["cz_q_exact"][1], "#5F7F9F", "#8A6A00"
    n = range(6)
    pair = [(i, j, j > i) for i in n for j in n]
    route(ax, 1.5, 2.72, 3.14, 0.92, dark, False, "Entangling fidelity kernel, pair by pair", (("$U(\\mathbf{x})$", 0.5, True), ("$U^\\dagger(\\mathbf{x}\')$", 0.58, True)), pair, "$N(N-1)/2$\ncircuits")
    route(ax, 1.5, 1.62, 3.14, 0.92, mid, True, "The same kernel, point by point", (("$U(\\mathbf{x})$", 0.5, True), ("random", 0.58, False)), [(i, j, True) for i in n for j in range(6)], "$MN$\ncircuits")
    route(ax, 1.5, 0.52, 3.14, 0.92, gold, False, "No entangling gates, or projected kernel", (("$U(\\mathbf{x})$", 0.5, True), ("$X, Y, Z$", 0.58, False)), [(i, j, True) for i in n for j in range(3)], "$3N$\ncircuits")
    Z, y, box, gx, gy, f = example()
    from matplotlib.colors import ListedColormap
    for left, title in ((0.06, "$N$ training\npoints $\\mathbf{x}$"), (4.94, "Kernel matrix\nand SVM")):
        a = fig.add_axes([left / 6.02, 1.56 / 3.72, 1.02 / 6.02, 1.04 / 3.72])
        if left > 1:
            a.contourf(gx, gy, f, levels=[-1e9, 0, 1e9], cmap=ListedColormap(["#F3DDB3", "#D5E3F0"]))
            a.contour(gx, gy, f, levels=[0], colors="black", linewidths=1)
        for k, mk, c in ((0, "^", "#C25E00"), (1, "o", dark)):
            a.plot(Z[y == k, 0], Z[y == k, 1], mk, color=c, ms=3, mec="white", mew=0.3)
        a.set(xlim=box[:2], ylim=box[2:], xticks=[], yticks=[])
        for side in a.spines.values():
            side.set_visible(True)
        ax.text(left + 0.51, 2.68, title, fontsize=8, fontweight="bold", ha="center", va="bottom")
    for v in (3.18, 2.08, 0.98):
        p.arrow(ax, (1.08, 2.08), (1.29, 2.08), (1.29, v), (1.5, v))
        p.arrow(ax, (4.64, v), (4.79, v), (4.79, 2.08), (4.94, 2.08))
    p.box(ax, 0.06, 0.06, 5.9, 0.3, "Loading cost  =  circuits, summed over all bandwidths tried  ×  shots per circuit  ×  gates per circuit", fc=p.BAND, ec=p.BAND)
    return fig


def figure5():
    """Same points as before.  Fill for the CZ chain, shape for the kernel, and the named designs labelled in the plot."""
    fig = m.FIGS["Fig5"]()
    ax = fig.axes[0]
    fig.set_size_inches(5.6, 3.3)
    ax.set_position([0.1, 0.15, 0.62, 0.82])
    ax.get_legend().remove()
    at = {}
    for c in ax.collections:
        lab = c.get_label()
        if "no CZ gates" in lab:
            c.set(facecolor="#9CCFC5", edgecolor="#1F6B5E")
        elif "CZ chain" in lab:
            c.set(facecolor="white", edgecolor="#8A8A8A")
        elif lab in {v[0] for v in p.DESIGN.values()}:
            at[lab] = c.get_offsets()[0]
    place = {"fixed design": ((1.75, 4.6), "right"), p.DESIGN["q_knee"][0]: ((2.0, 3.93), "right"), "maximum accuracy": ((62, 3.87), "center"),
             "best entangling fidelity": ((170, 4.62), "center")}
    for lab, c, _ in p.DESIGN.values():
        c = {"#D9A400": "#8A6A00"}.get(c, c)                          # darker gold for lettering
        (x, y), ha = place[lab]
        text = lab.replace("best entangling fidelity", "best entangling\nfidelity").replace("maximum accuracy", "maximum\naccuracy").replace("fixed design", "fixed\ndesign")
        ax.annotate(text, at[lab], (x, y), fontsize=8, ha=ha, va="center", fontweight="bold", color=c, zorder=9,
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8, shrinkA=0, shrinkB=3))
    ax.set_ylim(top=5.6)
    from matplotlib.lines import Line2D
    L = lambda mk, fc, ec, lab: Line2D([], [], ls="none", marker=mk, mfc=fc, mec=ec, ms=5, label=lab)
    one = ax.legend(handles=[L("s", "#9CCFC5", "#1F6B5E", "no CZ gates"), L("s", "white", "#8A8A8A", "CZ chain")], title="Circuit", loc="upper left",
                    bbox_to_anchor=(1.03, 1.0), handletextpad=0.3, alignment="left", title_fontsize=8)
    ax.add_artist(one)
    ax.legend(handles=[L("^", "#DDDDDD", "#555555", "projected"), L("o", "#DDDDDD", "#555555", "Nyström"), L("s", "#DDDDDD", "#555555", "exact fidelity"),
                       Line2D([], [], color="black", lw=0.8, label="best accuracy up\nto this cost")],
              title="Kernel", loc="upper left", bbox_to_anchor=(1.03, 0.72), handletextpad=0.3, alignment="left", title_fontsize=8)
    return fig


def figure7():
    """One panel for each design: its mean with the 95% interval as a band, the other three designs in grey."""
    s = pd.read_csv("results_corrected_selection/shots_cells.csv")
    grid, end = np.array([1000, 2000, 5000, 10000, 20000, 50000, 100000]), 2.6e5
    rules = [(r, *(p.DESIGN[r] if r in p.DESIGN else ("best fidelity", *p.DESIGN["cz_q_exact"][1:]))) for r in ("fixed", "q_knee", "q_best", "q_exact")]
    per = {r: s[s.rule == r].groupby(["shots", "resample"]).test_bacc.mean().mul(100) for r, *_ in rules}
    z = {r: [corrected(per[r].loc[k].values, 1.0, 1 / 9) for k in (*grid, 0)] for r in per}
    fig, axes = plt.subplots(1, 4, figsize=(6.02, 2.05), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.22, top=0.86, wspace=0.08)
    for ax, (r, lab, c, mk) in zip(axes, rules):
        for o in per:
            if o != r:
                ax.plot(grid, [v["mean"] for v in z[o][:-1]], color="#BBBBBB", lw=0.9, zorder=1)
        ax.fill_between(grid, [v["lo"] for v in z[r][:-1]], [v["hi"] for v in z[r][:-1]], color=c, alpha=0.22, lw=0, zorder=2)
        ax.plot(grid, [v["mean"] for v in z[r][:-1]], color=c, marker=mk, ms=7 if mk == "*" else 4.5, mec="black", mew=0.4, lw=1.5, zorder=3)
        ax.axvline(1.55e5, color="#BBBBBB", lw=0.7, ls=":")
        v = z[r][-1]
        ax.errorbar([end], [v["mean"]], yerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], color=c, marker=mk, ms=7 if mk == "*" else 4.5, mec="black", mew=0.4, lw=1.2)
        ax.set_title(lab, fontsize=8.5, fontweight="bold", color="black", pad=4)
        ax.set_xscale("log")
        ax.set_xlim(750, 4.4e5)
        ax.set_xticks([1000, 10000, 100000, end], ["$10^3$", "$10^4$", "$10^5$", "$\\infty$"])
        ax.minorticks_off()
        print("Fig7", r, [round(v["mean"], 2) for v in z[r]])
    axes[0].set_ylabel("Balanced accuracy (%)")
    fig.supxlabel("Shots per circuit", fontsize=8.5, y=0.02)
    return fig


def figure_s3():
    fig = m.FIGS["FigS3"]()
    gates = pd.read_csv("results_onestudy/gdevice/gd_cells.csv").groupby("graph").twoq_routed.mean()     # both noise models
    at = [gates[k] for k in ("none", "chain", "corr_top", "full")]
    fig.axes[0].child_axes[0].set_xticks(at, ["none", "chain", "corr.", "all"], fontsize=7, rotation=55, ha="left", rotation_mode="anchor")
    print("Fig. S3, top axis at", [round(v, 1) for v in at])
    return fig


FIGS = {**m.FIGS, "Fig1": figure1, "Fig2": figure2, "Fig5": figure5, "Fig7": figure7, "FigS3": figure_s3}
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("font:", m.FOUND)
    for name in sys.argv[2:] or FIGS:
        fig = FIGS[name]() if name == "Fig2" else m.finish(FIGS[name]())
        fig.savefig(OUT / f"{name}.pdf", bbox_inches=None if name == "Fig2" else "tight")
        plt.close(fig)
