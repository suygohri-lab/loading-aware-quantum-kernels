"""Figures of the version that answers the pre-submission review.  Extends make_figures_v12.py; saved results only.

  Fig1 : with the per-point estimate of an entangling kernel     Fig4 : as before (was Fig3), PLS refits charged on the new datasets
  Fig3 : gain from the CZ chain against shots                    Fig5 : accuracy against loading cost (was Fig4)
  Fig6 : fixed design, 14 and 12 datasets (was Figs 5 and 6)     Fig7 : finite shots, axis to 100,000
  Fig8 : the load-once version on the 15 unused datasets
Usage (results folder):  python ../code/figures/make_figures_v15.py OUTPUT_FOLDER"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
import make_figures_v12 as g
from make_figures_v12 import p, np, pd, plt, fc, corrected, K, NAMES, GREY, BAND, GREEN, INK, OPEN, OUT, half



def cz_gain(path):
    cells = pd.read_csv(path, low_memory=False)
    if "newdata" in path:
        cells = fc.refit_pairs(cells)
    q = fc.recost(cells[cells.family == "q"], fc.sizes_of(cells))
    q["landmarks"], q["cz"] = q.landmarks.astype(str), ~q.design.str.endswith("_nocz")
    q["design"] = q.design.str.replace("_nocz", "")
    out = {}
    for lm in ("full", "proj"):
        t = q[q.landmarks == lm].pivot_table(index=K + ["design"], columns="cz", values=["test_bacc", "cost"])
        d = pd.DataFrame(dict(gain=100 * (t["test_bacc", True] - t["test_bacc", False]), lr=np.log(t["cost", True] / t["cost", False])))
        out[lm] = d.groupby(level=K).mean().groupby(level="dataset").mean()
    return out


g.cz_gain = cz_gain


def figure1():
    fig, ax = p.canvas(5.15, 3.75)
    C = (p.DESIGN["cz_q_exact"][1], "#7A8CA3", p.DESIGN["fixed"][1])
    p.box(ax, 0.02, 1.77, 0.66, 0.6, "$N$ training\npoints $\\mathbf{x}$")
    rows = ((2.72, C[0], "Entangling circuit, fidelity kernel: a circuit for every pair",
             ("Load $\\mathbf{x}$\n$U(\\mathbf{x})$", "Un-load $\\mathbf{x}'$\n$U^\\dagger(\\mathbf{x}')$", "Measure\nthe overlap"), "$N(N-1)/2$\ncircuits"),
            (1.60, C[1], "The same kernel, estimated point by point",
             ("Load $\\mathbf{x}$\n$U(\\mathbf{x})$", "Measure in\n$M$ random\nbases", "Combine\ncounts\nclassically"), "$MN$\ncircuits"),
            (0.48, C[2], "No entangling gates, or projected kernel: 3 per point",
             ("Load $\\mathbf{x}$\n$U(\\mathbf{x})$", "Measure all\nqubits in\n$X$, $Y$, or $Z$", "Compare\npoints\nclassically"), "$3N$\ncircuits"))
    for y, c, title, steps, count in rows:
        ax.add_patch(p.FancyBboxPatch((0.93, y), 3.35, 0.92, boxstyle="round,pad=0,rounding_size=0.05", fc="#F6F6F6", ec=c, lw=1.3, ls="--" if c == C[1] else "-", zorder=0))
        ax.text(1.0, y + 0.86, title, fontsize=7, fontweight="bold", va="top")
        for i, t in enumerate(steps):
            p.box(ax, 1.02 + 0.83 * i, y + 0.1, 0.72, 0.52, t, fc="white", size=7)
            if i:
                p.arrow(ax, (1.02 + 0.83 * i - 0.11, y + 0.36), (1.02 + 0.83 * i, y + 0.36))
        ax.text(3.88, y + 0.36, count, fontsize=8, ha="center", va="center")
        m = y + 0.36
        p.arrow(ax, (0.68, 2.07), (0.8, 2.07), (0.8, m), (0.93, m))
        p.arrow(ax, (4.28, m), (4.4, m), (4.4, 2.07), (4.5, 2.07))
    p.box(ax, 4.5, 1.72, 0.63, 0.7, "Kernel\nmatrix,\nSVM")
    p.box(ax, 0.02, 0.05, 5.11, 0.3, "Loading cost  =  circuits, summed over all bandwidths tried  ×  shots per circuit  ×  gates per circuit", fc=BAND, ec=BAND)
    return fig


def gain_shots():
    """results_equal_shots/gain_by_dataset.csv: rows datasets; columns all|best _ exact|1000|10000|100000"""
    d = pd.read_csv("results_equal_shots/gain_by_dataset.csv", index_col=0)
    S = ["1000", "10000", "100000", "exact"]
    fig, ax = plt.subplots(figsize=(4.3, 2.5))
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    rng = np.random.default_rng(0)
    for i, s in enumerate(S):
        v = d["all_" + s]
        ax.plot(i - 0.14 + rng.uniform(-0.05, 0.05, len(v)), v, "o", ms=2.6, color=GREEN, alpha=0.35, mew=0, zorder=2)
        for x, k, c, m, lab in ((i - 0.14, "all_", GREEN, "o", "all designs"), (i + 0.14, "best_", p.DESIGN["cz_q_exact"][1], "s", "best entangling design")):
            v = d[k + s]
            ax.errorbar([x], [v.mean()], yerr=[half(v)], fmt=m, color=c, mec="black", mew=0.5, ms=5.5, capsize=3, lw=1.4, zorder=4, label=lab if i == 0 else None)
            print("Fig3", k, s, "%.2f [%.2f, %.2f]" % (v.mean(), v.mean() - half(v), v.mean() + half(v)))
    ax.axvline(2.5, color="#CCCCCC", lw=0.7, ls=":")
    ax.set_xticks(range(4), ["1000", "10,000", "100,000", "exact\nkernel"])
    ax.set_xlabel("Shots per circuit")
    ax.set_ylabel("Balanced accuracy added\nby the CZ chain (points)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handletextpad=0.3)
    return fig


def both_groups():
    fig, ax = plt.subplots(2, 2, figsize=(4.6, 5.7), gridspec_kw=dict(wspace=0.08, hspace=0.12, height_ratios=[15.7, 13.7]), sharex=True)
    for row, path, tag, lab in ((ax[0], "results_faircost/selected.csv", "14", "14 search datasets"), (ax[1], "results_faircost/selected_new.csv", "12", "12 new datasets")):
        g.forest(row, path, tag, GREEN if tag == "14" else p.DESIGN["cz_q_exact"][1])
        row[1].text(1.02, 0.5, lab, transform=row[1].transAxes, rotation=270, va="center", fontsize=8, fontweight="bold")
        for a in row:
            a.set_xlim(-17.5, 17.5)
    for a, s in zip(ax[0], "ab"):
        a.set_xlabel("")
        p.letter(a, s, 0.0, 1.0)
    return fig


def shots():
    """Shots with the corrected selections (corrected_selection.py shots)"""
    s = pd.read_csv("results_corrected_selection/shots_cells.csv")
    grid = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
    fig, a = plt.subplots(figsize=(4.6, 2.4))
    a.set_position([0.13, 0.2, 0.5, 0.68])
    for r, ls, fx in (("fixed", "-", 0.92), ("q_knee", "-", 0.97), ("q_best", "-.", 1.03), ("q_exact", "--", 1.08)):
        lab, c, m = p.DESIGN[r] if r in p.DESIGN else ("best fidelity", *p.DESIGN["cz_q_exact"][1:])
        per = s[s.rule == r].groupby(["shots", "resample"]).test_bacc.mean().mul(100)
        z = [corrected(per.loc[k].values, 1.0, 1 / 9) for k in grid]
        a.errorbar(np.array(grid) * fx, [v["mean"] for v in z], yerr=[v["mean"] - v["lo"] for v in z], color=c, marker=m, ms=6 if m == "*" else 4,
                   mec="black", mew=0.4, lw=1.1, ls=ls, elinewidth=0.6, label=lab)
        ex = per.loc[0].mean()
        a.plot([1.6e5 * (1.12 if r in ("q_best", "q_exact") else 0.9)], [ex], color=c, marker=m, ms=6 if m == "*" else 4, mec="black", mew=0.4, ls="none")
        print("Fig7", r, "no shot noise %.2f" % ex)
    a.axvline(1.25e5, color="#CCCCCC", lw=0.7, ls=":")
    a.set_xscale("log")
    a.set_xticks([1000, 10000, 100000], ["1000", "10,000", "100,000"])
    a.minorticks_off()
    a.set_xlabel("Shots per circuit")
    a.set_ylabel("Balanced accuracy (%)")
    a.legend(loc="center left", bbox_to_anchor=(1.03, 0.5))
    return fig


N15 = dict(steel_plates="Steel plates", waveform="Waveform", satimage="Satimage", mfeat_fourier="Mfeat Fourier", texture="Texture", wall_robot="Wall robot",
           theorem="Theorem proving", eeg_eye="EEG eye state", magic="MAGIC telescope", heart_statlog="Heart Statlog", parkinsons="Parkinsons", har="HAR",
           gesture="Gesture phase", mote_strain="MoteStrain", strawberry="Strawberry")


def load_once():
    a = pd.read_csv("results_beta_confirm/cells.csv")
    a = a[a.shots == 0].set_index(K + ["arm"]).test.unstack("arm")
    r = pd.read_csv("results_review/rbf15_cells.csv").set_index(K + ["arm"]).test.unstack("arm")
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 3.4), gridspec_kw=dict(wspace=0.08))
    o = None
    for ax, ref, lab in zip(axes, (a.tune_s, r.rbf_same.reindex(a.index)), ("Load-once version minus\nfull search (points)", "Load-once version minus RBF\non the same components (points)")):
        d = 100 * (a.once - ref)
        m = d.groupby(level="dataset").mean()
        o = o or list(m.sort_values(ascending=False).index)
        ax.axvspan(-2, 2, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=GREY, lw=0.8, zorder=1)
        for i, k in enumerate(o):
            z = corrected(d.loc[k].values, 1.0, 1 / 9)
            ax.plot([z["lo"], z["hi"]], [-i, -i], color=OPEN, lw=1.0, zorder=2)
            ax.plot(z["mean"], -i, "o", color=OPEN, ms=4.5, zorder=3)
        y, w = -len(o) - 0.3, half(m)
        ax.axhline(-len(o) + 0.35, color="#BBBBBB", lw=0.6)
        ax.fill([m.mean() - w, m.mean(), m.mean() + w, m.mean()], [y, y + 0.34, y, y - 0.34], color="black", lw=0, zorder=4)
        print("Fig8", "%.2f [%.2f, %.2f]" % (m.mean(), m.mean() - w, m.mean() + w))
        ax.set_xlabel(lab)
        ax.set_xlim(-10, 10)
        ax.set_xticks([-5, 0, 5])
        ax.set_ylim(-len(o) - 0.9, 0.8)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([-i for i in range(len(o))] + [y], [N15[k] for k in o] + ["Mean"])
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[1].set_yticks([])
    axes[1].spines["left"].set_visible(False)
    for ax, s in zip(axes, "ab"):
        p.letter(ax, s, 0.0, 1.0)
    return fig


def figure3():
    fig = g.figure3()
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_text() == "gates":
                t.set_text("gate ratio")
    return fig


FIGS = dict(Fig1=figure1, Fig2=g.circuits, Fig3=gain_shots, Fig4=figure3, Fig5=g.figure4, Fig6=both_groups, Fig7=shots, Fig8=load_once)
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or FIGS:
        fig = FIGS[name]()
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)
