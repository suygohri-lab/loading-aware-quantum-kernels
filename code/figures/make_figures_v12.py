"""Figures of manuscript v12.  Drawn from saved results only; no kernel is computed again.

The 14 datasets of the design search and the 12 new datasets have separate figures.
Diagrams and unchanged figures come from make_paper_figures.py (release v2.4.0).

  Fig1 : what the two kinds of kernel load (Fig. 1 of v11)
  Fig2 : the circuits (Fig. 3 of v11)
  Fig3 : gain from the CZ chain, (a) 14 search datasets, (b) 12 new datasets
  Fig4 : accuracy against loading cost (Fig. 5a of v11; 8 search datasets on which every setting runs)
  Fig5 : fixed design against its two references, 14 search datasets
  Fig6 : the same for the 12 new datasets
  Fig7 : finite shots (Fig. 7a of v11)
  FigS1, FigS2, FigS3 : supplement (Figs. D1, B1 and 7b of v11)

Usage (from the results folder of the release, with results_projected/joint_nocz and results_onestudy in place):
  python ../code/figures/make_figures_v12.py OUTPUT_FOLDER"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
import make_paper_figures as p
from make_paper_figures import np, pd, plt, fc, corrected, student, K, NAMES, DESIGN, GREY, BAND

GREEN, INK, OPEN = "#2E8B7A", "#222222", "#B8407A"


def cz_gain(path):
    """per dataset: gain (points) and gate ratio of the CZ chain, for the fidelity and the projected kernel"""
    cells = pd.read_csv(path, low_memory=False)
    q = fc.recost(cells[cells.family == "q"], fc.sizes_of(cells))
    q["landmarks"], q["cz"] = q.landmarks.astype(str), ~q.design.str.endswith("_nocz")
    q["design"] = q.design.str.replace("_nocz", "")
    out = {}
    for lm in ("full", "proj"):
        t = q[q.landmarks == lm].pivot_table(index=K + ["design"], columns="cz", values=["test_bacc", "cost"])
        d = pd.DataFrame(dict(gain=100 * (t["test_bacc", True] - t["test_bacc", False]), lr=np.log(t["cost", True] / t["cost", False])))
        out[lm] = d.groupby(level=K).mean().groupby(level="dataset").mean()
    return out


def half(v):
    return student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5


def gain_panel(ax, res, tag):
    """rows: datasets sorted by the gain of the fidelity kernel; gate ratio of the fidelity kernel at the right"""
    o = list(res["full"].gain.sort_values(ascending=False).index)
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    for i, d in enumerate(o):
        a, b = res["full"].gain[d], res["proj"].gain[d]
        ax.plot([a, b], [-i, -i], color="#C8C8C8", lw=1.0, zorder=1)
        ax.plot(b, -i, "o", mfc="white", mec=OPEN, mew=1.1, ms=4.5, zorder=3, label="projected kernel" if i == 0 else None)
        ax.plot(a, -i, "o", color=GREEN, ms=5, zorder=4, label="fidelity kernel" if i == 0 else None)
        ax.text(1.03, -i, f"{np.exp(res['full'].lr[d]):.0f}×", transform=ax.get_yaxis_transform(), fontsize=7, va="center")
    n = len(o)
    ax.axhline(-n + 0.35, color="#BBBBBB", lw=0.6)
    for lm, c, y in (("full", GREEN, -n - 0.2), ("proj", OPEN, -n - 0.75)):
        v = res[lm].gain
        ax.errorbar([v.mean()], [y], xerr=[half(v)], fmt="D", color=c, mfc=c if lm == "full" else "white", ms=5, capsize=2.5, lw=1.4, zorder=5)
        print(tag, lm, len(v), "gain %.2f [%.2f, %.2f]" % (v.mean(), v.mean() - half(v), v.mean() + half(v)), "gates x%.3g" % np.exp(res[lm].lr.mean()))
    ax.text(1.03, -n - 0.2, f"{np.exp(res['full'].lr.mean()):.0f}×", transform=ax.get_yaxis_transform(), fontsize=7, va="center", fontweight="bold")
    ax.text(1.03, 1.0, "gates", transform=ax.get_yaxis_transform(), fontsize=7, va="center", color=GREY)
    ax.set_yticks([-i for i in range(n)] + [-n - 0.45], [NAMES[d] for d in o] + ["Mean"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(-n - 1.2, 1.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Balanced accuracy added\nby the CZ chain (points)")


def forest(axes, path, tag, color):
    s = pd.read_csv(path, low_memory=False)
    b = {r: g.set_index(K).sort_index().test_bacc for r, g in s.groupby("rule")}
    o = None
    for ax, ref, lab in zip(axes, ("cz_q_exact", "rbf_best"), ("Fixed design minus best\nentangling design (points)", "Fixed design minus\nsearched RBF (points)")):
        d = 100 * (b["fixed"] - b[ref])
        m = d.groupby(level="dataset").mean()
        o = o or list(m.sort_values(ascending=False).index)
        ax.axvspan(-2, 2, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=GREY, lw=0.8, zorder=1)
        for i, k in enumerate(o):
            z = corrected(d.loc[k].values, 1.0, 1 / 9)
            ax.plot([z["lo"], z["hi"]], [-i, -i], color=color, lw=1.0, zorder=2)
            ax.plot(z["mean"], -i, "o", color=color, ms=4.5, zorder=3)
        y, w = -len(o) - 0.3, half(m)
        ax.axhline(-len(o) + 0.35, color="#BBBBBB", lw=0.6)
        ax.fill([m.mean() - w, m.mean(), m.mean() + w, m.mean()], [y, y + 0.34, y, y - 0.34], color="black", lw=0, zorder=4)
        print(tag, ref, "%.2f [%.2f, %.2f]" % (m.mean(), m.mean() - w, m.mean() + w))
        ax.set_xlabel(lab)
        ax.set_ylim(-len(o) - 0.9, 0.8)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([-i for i in range(len(o))] + [y], [NAMES[k] for k in o] + ["Mean"])
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[1].set_yticks([])
    axes[1].spines["left"].set_visible(False)


def figure3():
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 3.5), gridspec_kw=dict(wspace=0.95))
    for ax, path, tag in zip(axes, ("results_projected/joint_nocz/ps_cells.csv", "results_newdata/cells.csv"), ("Fig3a", "Fig3b")):
        gain_panel(ax, cz_gain(path), tag)
        ax.set_xlim(-1.6, 4.8)
        ax.set_xticks([0, 2, 4])
        p.letter(ax, tag[-1], -0.02, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, handletextpad=0.2)
    return fig


def figure4():
    """panel a of Fig. 5 of v11, alone"""
    fig = p.figure5()
    ax, bx = fig.axes[:2]
    fig.legends.clear()
    bx.remove()
    fig.set_size_inches(4.9, 3.1)
    ax.set_position([0.12, 0.16, 0.56, 0.8])
    for t in list(ax.texts):
        if t.get_text() == "a":
            t.remove()
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handletextpad=0.2, labelspacing=0.6)
    return fig


def fixed_design(path, tag, height):
    fig, axes = plt.subplots(1, 2, figsize=(4.4, height), gridspec_kw=dict(wspace=0.08))
    forest(axes, path, tag, GREEN)
    for ax, s in zip(axes, "ab"):
        ax.set_xlim(-17.5, 17.5)
        p.letter(ax, s, 0.0, 1.0)
    return fig


def circuits():
    """Fig. 3 of v11 without the text beside the panel letters"""
    fig = p.figure3()
    for t in list(fig.axes[0].texts):
        if "chain of CZ" in t.get_text() or "Fixed design" in t.get_text():
            t.remove()
    return fig


def part(panel):
    """one panel of figure7 of make_paper_figures.py (Fig. 7 of v11): 0 finite shots, 1 entangling layouts"""
    fig = p.figure7()
    keep = fig.axes[panel]
    fig.axes[1 - panel].remove()
    fig.set_size_inches(4.6, 2.4)
    keep.set_position([0.13, 0.2, 0.5, 0.68])
    for t in list(keep.texts):
        t.remove()
    h, l = keep.get_legend_handles_labels()
    keep.legend(h, l, loc="center left", bbox_to_anchor=(1.03, 0.5))
    if panel:
        keep.set_xlabel("Compiled two-qubit gates per circuit")
    return fig


FIGS = dict(Fig1=p.figure1, Fig2=circuits, Fig3=figure3, Fig4=figure4,
            Fig5=lambda: fixed_design("results_faircost/selected.csv", "Fig5", 3.3),
            Fig6=lambda: fixed_design("results_faircost/selected_new.csv", "Fig6", 2.9),
            Fig7=lambda: part(0), FigS1=p.figure_d1, FigS2=p.figure_b1, FigS3=lambda: part(1))
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or FIGS:
        fig = FIGS[name]()
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)
