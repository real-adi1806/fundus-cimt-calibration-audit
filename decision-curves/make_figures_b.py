"""
Paper B figures, drawn only from decision-curves/curves.npz and results.json (written by
dca_paper_b.py). Run from the repository root:  python decision-curves/make_figures_b.py
Each figure is saved at its printed size (7.0 in wide, double column), as SVG and
300 dpi PNG, so no scaling happens at the journal.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
D = np.load(os.path.join(HERE, "curves.npz"))
R = json.load(open(os.path.join(HERE, "results.json")))
thr = D["thr"]
BAND = R["band"]

# categorical slots 1-4 of the validated reference palette, fixed order
STYLE = {
    "raw": dict(color="#2a78d6", ls="-", label="Raw"),
    "prior shift": dict(color="#eb6834", ls="--", label="Prior shift (prevalence only)"),
    "intercept refit": dict(color="#1baf7a", ls="-.", label="Intercept refit (ceiling)"),
    "logistic recal": dict(color="#eda100", ls=":", label="Intercept and slope refit"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(FIG, "%s.%s" % (name, ext)), dpi=300, bbox_inches="tight")
    plt.close(fig)


def shade_band(ax):
    ax.axvspan(BAND[0], BAND[1], color="#f1f0ec", zorder=0, lw=0)


def defaults(ax, treat_all):
    ax.plot(thr, treat_all, color=MUTED, lw=1.0, label="Treat all")
    ax.axhline(0, color=INK, lw=0.8, label="Treat none")


def grid(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure B1: decision curves on the held-out split, and the differences
# ---------------------------------------------------------------------------
def figure_b1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.5), gridspec_kw={"wspace": 0.30})
    shade_band(a)
    defaults(a, D["treat_all"])
    for v in ("raw", "prior shift", "intercept refit", "logistic recal"):
        s = STYLE[v]
        a.plot(thr, D["curve__A " + v], color=s["color"], ls=s["ls"], lw=1.6, label=s["label"])
    a.set_ylim(-0.05, 0.52)
    a.set_xlim(0, 1)
    a.set_xlabel("Threshold probability")
    a.set_ylabel("Net benefit")
    a.set_title("a  Model A, held-out split", fontsize=8.5)
    a.text(BAND[0] + 0.01, -0.035, "pre-stated band", color=MUTED, fontsize=7, va="bottom")
    grid(a)

    shade_band(b)
    b.axhline(0, color=INK, lw=0.8)
    for v in ("prior shift", "intercept refit"):
        s = STYLE[v]
        key = "A %s minus A raw" % v
        d = D["curve__A " + v] - D["curve__A raw"]
        b.fill_between(thr, D["difflo__" + key], D["diffhi__" + key], color=s["color"], alpha=0.18, lw=0)
        b.plot(thr, d, color=s["color"], ls=s["ls"], lw=1.6, label=s["label"] + " minus raw")
    b.set_xlim(0, 1)
    b.set_xlabel("Threshold probability")
    b.set_ylabel("Corrected minus raw net benefit")
    b.set_title("b  Correction minus raw, 95% bootstrap band", fontsize=8.5)
    grid(b)
    h, lab = a.get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.30)
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.6)
    save(fig, "figure_b1_decision_curve_heldout")


# ---------------------------------------------------------------------------
# Figure B2: predicted risk by outcome, before and after correction
# ---------------------------------------------------------------------------
def figure_b2():
    y = D["y"]
    vers = ("raw", "prior shift", "intercept refit", "logistic recal")
    titles = ("Raw", "Prior shift", "Intercept refit", "Intercept and slope refit")
    bins = np.linspace(0, 1, 41)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    c_case, c_non = "#2a78d6", "#eb6834"          # slots 1 and 2: outcome identity
    top = 0
    hists = []
    for v in vers:
        p = D["pred__A " + v]
        h0, _ = np.histogram(p[y == 0], bins)
        h1, _ = np.histogram(p[y == 1], bins)
        hists.append((h0, h1))
        top = max(top, h0.max(), h1.max())
    for ax, v, t, (h0, h1) in zip(axes, vers, titles, hists):
        p = D["pred__A " + v]
        w = np.diff(bins)
        ax.bar(bins[:-1], h0, width=w, align="edge", color=c_non, lw=0.4, edgecolor="white",
               label="Not thickened (n = %d)" % (y == 0).sum())
        ax.bar(bins[:-1], -h1, width=w, align="edge", color=c_case, lw=0.4, edgecolor="white",
               label="Thickened CIMT (n = %d)" % (y == 1).sum())
        m0, m1 = p[y == 0].mean(), p[y == 1].mean()
        ax.plot([m0, m0], [0, top * 1.05], color=INK, lw=0.9)
        ax.plot([m1, m1], [0, -top * 1.05], color=INK, lw=0.9)
        ax.text(0.02, top * 1.12, "mean %.2f" % m0, fontsize=7, color=INK, va="top")
        ax.text(0.02, -top * 1.12, "mean %.2f" % m1, fontsize=7, color=INK, va="bottom")
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlim(0, 1)
        ax.set_ylim(-top * 1.2, top * 1.2)
        ax.set_title(t, fontsize=8)
        ax.set_xlabel("Predicted risk")
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
    axes[0].set_ylabel("Patients\n(cases drawn downward)")
    ticks = axes[0].get_yticks()
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(["%d" % abs(t) for t in ticks])
    axes[0].set_ylim(-top * 1.2, top * 1.2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.78)
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, "figure_b2_risk_by_outcome")


# ---------------------------------------------------------------------------
# Figure B3: carried to the screening prevalences of experiment D (secondary)
# ---------------------------------------------------------------------------
def figure_b3():
    prevs = ("0.05", "0.10", "0.20")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.2), sharey=True, gridspec_kw={"wspace": 0.10})
    for ax, pv in zip(axes, prevs):
        shade_band(ax)
        ax.plot(thr, D["scr%s__treat all" % pv], color=MUTED, lw=1.0, label="Treat all")
        ax.axhline(0, color=INK, lw=0.8, label="Treat none")
        for v in ("raw", "prior shift", "intercept refit"):
            s = STYLE[v]
            ax.plot(thr, D["scr%s__A %s" % (pv, v)], color=s["color"], ls=s["ls"], lw=1.6, label=s["label"])
        ax.set_xlim(0, 0.6)
        ax.set_xticks([0, 0.2, 0.4] if pv != prevs[-1] else [0, 0.2, 0.4, 0.6])
        ax.set_ylim(-0.45, 0.22)
        ax.set_title("Prevalence %s" % pv, fontsize=8)
        ax.set_xlabel("Threshold probability")
        grid(ax)
    axes[0].set_ylabel("Net benefit")
    h, lab = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.30)
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.4)
    save(fig, "figure_b3_screening_prevalence")


# ---------------------------------------------------------------------------
# Figure S-B1: model B (image features), and model B against model A
# ---------------------------------------------------------------------------
def figure_sb1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.5), gridspec_kw={"wspace": 0.30})
    shade_band(a)
    defaults(a, D["treat_all"])
    for v in ("raw", "prior shift", "intercept refit"):
        s = STYLE[v]
        a.plot(thr, D["curve__B " + v], color=s["color"], ls=s["ls"], lw=1.6, label=s["label"])
    a.set_ylim(-0.05, 0.52)
    a.set_xlim(0, 1)
    a.set_xlabel("Threshold probability")
    a.set_ylabel("Net benefit")
    a.set_title("a  Model B, held-out split", fontsize=8.5)
    grid(a)

    shade_band(b)
    b.axhline(0, color=INK, lw=0.8)
    key = "B raw minus A raw"
    d = D["curve__B raw"] - D["curve__A raw"]
    b.fill_between(thr, D["difflo__" + key], D["diffhi__" + key], color="#2a78d6", alpha=0.18, lw=0)
    b.plot(thr, d, color="#2a78d6", lw=1.6)
    b.set_xlim(0, 1)
    b.set_ylim(-0.06, 0.06)
    b.set_xlabel("Threshold probability")
    b.set_ylabel("Model B raw minus model A raw")
    b.set_title("b  Image features added, 95% bootstrap band", fontsize=8.5)
    grid(b)
    h, lab = a.get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.30)
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.6)
    save(fig, "figure_sb1_model_b")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    figure_b1()
    figure_b2()
    figure_b3()
    figure_sb1()
    print("wrote", sorted(os.listdir(FIG)))
