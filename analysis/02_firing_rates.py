"""02 — Per-cell firing rates: condition x cell type contrasts (tagged focus)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M


def mwu(a, b):
    """Mann-Whitney U with rank-biserial effect size; returns (U, p, r)."""
    a, b = np.asarray(a), np.asarray(b)
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 1 - 2 * U / (len(a) * len(b))   # rank-biserial (sign: a<b -> positive)
    return U, p, r


def strip_box(ax, cm, metric, ylabel, log=False):
    """Strip + box of `metric` across the 4 groups, tagged vs nontagged."""
    xpos = {lbl: i for i, lbl in enumerate(M.ORDER)}
    for tag, dx, mk in [("tagged", -0.18, "o"), ("nontagged", 0.18, "^")]:
        for lbl in M.ORDER:
            vals = cm[(cm.group == lbl) & (cm.tag == tag)][metric].dropna()
            x = xpos[lbl] + dx
            jit = (np.random.RandomState(0).rand(len(vals)) - 0.5) * 0.12
            face = M.COND_COLOR[lbl.split()[1]] if tag == "tagged" else "white"
            edge = M.COND_COLOR[lbl.split()[1]]
            ax.scatter(np.full(len(vals), x) + jit, vals, s=26, marker=mk,
                       facecolors=face, edgecolors=edge, linewidths=1.1,
                       alpha=0.9, zorder=3)
            ax.hlines(np.median(vals), x - 0.13, x + 0.13, color="k", lw=2, zorder=4)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels(M.ORDER)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    # legend proxies
    ax.scatter([], [], marker="o", facecolors="k", edgecolors="k", label="tagged")
    ax.scatter([], [], marker="^", facecolors="white", edgecolors="k", label="nontagged")
    ax.legend(frameon=False, fontsize=9, loc="upper left")


def main() -> None:
    cm = M.cell_metrics()

    # ---------- figure: rate strip/box across groups -------------------
    fig, ax = plt.subplots(figsize=(9, 5.5))
    strip_box(ax, cm, "rate_hz", "firing rate (Hz)", log=True)
    ax.set_title("Per-cell firing rate by group\n(filled = tagged / Cre+, open = nontagged neighbours)",
                 fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "02_firing_rate_by_group")
    plt.close(fig)

    # ---------- stats: tagged ctrl vs CRS, within each cell type --------
    print("\n=== TAGGED cells: ctrl vs CRS (Mann-Whitney U) ===")
    lines = []
    tagged = cm[cm.tag == "tagged"]
    for ct in ["vglut2", "vgat"]:
        a = tagged[(tagged.celltype == ct) & (tagged.condition == "ctrl")].rate_hz
        b = tagged[(tagged.celltype == ct) & (tagged.condition == "CRS")].rate_hz
        U, p, r = mwu(a, b)
        msg = (f"{ct:7s} tagged: ctrl median {a.median():6.2f} Hz  ->  "
               f"CRS median {b.median():6.2f} Hz | U={U:.0f} p={p:.4f} "
               f"rank-biserial r={r:+.2f}")
        print(msg)
        lines.append(msg)

    # cell-type effect within each condition (tagged)
    print("\n=== TAGGED cells: vglut2 vs vgat (Mann-Whitney U) ===")
    for cond in ["ctrl", "CRS"]:
        a = tagged[(tagged.celltype == "vglut2") & (tagged.condition == cond)].rate_hz
        b = tagged[(tagged.celltype == "vgat") & (tagged.condition == cond)].rate_hz
        U, p, r = mwu(a, b)
        msg = (f"{cond:4s}: vglut2 median {a.median():6.2f} Hz  vs  "
               f"vgat median {b.median():6.2f} Hz | U={U:.0f} p={p:.4f} r={r:+.2f}")
        print(msg)
        lines.append(msg)

    # ---------- 2x2 interaction plot (tagged) --------------------------
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for ct, off in [("vglut2", -0.04), ("vgat", 0.04)]:
        meds, q1, q3 = [], [], []
        for cond in ["ctrl", "CRS"]:
            v = tagged[(tagged.celltype == ct) & (tagged.condition == cond)].rate_hz
            meds.append(v.median()); q1.append(v.quantile(.25)); q3.append(v.quantile(.75))
        xs = np.array([0, 1]) + off
        ax.errorbar(xs, meds,
                    yerr=[np.array(meds) - q1, np.array(q3) - np.array(meds)],
                    marker="o", ms=10, lw=2.5, capsize=5,
                    color=M.CELLTYPE_COLOR[ct], label=ct)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ctrl", "CRS"])
    ax.set_ylabel("tagged firing rate (Hz)\nmedian ± IQR")
    ax.set_xlim(-0.4, 1.4)
    ax.set_title("Cell type × condition interaction\n(tagged / Cre+ cells)", fontweight="bold")
    ax.legend(frameon=False, title="cell type")
    fig.tight_layout()
    M.savefig(fig, "02_rate_interaction")
    plt.close(fig)

    (M.RESDIR / "02_firing_rate_stats.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
