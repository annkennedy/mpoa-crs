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
    """Per-cell strip of `metric` across the 4 tagged groups (grey ctrl / red CRS)."""
    t = cm[cm.tag == "tagged"]
    rng = np.random.RandomState(0)
    for i, lbl in enumerate(M.ORDER):
        vals = t[t.group == lbl][metric].dropna()
        jit = (rng.rand(len(vals)) - 0.5) * 0.18
        ax.scatter(np.full(len(vals), i) + jit, vals, s=36,
                   marker=M.CELLTYPE_MARKER[lbl.split()[0]],
                   color=M.COND_COLOR[lbl.split()[1]], edgecolors="k", linewidths=0.5,
                   alpha=0.9, zorder=3)
        ax.hlines(np.median(vals), i - 0.18, i + 0.18, color="k", lw=2.4, zorder=4)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")


def sig_bracket(ax, x1, x2, p, ytop, drop=1.12):
    """Draw a ctrl-vs-CRS bracket (x1..x2) at height `ytop` with p-value (log-safe)."""
    ax.plot([x1, x1, x2, x2], [ytop / drop, ytop, ytop, ytop / drop],
            color="k", lw=1.2, clip_on=False)
    star = "n.s." if p >= 0.05 else "***" if p < 0.001 else "**" if p < 0.01 else "*"
    ax.text((x1 + x2) / 2, ytop, f"{star}  p={p:.3f}", ha="center", va="bottom", fontsize=18)


def main() -> None:
    cm = M.cell_metrics()

    tagged = cm[cm.tag == "tagged"]

    # ---------- figure: tagged rate strip across groups, ctrl-vs-CRS stats ----
    fig, ax = plt.subplots(figsize=(10.80, 7.43))
    strip_box(ax, cm, "rate_hz", "firing rate (Hz)", log=True)
    overall_max = tagged.rate_hz.max()
    for ct, (x1, x2) in [("vglut2", (0, 1)), ("vgat", (2, 3))]:
        a = tagged[(tagged.celltype == ct) & (tagged.condition == "ctrl")].rate_hz
        b = tagged[(tagged.celltype == ct) & (tagged.condition == "CRS")].rate_hz
        _, p, _ = mwu(a, b)
        sig_bracket(ax, x1, x2, p, ytop=max(a.max(), b.max()) * 1.35)
    ax.set_ylim(top=overall_max * 3)
    ax.set_title("Per-cell tagged firing rate by group\n(grey = ctrl, red = CRS; "
                 "circle = vglut2, triangle = vgat)", fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "02_firing_rate_by_group")
    plt.close(fig)

    # ---------- stats: tagged ctrl vs CRS, within each cell type --------
    print("\n=== TAGGED cells: ctrl vs CRS (Mann-Whitney U) ===")
    lines = []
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
    fig, ax = plt.subplots(figsize=(8.78, 6.75))
    for ct, off in [("vglut2", -0.04), ("vgat", 0.04)]:
        meds, q1, q3 = [], [], []
        for cond in ["ctrl", "CRS"]:
            v = tagged[(tagged.celltype == ct) & (tagged.condition == cond)].rate_hz
            meds.append(v.median()); q1.append(v.quantile(.25)); q3.append(v.quantile(.75))
        xs = np.array([0, 1]) + off
        ax.errorbar(xs, meds,
                    yerr=[np.array(meds) - q1, np.array(q3) - np.array(meds)],
                    lw=2.5, capsize=5, color="0.2", ls=M.CELLTYPE_LS[ct], label=ct, zorder=2)
        ax.scatter(xs, meds, s=90, marker=M.CELLTYPE_MARKER[ct], zorder=3,
                   edgecolors="0.2", linewidths=1.2,
                   color=[M.COND_COLOR["ctrl"], M.COND_COLOR["CRS"]])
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
