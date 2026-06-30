"""05 — Headline summary: cell type x condition interactions for key metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M

METRICS = [
    ("rate_hz", "firing rate (Hz)"),
    ("burst_frac", "burst fraction (ISI<10 ms)"),
    ("cv_isi", "CV of ISI"),
    ("fano", "Fano factor"),
]


def interaction_panel(ax, t, metric, ylabel):
    for ct in ["vglut2", "vgat"]:
        meds, q1, q3 = [], [], []
        for cond in ["ctrl", "CRS"]:
            v = t[(t.celltype == ct) & (t.condition == cond)][metric].dropna()
            meds.append(v.median()); q1.append(v.quantile(.25)); q3.append(v.quantile(.75))
        ax.errorbar([0, 1], meds,
                    yerr=[np.array(meds) - q1, np.array(q3) - np.array(meds)],
                    lw=2.3, capsize=4, color="0.2", ls=M.CELLTYPE_LS[ct], label=ct, zorder=2)
        ax.scatter([0, 1], meds, s=70, marker=M.CELLTYPE_MARKER[ct], zorder=3,
                   edgecolors="0.2", linewidths=1.1,
                   color=[M.COND_COLOR["ctrl"], M.COND_COLOR["CRS"]])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ctrl", "CRS"])
    ax.set_xlim(-0.3, 1.3); ax.set_ylabel(ylabel)


def main() -> None:
    cm = M.cell_metrics()
    t = cm[cm.tag == "tagged"]

    fig, axes = plt.subplots(1, 4, figsize=(21.60, 5.67))
    for ax, (m, lab) in zip(axes, METRICS):
        interaction_panel(ax, t, m, lab)
    axes[0].legend(frameon=False, title="cell type")
    fig.suptitle("CRS effects on tagged MPOA neurons — cell type × condition (median ± IQR)",
                 fontsize=26, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    M.savefig(fig, "05_summary_interactions")
    plt.close(fig)

    # ---- fold-change heatmap: CRS median / ctrl median, per metric -----
    fig, ax = plt.subplots(figsize=(8.78, 4.86))
    mets = [m for m, _ in METRICS]
    fc = np.zeros((2, len(mets)))
    for i, ct in enumerate(["vglut2", "vgat"]):
        for j, m in enumerate(mets):
            c = t[(t.celltype == ct) & (t.condition == "ctrl")][m].median()
            s = t[(t.celltype == ct) & (t.condition == "CRS")][m].median()
            fc[i, j] = s / c if c else np.nan
    im = ax.imshow(np.log2(fc), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(mets))); ax.set_xticklabels([l for _, l in METRICS],
                                                        rotation=20, ha="right", fontsize=18)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["vglut2", "vgat"])
    for i in range(2):
        for j in range(len(mets)):
            ax.text(j, i, f"{fc[i, j]:.2f}×", ha="center", va="center",
                    fontsize=20, fontweight="bold")
    fig.colorbar(im, ax=ax, label="log2(CRS / ctrl)")
    ax.set_title("CRS / ctrl fold-change (tagged cells)", fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "05_foldchange_heatmap")
    plt.close(fig)

    print("CRS/ctrl fold-change (tagged):")
    for i, ct in enumerate(["vglut2", "vgat"]):
        print(f"  {ct:7s}: " + "  ".join(f"{lab}={fc[i,j]:.2f}x"
              for j, (m, lab) in enumerate(METRICS)))


if __name__ == "__main__":
    main()
