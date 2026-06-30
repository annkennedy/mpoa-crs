"""03 — Spike-train statistics: regularity (CV, LV), variability (Fano), bursts, ISIs."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M


def panel(ax, cm, metric, ylabel, ref=None, ref_label=None):
    """Tagged-only strip+median for a metric across the 4 groups."""
    t = cm[cm.tag == "tagged"]
    rng = np.random.RandomState(1)
    for i, lbl in enumerate(M.ORDER):
        v = t[t.group == lbl][metric].dropna()
        jit = (rng.rand(len(v)) - 0.5) * 0.18
        ax.scatter(np.full(len(v), i) + jit, v, s=30,
                   marker=M.CELLTYPE_MARKER[lbl.split()[0]],
                   color=M.COND_COLOR[lbl.split()[1]], alpha=0.85, zorder=3,
                   edgecolors="k", linewidths=0.4)
        ax.hlines(np.median(v), i - 0.2, i + 0.2, color="k", lw=2.2, zorder=4)
    if ref is not None:
        ax.axhline(ref, color="0.5", ls=":", lw=1.2, label=ref_label)
        ax.legend(frameon=False, fontsize=16, loc="best")
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER], fontsize=16)
    ax.set_ylabel(ylabel)


def main() -> None:
    cm = M.cell_metrics()

    metrics = [
        ("cv_isi", "CV of ISI", 1.0, "Poisson = 1"),
        ("lv", "local variation LV", 1.0, "Poisson = 1"),
        ("fano", "Fano factor (1 s)", 1.0, "Poisson = 1"),
        ("burst_frac", "burst fraction (ISI<10 ms)", None, None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16.20, 12.15))
    for ax, (m, lab, ref, rl) in zip(axes.ravel(), metrics):
        panel(ax, cm, m, lab, ref, rl)
    fig.suptitle("Spike-train statistics (tagged / Cre+ cells)", fontsize=26, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    M.savefig(fig, "03_spike_train_stats")
    plt.close(fig)

    # ---- stats table: ctrl vs CRS within cell type, all metrics --------
    lines = ["metric            celltype  ctrl_med   CRS_med      p     r"]
    t = cm[cm.tag == "tagged"]
    for m, lab, *_ in metrics:
        for ct in ["vglut2", "vgat"]:
            a = t[(t.celltype == ct) & (t.condition == "ctrl")][m].dropna()
            b = t[(t.celltype == ct) & (t.condition == "CRS")][m].dropna()
            U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            r = 1 - 2 * U / (len(a) * len(b))
            lines.append(f"{m:16s}  {ct:7s}  {a.median():7.3f}  {b.median():7.3f}  "
                         f"{p:6.3f}  {r:+.2f}")
    table = "\n".join(lines)
    print(table)
    (M.RESDIR / "03_spike_train_stats.txt").write_text(table + "\n")

    # ---- ISI distributions (pooled tagged spikes per group, log axis) --
    # Probability mass per log-spaced bin -> each curve sums to 1. On a log
    # x-axis the bins are equal width, so areas are directly comparable
    # (plain density=True integrates to 1 in *linear* x and looks unequal here).
    pooled = {}
    for ds in M.DATASETS:
        df = M.load(ds)
        pooled[ds.label] = np.concatenate(
            [M.isis(np.sort(g.time_s.to_numpy()))
             for _, g in df[df.tag == "tagged"].groupby("cell_id")])
    lo = min(v.min() for v in pooled.values())
    hi = max(v.max() for v in pooled.values())
    bins = np.logspace(np.log10(lo), np.log10(hi), 50)   # spans all data -> no clipping
    centers = np.sqrt(bins[:-1] * bins[1:])

    fig, ax = plt.subplots(figsize=(10.80, 6.75))
    for ds in M.DATASETS:
        counts, _ = np.histogram(pooled[ds.label], bins=bins)
        prob = counts / counts.sum()                     # sums to 1.0
        ax.step(centers, prob, where="mid", lw=2, ls=M.CELLTYPE_LS[ds.celltype],
                color=M.COND_COLOR[ds.condition], label=ds.label)
    ax.set_xscale("log")
    ax.set_xlim(3e-4, hi * 1.1)        # trim dead space; bins still span all data
    ax.axvline(0.01, color="0.6", ls=":", lw=1)
    ax.set_xlabel("inter-spike interval (s)")
    ax.set_ylabel("probability (per log-spaced bin; Σ = 1)")
    ax.set_title("Pooled ISI distributions, tagged cells\n(grey = ctrl, red = CRS; dashed = vgat)",
                 fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    M.savefig(fig, "03_isi_distributions")
    plt.close(fig)
    # sanity: every curve integrates (sums) to 1
    for lbl, v in pooled.items():
        p = np.histogram(v, bins=bins)[0] / len(v)
        print(f"  ISI hist {lbl:12s} sums to {p.sum():.3f}")


if __name__ == "__main__":
    main()
