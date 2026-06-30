"""01 — Dataset overview: QC table + 2x2 raster grid with population-rate strips."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M


def main() -> None:
    # ---- QC summary ----------------------------------------------------
    cm = M.cell_metrics()
    cm.to_csv(M.RESDIR / "cell_metrics.csv", index=False)
    qc = (cm.groupby(["group", "tag"])
            .agg(n_cells=("cell_id", "size"),
                 total_spikes=("n_spikes", "sum"),
                 median_rate_hz=("rate_hz", "median"))
            .reset_index())
    print("Per-group / per-tag QC:")
    print(qc.to_string(index=False))
    qc.to_csv(M.RESDIR / "qc_summary.csv", index=False)

    # ---- 2x2 raster grid ----------------------------------------------
    ds_by_label = {ds.label: ds for ds in M.DATASETS}
    fig, axes = plt.subplots(2, 2, figsize=(18.90, 12.15), sharex=True)
    axes = axes.ravel()

    for ax, label in zip(axes, M.ORDER):
        ds = ds_by_label[label]
        df = M.load(ds)
        # order units: nontagged at bottom, tagged on top
        nontag = sorted([c for c in df.cell_id.unique() if c.startswith("nontagged")],
                        key=lambda s: int(s.split("_")[1]))
        tag = sorted([c for c in df.cell_id.unique() if c.startswith("tagged")],
                     key=lambda s: int(s.split("_")[1]))
        order = nontag + tag
        for row, cid in enumerate(order):
            t = df.loc[df.cell_id == cid, "time_s"].to_numpy()
            color = M.TAG_COLOR["tagged"] if cid.startswith("tagged") else M.TAG_COLOR["nontagged"]
            ax.eventplot(t, lineoffsets=row, linelengths=0.8, colors=color, linewidths=0.5)
        ax.axhline(len(nontag) - 0.5, color="0.7", lw=0.8, ls="--")
        ax.set_title(f"{label}  ({ds.animal})", color=M.COND_COLOR[ds.condition], fontweight="bold")
        ax.set_ylim(-1, len(order))
        ax.set_yticks([len(nontag) / 2 - 0.5, len(nontag) + len(tag) / 2 - 0.5])
        ax.set_yticklabels(["nontagged", "tagged"], rotation=90, va="center")

    for ax in axes[2:]:
        ax.set_xlabel("time (s)")
    fig.suptitle("MPOA single-unit rasters — tagged (black) vs nontagged (grey)",
                 fontsize=26, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    M.savefig(fig, "01_rasters_2x2")
    plt.close(fig)

    # ---- population-rate strips (1 s bins) -----------------------------
    fig, axes = plt.subplots(2, 2, figsize=(18.90, 8.10), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, label in zip(axes, M.ORDER):
        ds = ds_by_label[label]
        df = M.load(ds)
        for tag, sub in df.groupby("tag"):
            edges = np.arange(0, M.DURATION_S + 1, 1.0)
            counts, _ = np.histogram(sub.time_s, bins=edges)
            n_cells = sub.cell_id.nunique()
            ax.plot(edges[:-1] + 0.5, counts / n_cells,
                    color=M.TAG_COLOR[tag], lw=1.4, label=tag)
        ax.set_title(label, color=M.COND_COLOR[ds.condition], fontweight="bold")
        ax.legend(fontsize=16, frameon=False)
    for ax in axes[2:]:
        ax.set_xlabel("time (s)")
    for ax in (axes[0], axes[2]):
        ax.set_ylabel("rate (Hz/cell)")
    fig.suptitle("Population firing rate over time (1 s bins, per cell)",
                 fontsize=26, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    M.savefig(fig, "01_population_rate")
    plt.close(fig)


if __name__ == "__main__":
    main()
