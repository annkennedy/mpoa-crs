"""07 — Pairwise spike-count correlations at 500 ms bins + population dimensionality.

Dimensionality = participation ratio (PR) of the activity covariance spectrum:
    PR = (Σ λ_i)^2 / Σ λ_i^2
PR ≈ N  -> near-independent / high-dimensional; PR ≈ 1 -> one dominant mode.
We report PR from the *correlation* matrix (each cell z-scored) so that wildly
different firing rates across groups don't dominate, plus PR/N for comparability.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M

BIN_S = 0.5   # 500 ms, per request


def count_matrix(df, cells, bin_s):
    edges = np.arange(0, M.DURATION_S + bin_s, bin_s)
    return np.vstack([
        np.histogram(df.loc[df.cell_id == c, "time_s"], bins=edges)[0]
        for c in cells
    ]).astype(float)


def offdiag(C):
    return C[np.triu_indices_from(C, k=1)]


def participation_ratio(mat):
    """PR of the correlation matrix of a cells x time-bins count matrix."""
    sd = mat.std(axis=1)
    keep = sd > 0                          # drop silent / constant cells
    if keep.sum() < 2:
        return np.nan, int(keep.sum())
    C = np.corrcoef(mat[keep])
    eig = np.linalg.eigvalsh(C)
    eig = eig[eig > 1e-10]
    return float(eig.sum() ** 2 / (eig ** 2).sum()), int(keep.sum())


def ordered_cells(df):
    nontag = sorted([c for c in df.cell_id.unique() if c.startswith("nontagged")],
                    key=lambda s: int(s.split("_")[1]))
    tag = sorted([c for c in df.cell_id.unique() if c.startswith("tagged")],
                 key=lambda s: int(s.split("_")[1]))
    return nontag, tag


def main() -> None:
    ds_by_label = {ds.label: ds for ds in M.DATASETS}

    # ===== (1) 500 ms correlation matrices (2x2) ======================
    fig, axes = plt.subplots(2, 2, figsize=(16.20, 14.85))
    pair_tag = {}
    for ax, label in zip(axes.ravel(), M.ORDER):
        ds = ds_by_label[label]
        df = M.load(ds)
        nontag, tag = ordered_cells(df)
        cells = nontag + tag
        mat = count_matrix(df, cells, BIN_S)
        C = np.corrcoef(mat)
        im = ax.imshow(C, vmin=-0.3, vmax=0.6, cmap="RdBu_r")
        n = len(nontag)
        ax.axhline(n - 0.5, color="k", lw=1); ax.axvline(n - 0.5, color="k", lw=1)
        ax.set_title(f"{label} ({ds.animal})", color=M.COND_COLOR[ds.condition], fontweight="bold")
        ax.set_xticks([n / 2, n + len(tag) / 2]); ax.set_xticklabels(["nontag", "tag"])
        ax.set_yticks([n / 2, n + len(tag) / 2]); ax.set_yticklabels(["nontag", "tag"])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
        pair_tag[label] = offdiag(np.corrcoef(mat[n:]))
    fig.suptitle(f"Pairwise spike-count correlations ({int(BIN_S*1000)} ms bins)",
                 fontsize=26, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    M.savefig(fig, "07_correlation_matrices_500ms")
    plt.close(fig)

    # within-tagged correlation distribution at 500 ms
    fig, ax = plt.subplots(figsize=(10.80, 6.75))
    for i, label in enumerate(M.ORDER):
        v = pair_tag[label]
        parts = ax.violinplot(v, positions=[i], widths=0.7, showmedians=True)
        for b in parts["bodies"]:
            b.set_facecolor(M.COND_COLOR[label.split()[1]]); b.set_alpha(0.6)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.set_ylabel("pairwise Pearson r (tagged–tagged)")
    ax.set_title(f"Within-cell-type pairwise correlations ({int(BIN_S*1000)} ms bins)",
                 fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "07_pairwise_corr_dist_500ms")
    plt.close(fig)

    lines = [f"Pairwise tagged-tagged correlations at {int(BIN_S*1000)} ms bins (median):"]
    for ct in ["vglut2", "vgat"]:
        a, b = pair_tag[f"{ct} ctrl"], pair_tag[f"{ct} CRS"]
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        lines.append(f"  {ct:7s}: ctrl {np.median(a):+.3f} -> CRS {np.median(b):+.3f}  p={p:.4f}")

    # ===== (2) dimensionality per animal ==============================
    rows = []
    for label in M.ORDER:
        ds = ds_by_label[label]
        df = M.load(ds)
        nontag, tag = ordered_cells(df)
        for pop, cells in [("all", nontag + tag), ("tagged", tag), ("nontagged", nontag)]:
            for bs in [0.1, 0.5]:
                mat = count_matrix(df, cells, bs)
                pr, n = participation_ratio(mat)
                rows.append(dict(group=label, animal=ds.animal, celltype=ds.celltype,
                                 condition=ds.condition, population=pop, bin_s=bs,
                                 n_cells=n, PR=pr, PR_norm=pr / n))
    D = pd.DataFrame(rows)
    D.to_csv(M.RESDIR / "07_dimensionality.csv", index=False)

    lines.append(f"\nParticipation-ratio dimensionality (correlation matrix):")
    lines.append("  group        pop         bin    N   PR    PR/N")
    for _, r in D.iterrows():
        lines.append(f"  {r.group:12s} {r.population:9s} {int(r.bin_s*1000):4d}ms {r.n_cells:3d} "
                     f"{r.PR:5.2f} {r.PR_norm:5.2f}")
    txt = "\n".join(lines)
    print(txt)
    (M.RESDIR / "07_corr500_dimensionality.txt").write_text(txt + "\n")

    # dimensionality figure: PR (500 ms) by population, grouped
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(18.90, 7.02))
    pops = ["all", "tagged", "nontagged"]
    width = 0.2
    for ax, bs, title in [(axA, 0.5, "500 ms bins"), (axB, 0.1, "100 ms bins")]:
        for j, label in enumerate(M.ORDER):
            sub = D[(D.group == label) & (D.bin_s == bs)].set_index("population")
            vals = [sub.loc[p, "PR"] for p in pops]
            x = np.arange(len(pops)) + (j - 1.5) * width
            ax.bar(x, vals, width, color=M.COND_COLOR[label.split()[1]],
                   edgecolor="k", linewidth=0.5,
                   hatch=M.CELLTYPE_HATCH[label.split()[0]],
                   label=label)
        # dashed reference = N (max possible PR) for each population
        for k, p in enumerate(pops):
            nmax = D[(D.population == p)].n_cells.max()
            ax.hlines(nmax, k - 0.4, k + 0.4, color="0.4", ls="--", lw=1)
        ax.set_xticks(range(len(pops))); ax.set_xticklabels(pops)
        ax.set_ylabel("participation ratio (effective dims)")
        ax.set_title(f"Population dimensionality — {title}", fontweight="bold")
    axA.legend(frameon=False, fontsize=16, ncol=2)
    axA.text(0.02, 0.02, "dashed = N (max = fully independent)",
             transform=axA.transAxes, fontsize=16, color="0.4")
    fig.tight_layout()
    M.savefig(fig, "07_dimensionality")
    plt.close(fig)


if __name__ == "__main__":
    main()
