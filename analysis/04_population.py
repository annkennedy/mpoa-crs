"""04 — Population dynamics: pairwise spike-count correlations & population coupling."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M

BIN_S = 0.1  # 100 ms bins for correlations


def count_matrix(df, cells, bin_s=BIN_S):
    """cells x time-bins spike-count matrix for the given cell_ids."""
    edges = np.arange(0, M.DURATION_S + bin_s, bin_s)
    return np.vstack([
        np.histogram(df.loc[df.cell_id == c, "time_s"], bins=edges)[0]
        for c in cells
    ])


def offdiag(C):
    iu = np.triu_indices_from(C, k=1)
    return C[iu]


def main() -> None:
    ds_by_label = {ds.label: ds for ds in M.DATASETS}

    # ---- correlation matrices (2x2), ordered nontagged|tagged ---------
    fig, axes = plt.subplots(2, 2, figsize=(16.20, 14.85))
    pair_stats = {}
    coupling_rows = []
    for ax, label in zip(axes.ravel(), M.ORDER):
        ds = ds_by_label[label]
        df = M.load(ds)
        nontag = sorted([c for c in df.cell_id.unique() if c.startswith("nontagged")],
                        key=lambda s: int(s.split("_")[1]))
        tag = sorted([c for c in df.cell_id.unique() if c.startswith("tagged")],
                     key=lambda s: int(s.split("_")[1]))
        cells = nontag + tag
        m = count_matrix(df, cells)
        C = np.corrcoef(m)
        im = ax.imshow(C, vmin=-0.3, vmax=0.6, cmap="RdBu_r")
        n = len(nontag)
        for s in (n - 0.5,):
            ax.axhline(s, color="k", lw=1); ax.axvline(s, color="k", lw=1)
        ax.set_title(f"{label} ({ds.animal})", color=M.COND_COLOR[ds.condition], fontweight="bold")
        ax.set_xticks([n / 2, n + len(tag) / 2]); ax.set_xticklabels(["nontag", "tag"])
        ax.set_yticks([n / 2, n + len(tag) / 2]); ax.set_yticklabels(["nontag", "tag"])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")

        # within-tagged pairwise correlations
        Ctag = np.corrcoef(m[n:])
        pair_stats[label] = offdiag(Ctag)

        # population coupling: each tagged cell vs summed activity of the rest
        tag_mat = m[n:]
        for i in range(tag_mat.shape[0]):
            rest = np.delete(tag_mat, i, axis=0).sum(axis=0)
            r = np.corrcoef(tag_mat[i], rest)[0, 1]
            coupling_rows.append(dict(group=label, celltype=ds.celltype,
                                      condition=ds.condition, coupling=r))
    fig.suptitle(f"Pairwise spike-count correlations ({int(BIN_S*1000)} ms bins)",
                 fontsize=26, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    M.savefig(fig, "04_correlation_matrices")
    plt.close(fig)

    # ---- distributions of within-tagged pairwise correlations ----------
    fig, ax = plt.subplots(figsize=(10.80, 6.75))
    lines = ["within-tagged pairwise correlation (median; ctrl vs CRS MWU):"]
    for i, label in enumerate(M.ORDER):
        v = pair_stats[label]
        parts = ax.violinplot(v, positions=[i], widths=0.7, showmedians=True)
        for b in parts["bodies"]:
            b.set_facecolor(M.COND_COLOR[label.split()[1]]); b.set_alpha(0.6)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_ylabel("pairwise Pearson r (tagged–tagged)")
    ax.set_title("Within-cell-type pairwise correlations", fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "04_pairwise_corr_dist")
    plt.close(fig)

    for ct in ["vglut2", "vgat"]:
        a = pair_stats[f"{ct} ctrl"]; b = pair_stats[f"{ct} CRS"]
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        lines.append(f"  {ct:7s}: ctrl {np.median(a):+.3f} -> CRS {np.median(b):+.3f}  p={p:.4f}")

    # ---- population coupling summary ----------------------------------
    import pandas as pd
    cp = pd.DataFrame(coupling_rows)
    fig, ax = plt.subplots(figsize=(9.45, 6.75))
    rng = np.random.RandomState(2)
    for i, label in enumerate(M.ORDER):
        v = cp[cp.group == label].coupling
        jit = (rng.rand(len(v)) - 0.5) * 0.2
        ax.scatter(np.full(len(v), i) + jit, v, s=40,
                   marker=M.CELLTYPE_MARKER[label.split()[0]],
                   color=M.COND_COLOR[label.split()[1]], edgecolors="k", linewidths=0.4)
        ax.hlines(v.median(), i - 0.2, i + 0.2, color="k", lw=2.2)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.set_ylabel("population coupling (cell vs rest, r)")
    ax.set_title("Tagged-cell population coupling", fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "04_population_coupling")
    plt.close(fig)

    lines.append("\npopulation coupling (median):")
    for label in M.ORDER:
        lines.append(f"  {label:12s}: {cp[cp.group==label].coupling.median():+.3f}")
    txt = "\n".join(lines)
    print(txt)
    (M.RESDIR / "04_population_stats.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
